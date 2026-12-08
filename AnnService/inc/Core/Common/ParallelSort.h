// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// In-place parallel sort used for the very large edge array of the SSD index build.
//
// The result equals std::sort with the same comparator whenever two elements that compare
// "equal" are bit-identical. That is true for SPTAG's Edge order (node, distance, tonode): equal
// edges have the same three fields. One exception: the distances -0.0 and +0.0 compare equal while
// their bytes differ, so their relative order may differ from std::sort (the values are equal).
// The comparator must be a strict weak order (no NaN distances), the same assumption std::sort makes.
#pragma once

#include <algorithm>
#include <cstddef>
#include <iterator>

#include <omp.h>

namespace SPTAG
{
namespace COMMON
{
namespace ParallelSortDetail
{

// Inputs smaller than this are sorted by one std::sort: creating tasks would cost more than it saves.
constexpr std::size_t kMinParallelSize = static_cast<std::size_t>(1) << 16;

// Ranges at or below this size are never split further (lower bound of the per-task size).
constexpr std::size_t kMinTaskSize = static_cast<std::size_t>(1) << 15;

// floor(log2(value)) for value >= 1.
inline int FloorLog2(std::size_t value)
{
    int result = 0;
    while (value > 1)
    {
        value >>= 1;
        ++result;
    }
    return result;
}

// Swaps the median of (a, b, c) into *result. The other two elements stay inside [a..c], one on each
// side of the median, which gives the partition below a sentinel on both ends.
template <typename Iterator, typename Compare>
void MoveMedianToFirst(Iterator result, Iterator a, Iterator b, Iterator c, Compare comp)
{
    if (comp(*a, *b))
    {
        if (comp(*b, *c))
        {
            std::iter_swap(result, b);
        }
        else if (comp(*a, *c))
        {
            std::iter_swap(result, c);
        }
        else
        {
            std::iter_swap(result, a);
        }
    }
    else if (comp(*a, *c))
    {
        std::iter_swap(result, a);
    }
    else if (comp(*b, *c))
    {
        std::iter_swap(result, c);
    }
    else
    {
        std::iter_swap(result, b);
    }
}

// Partitions [first, last) around a median-of-three pivot and returns the cut. After the call every
// element of [first, cut) is not greater than the pivot and every element of [cut, last) is not less
// than it, and both parts are non-empty and smaller than the input. (Same scheme as the introsort
// loop of libstdc++: the pivot is moved to *first and [first + 1, last) is partitioned in place.)
template <typename Iterator, typename Compare>
Iterator PartitionAroundPivot(Iterator first, Iterator last, Compare comp)
{
    Iterator middle = first + (last - first) / 2;
    MoveMedianToFirst(first, first + 1, middle, last - 1, comp);

    // *first is the pivot. The median-of-three choice guarantees a stopping element on each side, so
    // the scans below need no bounds checks.
    Iterator left = first + 1;
    Iterator right = last;
    while (true)
    {
        while (comp(*left, *first))
        {
            ++left;
        }
        --right;
        while (comp(*first, *right))
        {
            --right;
        }
        if (!(left < right))
        {
            return left;
        }
        std::iter_swap(left, right);
        ++left;
    }
}

// Sorts [first, last): the left part of every partition becomes an OpenMP task and the current task
// continues with the right part, so the range is split until its pieces are small. depthLimit bounds
// the recursion like introsort: when it reaches 0 the range is sorted by std::sort, which keeps the
// worst case at O(n log n) for adversarial inputs.
template <typename Iterator, typename Compare>
void SortRange(Iterator first, Iterator last, Compare comp, int depthLimit, std::size_t minTaskSize)
{
    while (static_cast<std::size_t>(last - first) > minTaskSize)
    {
        if (depthLimit == 0)
        {
            std::sort(first, last, comp);
            return;
        }
        --depthLimit;

        Iterator cut = PartitionAroundPivot(first, last, comp);

        // A small left part is cheaper to sort here than to hand to another task.
        if (static_cast<std::size_t>(cut - first) <= minTaskSize)
        {
            std::sort(first, cut, comp);
        }
        else
        {
#pragma omp task firstprivate(first, cut, comp, depthLimit, minTaskSize)
            SortRange(first, cut, comp, depthLimit, minTaskSize);
        }
        first = cut;
    }
    std::sort(first, last, comp);
}

} // namespace ParallelSortDetail

// Sorts [first, last) with `comp` using up to `threads` OpenMP threads, in place and without extra
// memory. Falls back to a single std::sort when threads <= 1 or the input is small.
template <typename Iterator, typename Compare>
void ParallelSort(Iterator first, Iterator last, Compare comp, int threads)
{
    const std::size_t size = static_cast<std::size_t>(last - first);
    if (threads <= 1 || size < ParallelSortDetail::kMinParallelSize)
    {
        std::sort(first, last, comp);
        return;
    }

    // Aim for about 16 pieces per thread so that uneven partitions still keep every thread busy.
    const int depthLimit = 2 * ParallelSortDetail::FloorLog2(size);
    const std::size_t minTaskSize =
        std::max(ParallelSortDetail::kMinTaskSize, size / (static_cast<std::size_t>(threads) * 16));

    // One thread starts the recursion; the others pick up the tasks it creates. The implicit barrier at
    // the end of the parallel region waits for every task.
#pragma omp parallel num_threads(threads)
    {
#pragma omp single nowait
        ParallelSortDetail::SortRange(first, last, comp, depthLimit, minTaskSize);
    }
}

} // namespace COMMON
} // namespace SPTAG
