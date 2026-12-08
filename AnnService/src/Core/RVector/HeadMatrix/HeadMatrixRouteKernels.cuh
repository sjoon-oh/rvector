// Kernels of the head matrix router: query conversion, stage 1 group selection, stage 2 group
// scoring, stage 3 candidate merge and k-means group statistics. Fragment of HeadMatrixRouter.cu,
// included only there inside its anonymous namespace, after HeadMatrixSelect.cuh.
#pragma once

// ---------------------------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------------------------

// One thread per element: expands typed rows [rows, dimension] into a dense FP32 matrix.
template <typename T>
__global__ void ConvertRowsToFloat(const T *typed, std::size_t elements, float *matrix)
{
    const std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < elements)
        matrix[index] = float(typed[index]);
}

// One warp per row: nearest centroid from GEMM dots (|c|^2 - 2 x.c; |x|^2 omitted). Ties choose
// the smaller group ID.
__global__ void ArgminRows(const float *dots, const float *centroidNorms, int rows, int groups,
                           std::int32_t *assignment)
{
    const int warpsPerBlock = blockDim.x / 32;
    const int row = blockIdx.x * warpsPerBlock + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    if (row >= rows)
        return;

    // Each lane scans a strided subset of the groups.
    const float *rowDots = dots + std::size_t(row) * groups;
    float bestScore = INFINITY;
    int bestGroup = INT_MAX;
    for (int group = lane; group < groups; group += 32)
    {
        const float score = centroidNorms[group] - 2.0f * rowDots[group];
        if (score < bestScore || (score == bestScore && group < bestGroup))
        {
            bestScore = score;
            bestGroup = group;
        }
    }

    // Warp reduction keeping (score, group) lexicographic minimum.
    for (int offset = 16; offset > 0; offset >>= 1)
    {
        const float otherScore = __shfl_down_sync(0xffffffffu, bestScore, offset);
        const int otherGroup = __shfl_down_sync(0xffffffffu, bestGroup, offset);
        if (otherScore < bestScore || (otherScore == bestScore && otherGroup < bestGroup))
        {
            bestScore = otherScore;
            bestGroup = otherGroup;
        }
    }

    if (lane == 0)
        assignment[row] = bestGroup;
}

// One thread per row: group sizes by atomic increments (integer, so deterministic).
__global__ void CountGroups(const std::int32_t *assignment, std::size_t rows, unsigned int *counts)
{
    const std::size_t row = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row < rows)
        atomicAdd(&counts[assignment[row]], 1u);
}

// One block per group, threads over dimensions: centroid = member mean, summed in double in
// stable member order (deterministic). Empty groups keep their previous centroid.
template <typename T>
__global__ void SumGroupMembers(const T *typed, int dimension, const std::uint32_t *sortedRows,
                                const unsigned int *offsets, const unsigned int *counts,
                                float *centroids)
{
    const int group = blockIdx.x;
    const unsigned int count = counts[group];
    if (count == 0)
        return;

    const std::uint32_t *members = sortedRows + offsets[group];
    for (int column = threadIdx.x; column < dimension; column += blockDim.x)
    {
        double sum = 0.0;
        for (unsigned int member = 0; member < count; ++member)
            sum += double(typed[std::size_t(members[member]) * dimension + column]);
        centroids[std::size_t(group) * dimension + column] = float(sum / double(count));
    }
}

// Stage 1, one block per query row: picks the probeCount groups with the smallest |c|^2 - 2 q.c
// (ascending) and lays out the row's candidate region: per probe the group's (start, length) and
// first offset; rowCandidates is the total, never above candidateStride (a crossing group is cut).
// Rows with rowMask 0 get no candidates. probeKeptOffsets: exclusive prefix sum of
// min(length, keepCapacity) in the compact buffer; rowKept: its total.
__global__ void SelectProbeGroups(const float *dots, const float *centroidNorms, int groups,
                                  int probeCount, const unsigned long long *groupEntry,
                                  const std::uint8_t *rowMask, unsigned int *probeStart,
                                  unsigned int *probeLength, unsigned int *probeOffsets,
                                  unsigned int *rowCandidates, unsigned long long candidateStride,
                                  int keepCapacity, unsigned int *probeKeptOffsets,
                                  unsigned int *rowKept)
{
    // Probe groups never exceed SmallSelect (checked by ValidateConfig).
    __shared__ SelectShared<SmallSelect> shared;
    const int row = blockIdx.x;

    // The row's probes start at row * probeCount.
    const std::size_t probeStride = std::size_t(probeCount);
    const std::size_t rowBase = std::size_t(row) * probeStride;

    // Unrouted row: empty region (the block exits uniformly).
    if (rowMask && rowMask[row] == 0)
    {
        if (threadIdx.x == 0)
        {
            rowCandidates[row] = 0;
            rowKept[row] = 0;
        }

        return;
    }

    const float *rowDots = dots + std::size_t(row) * groups;

    // Key = (score, group ID); group IDs make keys unique.
    auto keyAt = [&](unsigned int group) {
        return MakeKey(centroidNorms[group] - 2.0f * rowDots[group], group);
    };

    BlockSelectSmallest(keyAt, unsigned(groups), unsigned(probeCount), shared);

    // Thread 0 writes the chosen groups in score order as an exclusive prefix sum of the (cut)
    // lengths; probes beyond shared.count stay empty.
    if (threadIdx.x == 0)
    {
        unsigned long long offset = 0;
        unsigned long long keptOffset = 0; // compact layout
        for (unsigned int probe = 0; probe < probeStride; ++probe)
        {
            unsigned long long entry = 0;
            if (probe < shared.count)
                entry = groupEntry[std::uint32_t(shared.keys[probe] & 0xffffffffull)];
            unsigned long long length = entry & 0xffffffffull;

            // Cut a group that would not fit into the row's candidate region.
            if (offset + length > candidateStride)
                length = candidateStride - offset;

            probeStart[rowBase + probe] = unsigned(entry >> 32);
            probeLength[rowBase + probe] = unsigned(length);
            probeOffsets[rowBase + probe] = unsigned(offset);
            offset += length;

            // Compact share: min(cut length, keepCapacity).
            const unsigned long long keep = static_cast<unsigned long long>(keepCapacity);
            probeKeptOffsets[rowBase + probe] = unsigned(keptOffset);
            keptOffset += length < keep ? length : keep;
        }

        rowCandidates[row] = unsigned(offset);
        rowKept[row] = unsigned(keptOffset);
    }
}

// Preferred shared-memory carveout of ScoreProbeGroups, in percent (see the Router constructor).
constexpr int Stage2SharedCarveoutPercent = 32;

// Stage 2 group keep, run by the whole block after writing its group's `length` keys: the
// `capacity` smallest go to `kept`, its compact slice. A row's global top-capacity lies within its
// groups' top-capacity, so Stage 3 loses nothing. Keys are re-read from global memory (L1/L2 hits)
// to keep shared memory small. MaxKeys: select state size; capacity <= MaxKeys.
template <int MaxKeys>
__device__ void KeepGroupSmallest(const unsigned long long *groupKeys, unsigned int length,
                                  unsigned int capacity, unsigned long long *kept)
{
    __shared__ SelectShared<MaxKeys> select;

    // A short group keeps every key.
    if (length <= capacity)
    {
        for (unsigned int member = threadIdx.x; member < length; member += blockDim.x)
            kept[member] = groupKeys[member];
        return;
    }

    // A long group keeps its `capacity` smallest keys, unsorted (Stage 3 sorts the union).
    auto keyAt = [&](unsigned int member) { return groupKeys[member]; };
    BlockSelectSmallest(keyAt, length, capacity, select, /*sortOutput=*/false);
    for (unsigned int rank = threadIdx.x; rank < select.count; rank += blockDim.x)
        kept[rank] = select.keys[rank];
}

// Stage 2, one block per (probe, row): exact (distance, head ID) keys for every head of the
// probe's group at the probe's offset; the query row is staged in shared memory. The block then
// keeps its keepCapacity smallest keys in compactKeys for Stage 3. Policy: DistancePolicy<T> (L2)
// or DotDistancePolicy<T> (Cosine, InnerProduct).
template <typename T, typename Policy, int MaxKeys>
__global__ void ScoreProbeGroups(const T *queries, int dimension, const T *headArena,
                                 const std::int32_t *positionHeadID, const unsigned int *probeStart,
                                 const unsigned int *probeLength, const unsigned int *probeOffsets,
                                 int probeStride, const std::uint8_t *rowMask,
                                 unsigned long long *candidates, std::size_t candidateStride,
                                 int keepCapacity, const unsigned int *probeKeptOffsets,
                                 unsigned long long *compactKeys, std::size_t compactStride)
{
    using QueryValue = typename Policy::QueryValue;
    extern __shared__ __align__(16) unsigned char sharedBytes[];
    auto *query = reinterpret_cast<QueryValue *>(sharedBytes);

    const int probe = blockIdx.x;
    const int row = blockIdx.y;
    if (rowMask && rowMask[row] == 0)
        return;

    // Per-probe arrays are [rows, probeStride].
    const std::size_t index = std::size_t(row) * probeStride + probe;
    const unsigned int length = probeLength[index];
    if (length == 0)
        return; // empty probe (fewer groups than probes)

    for (int column = threadIdx.x; column < dimension; column += blockDim.x)
        query[column] = QueryValue(queries[std::size_t(row) * dimension + column]);
    __syncthreads();

    const unsigned int start = probeStart[index];
    unsigned long long *output =
        candidates + std::size_t(row) * candidateStride + probeOffsets[index];
    for (unsigned int member = threadIdx.x; member < length; member += blockDim.x)
    {
        // Arena position: the group's first position plus the member's rank.
        const std::size_t position = std::size_t(start) + member;
        const std::uint32_t headID = std::uint32_t(positionHeadID[position]);
        const float distance = Policy::Compute(headArena + position * dimension, query, dimension);
        output[member] = MakeKey(distance, headID);
    }

    // Group keep: the barrier makes the block's keys visible to all its threads.
    __syncthreads();
    unsigned long long *kept =
        compactKeys + std::size_t(row) * compactStride + probeKeptOffsets[index];
    KeepGroupSmallest<MaxKeys>(output, length, unsigned(keepCapacity), kept);
}

// Result entry copied to the host (public layout of HeadMatrixRouter.h).
using RouteEntry = HeadMatrixRouteEntry;

// Stage 3, one block per row: the `capacity` smallest compact keys in ascending (distance, head
// ID) order, padded with (-1, MaxDist). MaxKeys >= capacity.
template <int MaxKeys>
__global__ void MergeRouteCandidates(const unsigned long long *candidates,
                                     std::size_t candidateStride, const unsigned int *rowCandidates,
                                     int capacity, RouteEntry *results)
{
    __shared__ SelectShared<MaxKeys> shared;
    const int row = blockIdx.x;
    const unsigned long long *rowKeys = candidates + std::size_t(row) * candidateStride;
    auto keyAt = [&](unsigned int index) { return rowKeys[index]; };
    BlockSelectSmallest(keyAt, rowCandidates[row], unsigned(capacity), shared);

    RouteEntry *output = results + std::size_t(row) * capacity;
    for (unsigned int rank = threadIdx.x; rank < unsigned(capacity); rank += blockDim.x)
    {
        // Ranks beyond the selected keys (fewer candidates than capacity) are padding.
        if (rank < shared.count)
        {
            const unsigned long long key = shared.keys[rank];
            output[rank] = {std::int32_t(key & 0xffffffffull),
                            FloatFromOrderedBits(std::uint32_t(key >> 32))};
        }
        else
        {
            // FLT_MAX / 10 is SPTAG's MaxDist (the host constant is not usable on the device).
            output[rank] = {-1, FLT_MAX / 10};
        }
    }
}
