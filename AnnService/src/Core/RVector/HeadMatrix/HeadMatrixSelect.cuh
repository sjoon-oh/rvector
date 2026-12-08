// Head matrix router device helpers: ordered float keys, block radix select (BlockSelectSmallest)
// with bitonic sort, and the distance policies (L2 per element type, DotDistancePolicy).
// Fragment of HeadMatrixRouter.cu, included only there inside its anonymous namespace; it
// includes no header itself.
#pragma once

// ---------------------------------------------------------------------------------------------
// Device helpers: ordered keys, block radix select and block bitonic sort
// ---------------------------------------------------------------------------------------------

// Shared-memory key capacity of a block selection (k keys need k entries; 2^n serves every k up to
// it). Small: Stage 1 probe groups and routes up to 512 heads; large only for longer routes, since
// the size limits how many blocks run at once.
constexpr int SmallSelect = 512;
constexpr int LargeSelect = 1024;
constexpr int SelectThreads = 256;

// Maps a float to a uint32 whose unsigned order equals the float order (negative values too).
__device__ __forceinline__ std::uint32_t OrderedFloatBits(float value)
{
    const std::uint32_t bits = __float_as_uint(value);
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

// Inverse of OrderedFloatBits.
__device__ __forceinline__ float FloatFromOrderedBits(std::uint32_t ordered)
{
    const std::uint32_t bits = (ordered & 0x80000000u) ? (ordered & 0x7fffffffu) : ~ordered;
    return __uint_as_float(bits);
}

// Key ordered by (value, id); ids are unique per selection, so ties resolve to the smaller id.
__device__ __forceinline__ unsigned long long MakeKey(float value, std::uint32_t id)
{
    return (static_cast<unsigned long long>(OrderedFloatBits(value)) << 32) | id;
}

// Shared state of one block selection of up to MaxKeys keys (SmallSelect or LargeSelect).
template <int MaxKeys> struct SelectShared
{
    unsigned int histogram[256];
    unsigned long long keys[MaxKeys];
    unsigned long long prefix;
    unsigned long long mask;
    unsigned int remaining;
    unsigned int count;
    unsigned int finished; // early exit: k-th smallest key already fixed
};

// Sorts shared.keys[0..count) ascending (bitonic, padded to the next power of two, which fits as
// MaxKeys is one). All threads of the block must call it.
template <int MaxKeys>
__device__ void BlockSortKeys(SelectShared<MaxKeys> &shared, unsigned int count)
{
    gpu_block_sort::BlockBitonicSort(shared.keys, count, gpu_block_sort::PowerOfTwoAtLeast(count));
}

// Selects the k smallest of n unique keys keyAt(i) into shared.keys[0..k), sorted unless
// sortOutput is false; shared.count = min(k, n); requires k <= MaxKeys.
// Radix select over 8-bit digits from the top byte: each pass histograms the keys matching the
// prefix and thread 0 picks the digit holding the k-th key, so `prefix` ends as that key.
// Early exit: when that bin holds exactly the keys still needed, the threshold is the prefix with
// all lower bits set and the remaining passes are skipped.
template <typename KeyAt, int MaxKeys>
__device__ void BlockSelectSmallest(KeyAt keyAt, unsigned int n, unsigned int k,
                                    SelectShared<MaxKeys> &shared, bool sortOutput = true)
{
    if (threadIdx.x == 0)
    {
        shared.prefix = 0;
        shared.mask = 0;
        shared.remaining = k;
        shared.count = 0;
        shared.finished = 0;
    }

    __syncthreads();

    // Small inputs: keep every key.
    if (n <= k)
    {
        for (unsigned int index = threadIdx.x; index < n; index += blockDim.x)
            shared.keys[index] = keyAt(index);
        if (threadIdx.x == 0)
            shared.count = n;
        __syncthreads();
        if (sortOutput)
            BlockSortKeys(shared, n);
        return;
    }

    for (int shift = 56; shift >= 0; shift -= 8)
    {
        // Histogram of the current digit over keys matching the prefix chosen so far.
        for (unsigned int bin = threadIdx.x; bin < 256; bin += blockDim.x)
            shared.histogram[bin] = 0;
        __syncthreads();
        const unsigned long long prefix = shared.prefix;
        const unsigned long long mask = shared.mask;
        for (unsigned int index = threadIdx.x; index < n; index += blockDim.x)
        {
            const unsigned long long key = keyAt(index);
            if ((key & mask) == prefix)
                atomicAdd(&shared.histogram[(key >> shift) & 0xff], 1u);
        }

        __syncthreads();

        // Thread 0 finds the digit holding the remaining-th smallest key.
        if (threadIdx.x == 0)
        {
            unsigned int before = 0;
            for (unsigned int digit = 0; digit < 256; ++digit)
            {
                const unsigned int inBin = shared.histogram[digit];
                if (before + inBin >= shared.remaining)
                {
                    shared.remaining -= before;
                    shared.prefix |= static_cast<unsigned long long>(digit) << shift;

                    // Whole bin selected: set all lower threshold bits.
                    if (inBin == shared.remaining)
                    {
                        shared.prefix |= (1ull << shift) - 1ull;
                        shared.finished = 1;
                    }

                    break;
                }

                before += inBin;
            }

            shared.mask |= 0xffull << shift;
        }

        __syncthreads();

        // `finished` is uniform after the barrier, so the block leaves together.
        if (shared.finished)
            break;
    }

    // Gather the k keys not larger than the k-th smallest key.
    const unsigned long long threshold = shared.prefix;
    for (unsigned int index = threadIdx.x; index < n; index += blockDim.x)
    {
        const unsigned long long key = keyAt(index);
        if (key <= threshold)
        {
            const unsigned int position = atomicAdd(&shared.count, 1u);
            if (position < k)
                shared.keys[position] = key;
        }
    }

    __syncthreads();
    if (threadIdx.x == 0 && shared.count > k)
        shared.count = k;
    __syncthreads();
    if (sortOutput)
        BlockSortKeys(shared, shared.count);
}

// ---------------------------------------------------------------------------------------------
// Distance policies per element type
// ---------------------------------------------------------------------------------------------

// Query values are staged in shared memory as int (byte types) or float.
template <typename T> struct DistancePolicy;

template <> struct DistancePolicy<std::uint8_t>
{
    using QueryValue = int;

    // Exact squared L2; int32 cannot overflow (dimension * 255^2 < 2^31). Rows of a multiple of
    // four bytes are read as 32-bit words (then 4-byte aligned).
    __device__ static float Compute(const std::uint8_t *head, const int *query, int dimension)
    {
        int sum = 0;
        if ((dimension & 3) == 0)
        {
            const auto *words = reinterpret_cast<const std::uint32_t *>(head);
            for (int word = 0; word < dimension / 4; ++word)
            {
                const std::uint32_t packed = words[word];
                for (int lane = 0; lane < 4; ++lane)
                {
                    const int value = int((packed >> (8 * lane)) & 0xffu);
                    const int diff = value - query[word * 4 + lane];
                    sum += diff * diff;
                }
            }
        }
        else
        {
            for (int column = 0; column < dimension; ++column)
            {
                const int diff = int(head[column]) - query[column];
                sum += diff * diff;
            }
        }

        return float(sum);
    }
};

template <> struct DistancePolicy<std::int8_t>
{
    using QueryValue = int;

    // Same as uint8 with sign extension of every byte.
    __device__ static float Compute(const std::int8_t *head, const int *query, int dimension)
    {
        int sum = 0;
        if ((dimension & 3) == 0)
        {
            const auto *words = reinterpret_cast<const std::uint32_t *>(head);
            for (int word = 0; word < dimension / 4; ++word)
            {
                const std::uint32_t packed = words[word];
                for (int lane = 0; lane < 4; ++lane)
                {
                    const int value = int(static_cast<std::int8_t>((packed >> (8 * lane)) & 0xffu));
                    const int diff = value - query[word * 4 + lane];
                    sum += diff * diff;
                }
            }
        }
        else
        {
            for (int column = 0; column < dimension; ++column)
            {
                const int diff = int(head[column]) - query[column];
                sum += diff * diff;
            }
        }

        return float(sum);
    }
};

template <> struct DistancePolicy<float>
{
    using QueryValue = float;

    // fp32 squared L2 in column order (no FMA contraction); the CPU SIMD distance may round
    // differently.
    __device__ static float Compute(const float *head, const float *query, int dimension)
    {
        float sum = 0.0f;
        for (int column = 0; column < dimension; ++column)
        {
            const float diff = head[column] - query[column];
            sum += diff * diff;
        }

        return sum;
    }
};

// SPTAG inner-product distance (Cosine, InnerProduct): base^2 - sum(query * head), base 255
// (UInt8), 127 (Int8) or 1 (Float). Byte types are exact in int32; floats sum in column order.
template <typename T> struct DotDistancePolicy
{
    using QueryValue = typename DistancePolicy<T>::QueryValue;

    __device__ static float Compute(const T *head, const QueryValue *query, int dimension)
    {
        QueryValue dot = 0;
        for (int column = 0; column < dimension; ++column)
            dot += QueryValue(head[column]) * query[column];

        // base^2 of the element type (COMMON::Utils::GetBase squared).
        constexpr QueryValue baseSquare = std::is_same<T, std::uint8_t>::value
                                              ? 65025
                                              : (std::is_same<T, std::int8_t>::value ? 16129 : 1);
        return float(baseSquare - dot);
    }
};
