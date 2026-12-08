// Posting scoring fragment of the resident GPU QueryCache: result order and Top-K insertion,
// L2/inner-product distance policies, segment/seed stripe helpers, the work-partition rule, the
// segment-list scoring of misses (BuildPostingWorkPlan, SearchPostingSegments) and the
// partition merge (MergeResidentPartitions).
// Include it inside an anonymous namespace nested in SPTAG::RVECTOR, after including at file
// scope the CUDA runtime, <cfloat>, <climits>, <cstdint> and Gpu/QueryCacheResident.h. Without
// relocatable device code every translation unit compiles its own kernel copy; internal linkage
// keeps it private. QueryCacheResident.cu includes it before HitScoreKernels.cuh.
#pragma once

// Result order: smaller distance first, ties broken by smaller vector ID.
__device__ bool Before(const GpuPostingResult &left, const GpuPostingResult &right)
{
    return left.distance < right.distance || (left.distance == right.distance && left.vectorID < right.vectorID);
}

// Inserts (id, score) into a sorted, duplicate-free Top-K list of k entries (invalid VIDs < 0 pad
// the tail). Lane 0 only (single writer); padding VIDs (negative or INT_MAX) are skipped.
__device__ void InsertUnique(GpuPostingResult *output, int k, SizeType id, float score)
{
    if (id < 0 || id == INT_MAX)
        return;
    
    const GpuPostingResult candidate{id, score};
    const GpuPostingResult worst = output[k - 1];

    // A valid tail means K results exist: reject noncompetitive candidates early.
    if (worst.vectorID >= 0 && !Before(candidate, worst))
        return;
    
    // Scores agree across replicas and the K threshold only improves, so an evicted duplicate
    // cannot re-enter.
    for (int index = 0; index < k; ++index)
        if (output[index].vectorID == id)
            return;

    int position = k;

    // Insertion point by (distance, VID).
    for (int index = 0; index < k; ++index)
    {
        if (output[index].vectorID < 0 || Before(candidate, output[index]))
        {
            position = index;
            break;
        }
    }

    if (position == k)
        return;

    // Shift right; the last entry drops off.
    for (int index = k - 1; index > position; --index)
        output[index] = output[index - 1];

    output[position] = candidate;
}

// One policy per element type the backend serves (RunResidentWithValueType).
template <typename T> struct ResidentDistancePolicy;

template <typename T> struct CertifiedByteDistancePolicy
{
    // Warp-cooperative squared L2 (lanes stride the dimension, shfl_down reduction). All 32 lanes
    // must call it; only lane 0 holds the complete sum.
    __device__ static float Compute(const T *query, const T *vector, int dimension)
    {
        unsigned int sum = 0;

        // Columns below `dimension` only; row padding is never read.
        for (int column = threadIdx.x & 31; column < dimension; column += 32)
        {
            const int difference = int(query[column]) - int(vector[column]);
            sum += static_cast<unsigned int>(difference * difference);
        }

        for (int offset = 16; offset; offset /= 2)
            sum += __shfl_down_sync(0xffffffff, sum, offset);
        return float(sum);
    }
};

template <> struct ResidentDistancePolicy<unsigned char> : CertifiedByteDistancePolicy<unsigned char>
{
};

template <> struct ResidentDistancePolicy<signed char> : CertifiedByteDistancePolicy<signed char>
{
};

// Float: FP32 squared L2 with the same stride and reduction. The order depends only on the
// dimension, so GPU scores are deterministic; CPU scores (SIMD order) agree within
// GpuInexactScoreTolerance, which the canonical merge accepts.
template <> struct ResidentDistancePolicy<float>
{
    // All 32 lanes must call it; only lane 0 holds the complete sum.
    __device__ static float Compute(const float *query, const float *vector, int dimension)
    {
        float sum = 0.0f;

        // Lane l adds columns l, l + 32, l + 64, ... in increasing order.
        for (int column = threadIdx.x & 31; column < dimension; column += 32)
        {
            const float difference = query[column] - vector[column];
            sum += difference * difference;
        }

        for (int offset = 16; offset; offset /= 2)
            sum += __shfl_down_sync(0xffffffff, sum, offset);
        return sum;
    }
};

// SPTAG's inner-product distance (Cosine, InnerProduct): base^2 - sum(query * vector) with base
// 255 (UInt8), 127 (Int8) or 1 (Float). Byte types sum exactly in int32 (dimension * 255^2
// fits); floats sum in a fixed order.
template <typename T> struct ResidentDotPolicy
{
    // Accumulator: exact int32 for byte types, FP32 for float.
    using Sum = typename std::conditional<std::is_integral<T>::value, int, float>::type;

    // All 32 lanes must call it; only lane 0 holds the complete distance.
    __device__ static float Compute(const T *query, const T *vector, int dimension)
    {
        Sum dot = 0;
        for (int column = threadIdx.x & 31; column < dimension; column += 32)
            dot += Sum(query[column]) * Sum(vector[column]);

        for (int offset = 16; offset; offset /= 2)
            dot += __shfl_down_sync(0xffffffff, dot, offset);

        // base^2 of the element type (COMMON::Utils::GetBase squared).
        constexpr Sum baseSquare = std::is_same<T, unsigned char>::value
                                       ? 65025
                                       : (std::is_same<T, signed char>::value ? 16129 : 1);
        return float(baseSquare - dot);
    }
};

// Distance of one (query, vector) pair under the index's policy (L2 or inner product).
template <typename Policy, typename T>
__device__ float Distance(const T *query, const T *vector, int dimension)
{
    return Policy::Compute(query, vector, dimension);
}

// Stripe helpers: one warp scores rows start, start + step, ... of one segment or of one cache
// row's seeds into its Top-K. Callers pass (partition, active partitions), so a query's
// partitions cover every row exactly once ((0, 1) for one partition). All 32 lanes call together
// and join every Distance reduction; only lane 0 inserts. Rows go in increasing order.

// Row `row` is at segment.matrixOffset + row * segment.rowStride (the stride includes padding);
// its VID is entry `row` of the VID plane at segment.idsOffset. Only rows below validRows are read.
template <typename Policy, typename T>
__device__ __forceinline__ void ScoreSegmentStripe(const T *query, int dimension,
                                                   const GpuResidentSegment &segment,
                                                   std::uint64_t start, std::uint64_t step,
                                                   int lane, GpuPostingResult *output, int k)
{
    const auto *ids = reinterpret_cast<const SizeType *>(segment.data + segment.idsOffset);
    for (std::uint64_t row = start; row < segment.validRows; row += step)
    {
        const auto *vector = reinterpret_cast<const T *>(segment.data + segment.matrixOffset +
                                                         row * segment.rowStride);
        const float score = Distance<Policy>(query, vector, dimension);
        if (lane == 0)
            InsertUnique(output, k, ids[row], score);
    }
}

// Seeds of one cache row: entries [row.firstSeed, row.firstSeed + row.seedCount) of the seed
// arrays; seedPositions gives each seed's row in the head arena [head, dimension], seedIDs its
// VID. Seeds compete in the same Top-K as the posting rows.
template <typename Policy, typename T>
__device__ __forceinline__ void ScoreSeedStripe(const T *query, int dimension,
                                                const GpuCacheRow &row, const T *headArena,
                                                const std::uint32_t *seedPositions,
                                                const SizeType *seedIDs, std::uint64_t start,
                                                std::uint64_t step, int lane,
                                                GpuPostingResult *output, int k)
{
    for (std::uint64_t seed = start; seed < row.seedCount; seed += step)
    {
        const std::uint64_t index = row.firstSeed + seed;
        const T *vector = headArena + std::uint64_t(seedPositions[index]) * dimension;
        const float score = Distance<Policy>(query, vector, dimension);
        if (lane == 0)
            InsertUnique(output, k, seedIDs[index], score);
    }
}

// Partition rule shared by BuildResidentWorkPlan and BuildPostingWorkPlan: sets
// plan.estimatedWork and plan.activePartitions from plan.residualRows.
__device__ __forceinline__ void ChooseWorkPartitions(GpuResidentWorkPlan &plan, int dimension, int capacity,
                                                     std::uint64_t targetWorkPerWarp)
{
    // Cost model: each vector needs ceil(dimension / 32) lane passes.
    const std::uint64_t rounds = std::uint64_t((dimension + 31) / 32);

    // Saturate rather than wrap an extreme row count into a small workload.
    plan.estimatedWork = plan.residualRows > UINT64_MAX / rounds ? UINT64_MAX : plan.residualRows * rounds;

    // 1/4/8/16/32 warps per query by work vs targetWorkPerWarp, bounded by capacity and rows.
    int partitions = 1;

    // Ceiling division avoids multiplying the configurable uint64 target.
    const std::uint64_t needed = plan.estimatedWork / targetWorkPerWarp + (plan.estimatedWork % targetWorkPerWarp != 0);
    if (needed > 1 && capacity >= 4 && plan.residualRows >= 4)
        partitions = 4;
    if (needed > 4 && capacity >= 8 && plan.residualRows >= 8)
        partitions = 8;
    if (needed > 8 && capacity >= 16 && plan.residualRows >= 16)
        partitions = 16;
    if (needed > 16 && capacity >= 32 && plan.residualRows >= 32)
        partitions = 32;
    plan.activePartitions = partitions;
}

// Work plan of the segment-list scoring of routed misses, one thread per query: the residual
// rows are the validRows of segments [queryOffsets[q], queryOffsets[q + 1]).
__global__ void BuildPostingWorkPlan(const GpuResidentSegment *segments,
                                     const std::uint32_t *queryOffsets, int queryCount,
                                     int dimension, int capacity, std::uint64_t targetWorkPerWarp,
                                     GpuResidentWorkPlan *plans)
{
    const int queryID = blockIdx.x * blockDim.x + threadIdx.x;
    if (queryID >= queryCount)
        return;

    // Only posting vectors; representatives and head seeds are not scored here.
    GpuResidentWorkPlan plan;
    for (std::uint32_t segment = queryOffsets[queryID]; segment < queryOffsets[queryID + 1];
         ++segment)
        plan.residualRows += segments[segment].validRows;

    ChooseWorkPartitions(plan, dimension, capacity, targetWorkPerWarp);
    plans[queryID] = plan;
}

// Segment-list counterpart of SearchResidentPartitions (EnqueueMissScoring): one warp per
// (query, partition) over segments [queryOffsets[q], queryOffsets[q + 1]); no rows or seeds.
// Policy: ResidentDistancePolicy<T> for L2, ResidentDotPolicy<T> otherwise.
template <typename T, typename Policy = ResidentDistancePolicy<T>>
__global__ void SearchPostingSegments(const unsigned char *queries, int dimension, int k, int maxK,
                                      int queryCount, int capacity,
                                      const GpuResidentSegment *segments,
                                      const std::uint32_t *queryOffsets,
                                      const GpuResidentWorkPlan *plans, GpuPostingResult *results)
{
    const int lane = threadIdx.x & 31;
    const std::size_t warpID = (std::size_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    const std::size_t queryID = warpID / capacity;
    const int partition = int(warpID % capacity);

    if (queryID >= std::size_t(queryCount))
        return;
    const int active = plans[queryID].activePartitions;
    if (partition >= active)
        return;

    // Capacity 1 writes [Q, K] directly; otherwise each partition writes a private [Q, P, maxK]
    // heap and MergeResidentPartitions writes the final output.
    const std::size_t outputOffset = capacity == 1 ? queryID * k : (queryID * capacity + partition) * maxK;
    GpuPostingResult *output = results + outputOffset;
    for (int position = lane; position < k; position += 32)
        output[position] = {-1, FLT_MAX / 10};
    __syncwarp();

    const auto *query = reinterpret_cast<const T *>(queries) + queryID * dimension;

    for (std::uint32_t segmentIndex = queryOffsets[queryID];
         segmentIndex < queryOffsets[queryID + 1]; ++segmentIndex)
    {
        // Each source vector is scored once across the query's partitions, even in segment tails.
        const GpuResidentSegment segment = segments[segmentIndex];
        ScoreSegmentStripe<Policy>(query, dimension, segment, partition, active, lane, output, k);
    }
}

// Merges the partition Top-Ks into the final [query, k] results (sole final writer); only the
// partial storage uses maxK.
__global__ void MergeResidentPartitions(int queryCount, int k, int maxK, int capacity,
                                        const GpuResidentWorkPlan *plans,
                                        const GpuPostingResult *partitionResults, GpuPostingResult *results)
{
    const int lane = threadIdx.x & 31;
    const int queryID = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (queryID >= queryCount)
        return;

    GpuPostingResult *output = results + std::size_t(queryID) * k;
    for (int position = lane; position < k; position += 32)
        output[position] = {-1, FLT_MAX / 10};
    __syncwarp();

    if (lane != 0)
        return;
    const int active = plans[queryID].activePartitions;

    // Lane 0 folds every active partition's Top-K into the final list.
    for (int partition = 0; partition < active; ++partition)
    {
        const GpuPostingResult *partial = partitionResults + (std::size_t(queryID) * capacity + partition) * maxK;
        for (int position = 0; position < k; ++position)
            InsertUnique(output, k, partial[position].vectorID, partial[position].distance);
    }
}
