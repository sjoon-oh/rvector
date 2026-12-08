// Hit scoring kernels of the resident GPU QueryCache: BuildResidentWorkPlan and
// SearchResidentPartitions. Fragment of QueryCacheResident.cu, included only there inside its
// anonymous namespace, after PostingScoreKernels.cuh (stripe helpers, ChooseWorkPartitions).
#pragma once

// Builds each hit query's partition plan on the device (no D2H decision). Launched only when
// the partition capacity is above 1.
__global__ void BuildResidentWorkPlan(const GpuDecision *decisions, int dimension, int queryCount,
                                      int capacity, std::uint64_t targetWorkPerWarp,
                                      GpuResidentWorkPlan *plans)
{
    // One thread per query; non-hit queries keep the empty plan.
    const int queryID = blockIdx.x * blockDim.x + threadIdx.x;
    if (queryID >= queryCount)
        return;

    GpuResidentWorkPlan plan;
    const GpuDecision decision = decisions[queryID];
    if (decision.outcome != GpuOutcome::Hit)
    {
        plans[queryID] = plan;
        return;
    }

    // Rows to score: every selected seed and unique posting vector.
    plan.residualRows = decision.scoredRows;
    ChooseWorkPartitions(plan, dimension, capacity, targetWorkPerWarp);
    plans[queryID] = plan;
}

// Hit scoring: one warp per (query, partition), warpID = query * capacity + partition.
//  - capacity 1: one warp scores every row into the final [queryCount, k] list (no plan, `plans`
//    may be null) and also pads non-hit queries.
//  - capacity > 1: P = activePartitions (0 for non-hit); partition p scores rows p, p + P, ...
//    into a private Top-K at results[(query * capacity + p) * maxK] for MergeResidentPartitions.
// Policy is the index distance (ResidentDistancePolicy<T> or ResidentDotPolicy<T>).
template <typename T, typename Policy = ResidentDistancePolicy<T>>
__global__ void SearchResidentPartitions(const unsigned char *queries, int dimension, int k, int maxK, int queryCount,
                                         int capacity, DeviceRowTable table, const T *headArena,
                                         int candidateStride, const GpuDecision *decisions,
                                         const GpuNearSelection *nearSelections, const int *candidateIndices,
                                         int topM, int unionCapacity, const GpuResidentWorkPlan *plans,
                                         GpuPostingResult *results)
{
    const int lane = threadIdx.x & 31;
    const std::size_t warpID = (std::size_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    const std::size_t queryID = warpID / capacity;
    const int partition = int(warpID % capacity);
    if (queryID >= std::size_t(queryCount))
        return;

    // Direct mode (capacity 1): one active partition, no plan.
    const bool direct = capacity == 1;
    const int active = direct ? 1 : plans[queryID].activePartitions;

    // All lanes exit together before any shuffle.
    if (partition >= active)
        return;

    // Direct mode writes the final [Q,K] row; cooperating warps write private [Q,P,maxK] lists.
    const std::size_t outputOffset = direct ? queryID * k : (queryID * capacity + partition) * maxK;
    GpuPostingResult *output = results + outputOffset;
    for (int position = lane; position < k; position += 32)
        output[position] = {-1, FLT_MAX / 10};
    __syncwarp();

    const GpuDecision decision = decisions[queryID];

    // Only a direct-mode warp reaches a non-hit query; its padded row is the final result.
    if (decision.outcome != GpuOutcome::Hit)
        return;

    const auto *query = reinterpret_cast<const T *>(queries) + queryID * dimension;
    const GpuNearSelection *selected = nearSelections + queryID * topM;

    // Seeds and posting rows are striped; stripes visit rows in increasing order.
    for (unsigned int choice = 0; choice < decision.nearSelectedCount; ++choice)
    {
        // This partition's stripe of the row's seeds (start partition, step P).
        const DeviceRow view = table.Row(selected[choice].row);
        ScoreSeedStripe<Policy>(query, dimension, view.descriptor, headArena, view.seedPositions,
                                view.seedIDs, partition, active, lane, output, k);
    }

    const int *unique = candidateIndices + queryID * unionCapacity;
    for (unsigned int edge = 0; edge < decision.uniqueCandidates; ++edge)
    {
        const GpuResidentCandidate candidate = table.Candidate(unique[edge], candidateStride);
        const DeviceRow view = table.Row(unique[edge] / candidateStride);
        for (unsigned int segmentIndex = 0; segmentIndex < candidate.segmentCount; ++segmentIndex)
        {
            // Stripe of the segment (start partition, step P); each row is in exactly one stripe.
            const GpuResidentSegment segment = view.segments[candidate.firstSegment + segmentIndex];
            ScoreSegmentStripe<Policy>(query, dimension, segment, partition, active, lane, output,
                                       k);
        }
    }
}
