// Lookup kernels of the resident GPU QueryCache: ConvertQueries, BuildRouteMask, NearestTileWarp
// (nearest cached representatives over the GEMM dots), GateWarp (hit/miss and posting union) and
// the gate launch shape.
// Fragment of QueryCacheResident.cu, included only there inside its anonymous namespace, so it
// includes no header itself.
#pragma once

// One thread per query (128-thread blocks): typed query -> dense FP32 row [query, dimension] and
// squared norm (exact integer sum for byte types); resets the decision and top-M selections.
template <typename T>
__global__ void ConvertQueries(const unsigned char *typed, float *matrix, float *norms,
                               GpuDecision *decisions, int batch, int dimension,
                               GpuNearSelection *nearSelections, int topM)
{
    const int query = blockIdx.x * blockDim.x + threadIdx.x;
    if (query >= batch)
        return;

    const auto *values = reinterpret_cast<const T *>(typed) + std::size_t(query) * dimension;
    if constexpr (std::is_integral<T>::value)
    {
        unsigned int norm = 0;
        for (int column = 0; column < dimension; ++column)
        {
            const int value = values[column];
            matrix[std::size_t(query) * dimension + column] = float(value);
            norm += static_cast<unsigned int>(value * value);
        }

        norms[query] = float(norm);
    }
    else
    {
        float norm = 0.0f;

        // Float: FP32 norm summed in column order.
        for (int column = 0; column < dimension; ++column)
        {
            const float value = values[column];
            matrix[std::size_t(query) * dimension + column] = value;
            norm += value * value;
        }

        norms[query] = norm;
    }

    decisions[query] = {GpuOutcome::EmptyCache, -1, FLT_MAX / 10, 0};

    // Reset the top-M list so page scans insert into one ordered list.
    for (int choice = 0; choice < topM; ++choice)
        nearSelections[std::size_t(query) * topM + choice] = {-1, FLT_MAX / 10, 0};
}

// One thread per query, after Gate: route exactly the rows whose final lookup is not a Hit.
__global__ void BuildRouteMask(const GpuDecision *decisions, int batch, unsigned char *mask)
{
    const int query = blockIdx.x * blockDim.x + threadIdx.x;
    if (query >= batch)
        return;
    mask[query] = decisions[query].outcome != GpuOutcome::Hit ? 1 : 0;
}

// ---------------------------------------------------------------------------------------------
// Warp lookup kernels (one warp per query). Active rows have unique logical orders, so
// (distance, order) is a strict total order and results do not depend on the scan order.
// ---------------------------------------------------------------------------------------------

constexpr int LookupWarpsPerBlock = 4; // queries per 128-thread block
constexpr unsigned FullWarpMask = 0xffffffffu;

// One lane's candidate in a 32-column chunk; an invalid one loses every comparison.
struct NearestCandidate
{
    float score;
    std::uint64_t order;
    int row;
    std::uint64_t generation;
    bool valid;
};

// True when `left` is strictly nearer than `right` by (score, order); invalid entries are farthest.
__device__ __forceinline__ bool NearerCandidate(const NearestCandidate &left, const NearestCandidate &right)
{
    if (!left.valid)
        return false;
    if (!right.valid)
        return true;
    return left.score < right.score || (left.score == right.score && left.order < right.order);
}

// Scores one lookup tile's GEMM dots and keeps, per query, the nearest active row and the top-M
// active rows within their own radius (one warp per query, LookupWarpsPerBlock per block).
// Lane l scores column base + l of each 32-column chunk; the nearest row is a warp minimum by
// (score, order), and top-M insertion runs on lane 0 in column order.
// Dot (Cosine, InnerProduct): score = dotBaseSquare * (1 - cos(q, r)), independent of lengths;
// for base-length vectors it equals SPTAG's base^2 - q.r, the head_min radius scale.
template <bool Dot>
__global__ void NearestTileWarp(const float *dots, const float *queryNorms, const float *representativeNorms,
                                DeviceRowTable table, GpuDecision *decisions,
                                GpuNearSelection *nearSelections, int topM, int batch, int first,
                                int count, float dotBaseSquare)
{
    const int lane = threadIdx.x % 32;
    const int query = blockIdx.x * LookupWarpsPerBlock + threadIdx.x / 32;

    // `query` is warp-uniform, so the whole warp leaves together.
    if (query >= batch)
        return;

    GpuNearSelection *selected = nearSelections + std::size_t(query) * topM;

    // Lane 0 owns the running decision and the order of its nearest row (tie-breaker).
    GpuDecision best{};
    std::uint64_t bestOrder = 0;
    if (lane == 0)
    {
        best = decisions[query];
        if (best.row >= 0)
            bestOrder = table.Row(best.row).descriptor.order;
    }

    for (int base = 0; base < count; base += 32)
    {
        // Phase 1 (all lanes): score this lane's column in FP64 (absorbs the norm cancellation;
        // exact for byte types), then round to FP32.
        const int column = base + lane;
        NearestCandidate mine{0.0f, 0, -1, 0, false};
        bool withinRadius = false;
        if (column < count)
        {
            const int row = first + column;
            const GpuCacheRow descriptor = table.Row(row).descriptor;

            // Inactive cache rows hold no representative.
            if (descriptor.active)
            {
                float score;
                if constexpr (Dot)
                {
                    // base^2 * (1 - cosine) in FP64, clamped at 0; a zero vector scores base^2.
                    const double rowNorm = representativeNorms[row % MetadataPageRows];
                    const double lengths = sqrt(double(queryNorms[query]) * rowNorm);
                    const double cosine =
                        lengths > 0.0 ? double(dots[std::size_t(query) * count + column]) / lengths
                                      : 0.0;
                    score = fmaxf(float(double(dotBaseSquare) * (1.0 - cosine)), 0.0f);
                }
                else
                {
                    // Float rows can round an exact match below 0: clamp (byte rows are exact).
                    const double representativeNorm = representativeNorms[row % MetadataPageRows];
                    score = fmaxf(float(double(queryNorms[query]) + representativeNorm -
                                        2.0 * double(dots[std::size_t(query) * count + column])),
                                  0.0f);
                }

                mine = {score, descriptor.order, row, descriptor.generation, true};
                withinRadius = score <= descriptor.radiusSquared;
            }
        }

        // Phase 2: warp minimum of the chunk by (score, order); unique orders make it unique.
        NearestCandidate nearest = mine;
        for (int offset = 16; offset > 0; offset >>= 1)
        {
            NearestCandidate other;
            other.score = __shfl_down_sync(FullWarpMask, nearest.score, offset);
            other.order = __shfl_down_sync(FullWarpMask, nearest.order, offset);
            other.row = __shfl_down_sync(FullWarpMask, nearest.row, offset);
            other.generation = __shfl_down_sync(FullWarpMask, nearest.generation, offset);
            other.valid = __shfl_down_sync(FullWarpMask, int(nearest.valid), offset) != 0;
            if (NearerCandidate(other, nearest))
                nearest = other;
        }

        // Phase 3 (lane 0): merge the chunk minimum into `best` by (score, order).
        if (lane == 0 && nearest.valid &&
            (nearest.score < best.representativeDistance ||
             (nearest.score == best.representativeDistance && (best.row < 0 || nearest.order < bestOrder))))
        {
            best.row = nearest.row;
            best.rowGeneration = nearest.generation;
            best.representativeDistance = nearest.score;
            bestOrder = nearest.order;
        }

        // Phase 4: lane 0 inserts the within-radius lanes, in column order, into the bounded
        // (distance, order) top-M list.
        unsigned pending = __ballot_sync(FullWarpMask, withinRadius);
        while (pending)
        {
            const int source = __ffs(pending) - 1;
            pending &= pending - 1;
            const float score = __shfl_sync(FullWarpMask, mine.score, source);
            const std::uint64_t order = __shfl_sync(FullWarpMask, mine.order, source);
            const int row = __shfl_sync(FullWarpMask, mine.row, source);

            if (lane != 0)
                continue;

            int position = topM;
            for (int choice = 0; choice < topM; ++choice)
            {
                if (selected[choice].row < 0 || score < selected[choice].distance ||
                    (score == selected[choice].distance && order < selected[choice].order))
                {
                    position = choice;
                    break;
                }
            }

            if (position == topM)
                continue;

            // Shift worse choices right; the farthest choice is discarded at capacity.
            for (int choice = topM - 1; choice > position; --choice)
                selected[choice] = selected[choice - 1];

            const GpuCacheRow descriptor = table.Row(row).descriptor;
            selected[position] = {row, score, descriptor.generation, descriptor.order, descriptor.coverageRevision};
        }
    }

    // Lane 0 publishes the decision with the number of selected rows.
    if (lane == 0)
    {
        best.nearSelectedCount = 0;
        for (int choice = 0; choice < topM; ++choice)
            if (selected[choice].row >= 0)
                ++best.nearSelectedCount;
        decisions[query] = best;
    }
}

// Builds the deduplicated CID union of the selected rows and fixes each query's outcome, after
// the final lookup tile (one warp per query, warpsPerBlock per block). Only a complete union
// within capacity is a Hit (overflow -> CapacityMiss, never truncation); budgets count the
// deduplicated union. Equal CIDs are safe duplicates (epoch validation certified their coverage).
// Lane 0 does every check, counter and append in a fixed order; the lanes only share the
// duplicate search (lane l compares entries l, l + 32, ...). With `cachedIDs`, the union's
// posting IDs sit in shared memory [warpsPerBlock, unionCapacity].
__global__ void GateWarp(DeviceRowTable table, GpuDecision *decisions,
                         const GpuNearSelection *nearSelections, int *candidateIndices, int topM, int minSelectedRows,
                         int unionCapacity, int candidateStride, int batch, unsigned long long maxScoredRows,
                         unsigned long long maxRanges, int warpsPerBlock, bool cachedIDs)
{
    extern __shared__ SizeType gateUnionPostingIDs[];
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int query = blockIdx.x * warpsPerBlock + warp;

    // `query` is warp-uniform, so the whole warp leaves together.
    if (query >= batch)
        return;

    GpuDecision &decision = decisions[query];
    SizeType *priorIDs = cachedIDs ? gateUnionPostingIDs + std::size_t(warp) * unionCapacity : nullptr;

    // Phase 1 (lane 0): the checks before the union; `proceed` is broadcast to the warp.
    int proceed = 0;
    if (lane == 0)
    {
        if (decision.nearSelectedCount < static_cast<unsigned int>(minSelectedRows))
        {
            // Too few selected rows: ConfidenceMiss when a primary row exists (no flag written).
            if (decision.row >= 0)
                decision.outcome = GpuOutcome::ConfidenceMiss;
        }
        else if (decision.row >= 0)
        {
            if (!decision.nearSelectedCount)
                decision.outcome = GpuOutcome::ConfidenceMiss;
            else
                proceed = 1;
        }
    }

    if (!__shfl_sync(FullWarpMask, proceed, 0))
        return;

    const GpuNearSelection *selected = nearSelections + std::size_t(query) * topM;
    int *unique = candidateIndices + std::size_t(query) * unionCapacity;
    const unsigned int nearSelectedCount = decision.nearSelectedCount; // set by NearestTileWarp

    if (lane == 0)
    {
        decision.row = selected[0].row;
        decision.rowGeneration = selected[0].generation;
        decision.representativeDistance = selected[0].distance;
    }

    // Lane 0 owns the budget sums; every lane tracks `uniqueCount` identically (same votes).
    unsigned long long scored = 0, ranges = 0;
    unsigned int uniqueCount = decision.uniqueCandidates;

    // Phase 2: walk over the selected rows (re-validated) and their candidate lists.
    for (unsigned int choice = 0; choice < nearSelectedCount; ++choice)
    {
        const GpuCacheRow row = table.Row(selected[choice].row).descriptor;
        int status = 0; // 1 = stop (lane 0 wrote the outcome)
        if (lane == 0)
        {
            if (!row.active || row.generation != selected[choice].generation ||
                row.coverageRevision != selected[choice].coverageRevision ||
                selected[choice].distance > row.radiusSquared)
            {
                decision.outcome = GpuOutcome::ConfidenceMiss;
                status = 1;
            }
            else if (row.seedCount > maxScoredRows || scored > maxScoredRows - row.seedCount)
            {
                decision.outcome = GpuOutcome::CapacityMiss;
                status = 1;
            }
            else
            {
                scored += row.seedCount;
            }
        }

        if (__shfl_sync(FullWarpMask, status, 0))
            return;

        for (unsigned int edge = 0; edge < row.candidateCount; ++edge)
        {
            const int index = int(selected[choice].row * candidateStride + edge);
            const GpuResidentCandidate candidate = table.Candidate(index, candidateStride);
            if (lane == 0)
                ++decision.candidateOccurrences;

            // Duplicate search split across the lanes.
            bool found = false;
            for (unsigned int prior = lane; prior < uniqueCount; prior += 32)
            {
                const SizeType priorID =
                    cachedIDs ? priorIDs[prior] : table.Candidate(unique[prior], candidateStride).postingID;
                if (priorID == candidate.postingID)
                {
                    found = true;
                    break;
                }
            }

            if (__any_sync(FullWarpMask, found))
                continue;

            // Lane 0: the budget check on the deduplicated union, then the append.
            status = 0;
            if (lane == 0)
            {
                if (uniqueCount >= static_cast<unsigned int>(unionCapacity) ||
                    candidate.effectiveRows > maxScoredRows ||
                    scored > maxScoredRows - candidate.effectiveRows ||
                    candidate.segmentCount > maxRanges ||
                    ranges > maxRanges - candidate.segmentCount)
                {
                    decision.outcome = GpuOutcome::CapacityMiss;
                    status = 1;
                }
                else
                {
                    unique[uniqueCount] = index;
                    if (cachedIDs)
                        priorIDs[uniqueCount] = candidate.postingID;
                    decision.uniqueCandidates = uniqueCount + 1;
                    scored += candidate.effectiveRows;
                    ranges += candidate.segmentCount;
                }
            }

            if (__shfl_sync(FullWarpMask, status, 0))
                return;

            // The new entry (and its cached ID) must be visible to every lane's next search.
            __syncwarp();
            ++uniqueCount;
        }
    }

    if (lane == 0)
    {
        decision.scoredRows = scored;
        decision.outcome = scored ? GpuOutcome::Hit : GpuOutcome::DescriptorMiss;
    }
}

// GateWarp launch shape: warps per block and dynamic shared bytes of the cached union IDs
// ([warps, unionCapacity] SizeType). Halves the warps until they fit 48 KiB (no opt-in); if one
// warp does not fit, the cache is off (0 bytes) and GateWarp reads IDs through the row table.
struct GateLaunchShape
{
    int warpsPerBlock = LookupWarpsPerBlock;
    std::size_t sharedBytes = 0;
};

inline GateLaunchShape GateWarpShape(int unionCapacity)
{
    constexpr std::size_t sharedLimit = 48 * 1024;
    for (int warps = LookupWarpsPerBlock; warps >= 1; warps /= 2)
    {
        const std::size_t bytes = std::size_t(warps) * std::size_t(unionCapacity) * sizeof(SizeType);
        if (bytes <= sharedLimit)
            return {warps, bytes};
    }

    return {LookupWarpsPerBlock, 0};
}
