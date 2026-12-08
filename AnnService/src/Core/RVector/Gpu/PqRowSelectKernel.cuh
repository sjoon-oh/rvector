// GPU PQ row selection kernel (PqRowSelection.h). Included by QueryCacheResident.cu inside its
// anonymous namespace (no relocatable device code), after BlockBitonicSort.cuh.
//
// One block per routed query:
//   1. plan (thread 0): route (CPU route rule), coverage, cold/covered groups, near rows, budget;
//   2. ADC table in shared memory;
//   3. per-query hash: covered VIDs, then cold rows keyed (position, row) by atomicMin;
//   4. candidates = cold rows whose key won, with ADC distances;
//   5. radix select of the rowBudget smallest keys, sorted, then grouped by cold posting.
#pragma once

namespace pq_select_detail
{

// Threads per block.
constexpr int kThreads = 256;

// Bucket values: covered 0, candidate 1 + PqPackRowKey(position, row), so covered always wins
// atomicMin. An empty bucket has VID -1.
constexpr std::uint32_t kEmptyValue = 0xffffffffu;
constexpr std::uint32_t kCoveredValue = 0;

// Scalars of one query's plan, written by thread 0 and read by the whole block.
struct PlanScalars
{
    std::uint32_t status;        // PqRowSelectionStatus
    std::uint32_t finished;      // 1: no row work after the plan
    std::uint32_t routeCount;
    std::uint32_t coldCount;
    std::uint32_t coveredCount;
    std::uint32_t rowBudget;     // R_eff: rows to choose (keys the radix select keeps)
    std::uint32_t hashMask;      // bucket count - 1 (power of two)
    std::uint64_t coldRows;      // rows of all cold postings (candidate upper bound)
    std::int32_t *hashVids;      // scratch: VID per bucket
    std::uint32_t *hashValues;   // scratch: smallest key per bucket
    std::uint64_t *candidates;   // scratch: candidate keys
    std::uint32_t candidateCount;
    std::uint32_t selectedCount;
    std::uint64_t prefix;        // radix select: fixed high bits of the threshold key
    std::uint64_t prefixMask;
    std::uint32_t rank;          // radix select: threshold rank within the prefix
};

// One route posting of the plan.
struct PlanEntry
{
    std::uint64_t start;  // first index of the posting's PQ list in pq.listVids
    std::uint32_t rows;   // rows of its PQ list
    SizeType posting;     // posting ID (read for cold postings only)
};

static_assert(sizeof(PlanEntry) == 16, "SharedBytes counts 16 bytes per route posting");

// Plan entries in dynamic shared memory (`limit` = routeLimit): cold postings fill from the front,
// covered ones from the back; together at most the route length, so they never meet.
struct PlanArrays
{
    PlanEntry *entries;
    std::uint32_t limit;

    __device__ __forceinline__ PlanEntry &Cold(std::uint32_t index) const
    {
        return entries[index];
    }

    __device__ __forceinline__ PlanEntry &Covered(std::uint32_t index) const
    {
        return entries[limit - 1 - index];
    }
};

// Bytes of one query coordinate: 4 for Float, 1 for UInt8 and Int8.
__device__ __forceinline__ std::size_t QueryValueBytes(VectorValueType valueType)
{
    return valueType == VectorValueType::Float ? sizeof(float) : 1;
}

// ADC table: table[s][c] = sum over subspace s of (query - centroid c)^2 for L2, or of
// -(query * centroid c) for Dot (base^2 is an order-preserving constant). One instance per element
// type (T sign-extends Int8); integer L2 sums are exact, others run in coordinate order.
template <typename T, bool Dot>
__device__ __forceinline__ void FillAdcTable(const T *query, const PqDeviceView &pq,
                                             std::uint32_t tableFloats, float *table)
{
    for (std::uint32_t index = threadIdx.x; index < tableFloats; index += blockDim.x)
    {
        const std::uint32_t subspace = index >> 8;
        const std::uint32_t centroid = index & 255u;

        float distance = 0.0f;
        for (std::uint32_t coordinate = 0; coordinate < pq.subDimension; ++coordinate)
        {
            const std::uint32_t dimension = subspace * pq.subDimension + coordinate;
            const float value = float(query[dimension]);
            const float center = pq.codebook[std::size_t(dimension) * 256 + centroid];
            if constexpr (Dot)
                distance -= value * center;
            else
                distance += (value - center) * (value - center);
        }

        table[index] = distance;
    }
}

// Home bucket of a VID in the per-query hash (Fibonacci hashing, top bits of vid * 2^64 / phi).
__device__ __forceinline__ std::uint32_t VidHome(SizeType vid, std::uint32_t mask)
{
    const std::uint64_t product = static_cast<std::uint64_t>(static_cast<std::uint32_t>(vid)) * 0x9E3779B97F4A7C15ULL;
    return static_cast<std::uint32_t>(product >> 32) & mask;
}

// Inserts `vid` (>= 0) and lowers its bucket value to `value`. Concurrent inserters of the same VID
// meet in one bucket: atomicCAS claims an empty bucket once, atomicMin keeps the smallest value.
__device__ void HashInsertMin(const PlanScalars &plan, SizeType vid, std::uint32_t value)
{
    std::uint32_t bucket = VidHome(vid, plan.hashMask);
    while (true)
    {
        const int previous = atomicCAS(&plan.hashVids[bucket], -1, static_cast<int>(vid));
        if (previous == -1 || previous == vid)
        {
            atomicMin(&plan.hashValues[bucket], value);
            return;
        }

        bucket = (bucket + 1) & plan.hashMask;
    }
}

// Smallest value stored for `vid`; the bucket exists (all inserts precede the block barrier).
__device__ std::uint32_t HashValue(const PlanScalars &plan, SizeType vid)
{
    std::uint32_t bucket = VidHome(vid, plan.hashMask);
    while (plan.hashVids[bucket] != vid)
        bucket = (bucket + 1) & plan.hashMask;
    return plan.hashValues[bucket];
}

// Block bitonic sort shared with the head matrix router (BlockBitonicSort.cuh).
using gpu_block_sort::BlockBitonicSort;
using gpu_block_sort::PowerOfTwoAtLeast;

// Rows of `posting` in the PQ member lists; `start` = its first VID index in pq.listVids.
// Requires posting < pq.postingCount.
__device__ __forceinline__ std::uint32_t ListOf(const PqDeviceView &pq, SizeType posting,
                                                std::uint64_t &start)
{
    start = pq.listOffsets[posting];
    return static_cast<std::uint32_t>(pq.listOffsets[posting + 1] - start);
}

// Route rule of SelectPostingsFromHeads (loop 1): ends at the first padding head or beyond the
// distance limit (float limit, double literal comparison).
__device__ __forceinline__ bool RouteEnds(const HeadMatrixRouteEntry &entry, float limitDist)
{
    return entry.headID == -1 ||
           (static_cast<double>(limitDist) > 0.1 && entry.distance > limitDist);
}

// Postings without rows are not part of a route (row count = member list length).
__device__ __forceinline__ bool PostingHasRows(const PqDeviceView &pq, SizeType posting)
{
    return pq.listOffsets[posting + 1] > pq.listOffsets[posting];
}

// Writes an empty row range for every cold posting (nothing to choose, or a skip budget).
__device__ void WriteRowsWithoutSelection(const PqRowSelectionLaunch &launch,
                                          const PlanScalars &plan, const PlanArrays &arrays,
                                          unsigned char *record, PqRowSelectionHeader &header)
{
    auto *cold = reinterpret_cast<PqColdPosting *>(record + launch.shape.ColdOffset());
    for (std::uint32_t position = 0; position < plan.coldCount; ++position)
    {
        cold[position].postingID = arrays.Cold(position).posting;
        cold[position].firstRow = 0;
        cold[position].rowCount = 0;
    }

    header.rowsWritten = 0;
}

// Phase 1 (thread 0): route, coverage, groups, near rows, budget and scratch reservation. Writes
// the header and covered postings; sets plan.finished when no row work remains. `route` holds
// routeLimit posting IDs in the key area (unused before phase 5; avoids a per-thread stack array).
__device__ void PlanQuery(const PqRowSelectionLaunch &launch, int query, PlanScalars &plan,
                          PlanArrays &arrays, SizeType *route, unsigned char *record)
{
    PqRowSelectionHeader &header = *reinterpret_cast<PqRowSelectionHeader *>(record);
    header = PqRowSelectionHeader();
    plan.finished = 1;
    plan.coldCount = 0;
    plan.coveredCount = 0;
    plan.routeCount = 0;

    // A head outside the PQ member lists (before the first padding entry) fails the route, as on
    // the CPU: UnknownHead.
    const HeadMatrixRouteEntry *heads = launch.heads + std::size_t(query) * launch.headCapacity;
    const PqDeviceView &pq = launch.pq;
    for (int position = 0; position < launch.headCapacity && heads[position].headID != -1; ++position)
    {
        const SizeType head = heads[position].headID;
        if (head < 0 || static_cast<std::uint64_t>(head) >= pq.postingCount)
        {
            header.status = static_cast<std::uint32_t>(PqRowSelectionStatus::UnknownHead);
            plan.status = header.status;
            return;
        }
    }

    // Route postings in route order, kept in `route` so heads and offsets are read once.
    const float limitDist = heads[0].distance * launch.rules.maxDistRatio;
    for (int position = 0; position < launch.rules.routeLimit; ++position)
    {
        const HeadMatrixRouteEntry entry = heads[position];
        if (RouteEnds(entry, limitDist))
            break;
        if (PostingHasRows(pq, entry.headID))
            route[plan.routeCount++] = entry.headID;
    }

    header.routePostings = plan.routeCount;

    // Groups in route order: covered = wholly resident postings, cold = the other route postings.
    auto *coveredOut = reinterpret_cast<PqCoveredPosting *>(record + launch.shape.CoveredOffset());

    // Rows of all route postings; bounds the distinct VIDs the hash receives.
    std::uint64_t expected = 0;

    // The first nearCount route postings are near (route postings are distinct).
    const std::uint32_t nearCount = PqNearPostingCount(plan.routeCount, launch.rules.nearPercent);
    std::uint64_t coldNearRows = 0;
    std::uint64_t coveredNearRows = 0;
    std::uint32_t nearColdPostings = 0;
    for (std::uint32_t position = 0; position < plan.routeCount; ++position)
    {
        const SizeType posting = route[position];
        const bool near = position < nearCount;
        std::uint64_t start = 0;
        const std::uint32_t count = ListOf(pq, posting, start);
        const std::uint32_t coveredRows = PqCoveredRows(launch.residentPostings, posting, count);
        expected += count;
        if (coveredRows != 0)
        {
            // Covered: every row counts as covered (whole copy); never cold.
            const std::uint32_t index = plan.coveredCount++;
            PlanEntry &entry = arrays.Covered(index);
            entry.start = start;
            entry.rows = count;
            entry.posting = posting;

            // Posting ID and copy row count reach the host only through the record.
            coveredOut[index].postingID = posting;
            coveredOut[index].coveredRows = coveredRows;

            if (near)
                coveredNearRows += count;
        }
        else
        {
            // Cold group: read from the SSD.
            const std::uint32_t index = plan.coldCount++;
            PlanEntry &entry = arrays.Cold(index);
            entry.start = start;
            entry.rows = count;
            entry.posting = posting;

            if (near)
            {
                coldNearRows += count;
                ++nearColdPostings;
            }
        }
    }

    header.coldPostings = plan.coldCount;
    header.coveredPostings = plan.coveredCount;
    header.status = static_cast<std::uint32_t>(PqRowSelectionStatus::Selected);
    plan.status = header.status;

    // Nothing offered (no cold posting): no decision, no rows.
    if (plan.coldCount == 0)
    {
        WriteRowsWithoutSelection(launch, plan, arrays, record, header);
        return;
    }

    // Row budget; a skip writes only empty cold entries.
    const PqRowBudget budget = PqDecideRowBudget(coldNearRows, coveredNearRows, launch.rules);
    header.decided = 1;
    header.skipped = budget.skip ? 1 : 0;
    header.rowBudget = budget.rows;
    header.coldSharePermille = budget.coldSharePermille;
    header.nearPostings = nearCount;
    header.nearColdPostings = nearColdPostings;

    if (budget.skip)
    {
        WriteRowsWithoutSelection(launch, plan, arrays, record, header);
        return;
    }

    plan.rowBudget = budget.rows;

    // Scratch: hash buckets (power of two >= 2 * expected, at least 64) and one key per cold row,
    // reserved by one atomicAdd on the slot's cursor; a full scratch ends the query.
    plan.coldRows = 0;
    for (std::uint32_t index = 0; index < plan.coldCount; ++index)
    {
        plan.coldRows += arrays.Cold(index).rows;
        if (arrays.Cold(index).rows > kPqMaxRowInKey + 1)
        {
            // Row number beyond the key's row field: no selection, like a full scratch.
            header = PqRowSelectionHeader();
            header.status = static_cast<std::uint32_t>(PqRowSelectionStatus::Overflow);
            plan.status = header.status;
            return;
        }
    }

    std::uint64_t buckets = 64;
    while (buckets < 2 * expected)
        buckets <<= 1;
    const std::uint64_t hashBytes = buckets * (sizeof(std::int32_t) + sizeof(std::uint32_t));
    const std::uint64_t bytes = (hashBytes + plan.coldRows * sizeof(std::uint64_t) + 15) / 16 * 16;

    const unsigned long long offset =
        atomicAdd(launch.scratchCursor, static_cast<unsigned long long>(bytes));
    if (offset + bytes > launch.scratchBytes)
    {
        header = PqRowSelectionHeader();
        header.status = static_cast<std::uint32_t>(PqRowSelectionStatus::Overflow);
        plan.status = header.status;
        return;
    }

    auto *base = static_cast<unsigned char *>(launch.scratch) + offset;
    plan.hashMask = static_cast<std::uint32_t>(buckets - 1);
    plan.hashVids = reinterpret_cast<std::int32_t *>(base);
    plan.hashValues = reinterpret_cast<std::uint32_t *>(base + buckets * sizeof(std::int32_t));
    plan.candidates = reinterpret_cast<std::uint64_t *>(base + hashBytes);
    plan.candidateCount = 0;
    plan.finished = 0;
}

// One block per query (unrouted queries only write a NotRouted header). Dot selects the
// inner-product ADC table (Cosine, InnerProduct).
template <bool Dot>
__global__ void __launch_bounds__(kThreads) PqSelectRows(PqRowSelectionLaunch launch)
{
    const int query = blockIdx.x;
    unsigned char *record = launch.records + std::size_t(query) * launch.shape.RecordBytes();
    if (launch.rowMask[query] == 0)
    {
        if (threadIdx.x == 0)
            *reinterpret_cast<PqRowSelectionHeader *>(record) = PqRowSelectionHeader();
        return;
    }

    // Dynamic shared memory: ADC table [subspaces][256] floats, plan entries, key area (kept keys;
    // the route in phase 1). Static: plan scalars and the radix histogram.
    extern __shared__ __align__(16) unsigned char sharedBytes[];
    __shared__ PlanScalars plan;
    __shared__ std::uint32_t histogram[256];

    const PqDeviceView &pq = launch.pq;
    const std::uint32_t tableFloats = pq.subspaces * 256;
    auto *table = reinterpret_cast<float *>(sharedBytes);
    const std::uint32_t limit = launch.shape.routeLimit;
    unsigned char *cursor = sharedBytes + std::size_t(tableFloats) * sizeof(float);

    // 256 floats per subspace keep the entries and keys behind the table 8-byte aligned.
    PlanArrays arrays;
    arrays.limit = limit;
    arrays.entries = reinterpret_cast<PlanEntry *>(cursor);
    cursor += std::size_t(limit) * sizeof(PlanEntry);
    auto *kept = reinterpret_cast<std::uint64_t *>(cursor);

    // Phase 1: sequential plan; the key area holds the route.
    if (threadIdx.x == 0)
        PlanQuery(launch, query, plan, arrays, reinterpret_cast<SizeType *>(kept), record);
    __syncthreads();
    if (plan.finished)
        return;

    PqRowSelectionHeader &header = *reinterpret_cast<PqRowSelectionHeader *>(record);

    // Phase 2: ADC table; element type chosen once per block. Rows are dimension x element size.
    const std::size_t rowBytes = std::size_t(launch.dimension) * QueryValueBytes(launch.valueType);
    const unsigned char *rawQuery =
        static_cast<const unsigned char *>(launch.typedQueries) + std::size_t(query) * rowBytes;

    if (launch.valueType == VectorValueType::Float)
        FillAdcTable<float, Dot>(reinterpret_cast<const float *>(rawQuery), pq, tableFloats, table);
    else if (launch.valueType == VectorValueType::Int8)
        FillAdcTable<signed char, Dot>(reinterpret_cast<const signed char *>(rawQuery), pq,
                                       tableFloats, table);
    else
        FillAdcTable<unsigned char, Dot>(rawQuery, pq, tableFloats, table);

    // Phase 3a: empty hash.
    for (std::uint32_t bucket = threadIdx.x; bucket <= plan.hashMask; bucket += blockDim.x)
    {
        plan.hashVids[bucket] = -1;
        plan.hashValues[bucket] = kEmptyValue;
    }

    __syncthreads();

    // Phase 3b: covered VIDs take the covered marker.
    for (std::uint32_t index = 0; index < plan.coveredCount; ++index)
    {
        const std::int32_t *members = pq.listVids + arrays.Covered(index).start;
        for (std::uint32_t row = threadIdx.x; row < arrays.Covered(index).rows;
             row += blockDim.x)
        {
            const SizeType vid = members[row];
            if (vid >= 0)
                HashInsertMin(plan, vid, kCoveredValue);
        }
    }

    // Phase 3c: every cold row offers its key; the smallest key of a VID is its first appearance.
    for (std::uint32_t position = 0; position < plan.coldCount; ++position)
    {
        const std::int32_t *members = pq.listVids + arrays.Cold(position).start;
        for (std::uint32_t row = threadIdx.x; row < arrays.Cold(position).rows;
             row += blockDim.x)
        {
            const SizeType vid = members[row];
            if (vid >= 0)
                HashInsertMin(plan, vid, 1u + PqPackRowKey(position, row));
        }
    }

    __syncthreads();

    // Phase 4: candidates (rows whose key won) with ADC distances; an uncoded VID gets +inf (last).
    for (std::uint32_t position = 0; position < plan.coldCount; ++position)
    {
        const std::int32_t *members = pq.listVids + arrays.Cold(position).start;
        for (std::uint32_t row = threadIdx.x; row < arrays.Cold(position).rows;
             row += blockDim.x)
        {
            const SizeType vid = members[row];
            const std::uint32_t key = PqPackRowKey(position, row);
            if (vid < 0 || HashValue(plan, vid) != key + 1u)
                continue;

            float distance = __int_as_float(0x7f800000); // +inf
            if (static_cast<std::uint64_t>(vid) < pq.vectorCount)
            {
                const std::uint8_t *code = pq.codes + std::size_t(vid) * pq.subspaces;
                distance = 0.0f;
                for (std::uint32_t subspace = 0; subspace < pq.subspaces; ++subspace)
                    distance += table[subspace * 256 + code[subspace]];
            }

            // Order-preserving distance bits (L2 >= 0 as is; Dot: flip the sign bit of positives,
            // all bits of negatives). The low half (position, row) breaks ties.
            std::uint32_t bits = __float_as_uint(distance);
            if (Dot)
                bits ^= (bits & 0x80000000u) ? 0xffffffffu : 0x80000000u;
            const std::uint64_t full = (static_cast<std::uint64_t>(bits) << 32) | key;

            const std::uint32_t candidate = atomicAdd(&plan.candidateCount, 1u);
            plan.candidates[candidate] = full;
        }
    }

    __syncthreads();
    if (threadIdx.x == 0)
    {
        header.candidateRows = plan.candidateCount;
        plan.selectedCount = 0;
        plan.prefix = 0;
        plan.prefixMask = 0;
        plan.rank = plan.rowBudget;
    }

    __syncthreads();

    // Phase 5a: with more candidates than rowBudget, an 8-bit radix select fixes the threshold key
    // one byte at a time (keys are unique).
    const std::uint32_t candidateCount = plan.candidateCount;
    const bool selectAll = candidateCount <= plan.rowBudget;
    if (!selectAll)
    {
        for (int shift = 56; shift >= 0; shift -= 8)
        {
            for (std::uint32_t bin = threadIdx.x; bin < 256; bin += blockDim.x)
                histogram[bin] = 0;
            __syncthreads();

            for (std::uint32_t index = threadIdx.x; index < candidateCount; index += blockDim.x)
            {
                const std::uint64_t key = plan.candidates[index];
                if ((key & plan.prefixMask) == plan.prefix)
                    atomicAdd(&histogram[(key >> shift) & 255u], 1u);
            }

            __syncthreads();
            if (threadIdx.x == 0)
            {
                // The bin holding the rank-th smallest key under the current prefix.
                std::uint32_t below = 0;
                std::uint32_t bin = 0;
                while (below + histogram[bin] < plan.rank)
                {
                    below += histogram[bin];
                    ++bin;
                }

                plan.rank -= below;
                plan.prefix |= static_cast<std::uint64_t>(bin) << shift;
                plan.prefixMask |= 255ULL << shift;
            }

            __syncthreads();
        }
    }

    // Phase 5b: keep all keys or those <= threshold (exactly min(candidateCount, rowBudget)), sort.
    for (std::uint32_t index = threadIdx.x; index < candidateCount; index += blockDim.x)
    {
        const std::uint64_t key = plan.candidates[index];
        if (selectAll || key <= plan.prefix)
            kept[atomicAdd(&plan.selectedCount, 1u)] = key;
    }

    __syncthreads();
    const std::uint32_t keptCount = plan.selectedCount;
    BlockBitonicSort(kept, keptCount, PowerOfTwoAtLeast(keptCount > 0 ? keptCount : 1));

    // Phase 5c (thread 0): re-key by the low 32 bits (position, row) so the second sort groups the
    // rows by cold posting.
    if (threadIdx.x == 0)
    {
        for (std::uint32_t index = 0; index < keptCount; ++index)
            kept[index] = static_cast<std::uint32_t>(kept[index]);
        header.selectedRows = keptCount;
    }

    __syncthreads();
    BlockBitonicSort(kept, keptCount, PowerOfTwoAtLeast(keptCount > 0 ? keptCount : 1));

    // Phase 6 (thread 0): rows grouped by cold posting, ascending inside a posting.
    if (threadIdx.x == 0)
    {
        auto *cold = reinterpret_cast<PqColdPosting *>(record + launch.shape.ColdOffset());
        auto *rows = reinterpret_cast<std::uint32_t *>(record + launch.shape.RowOffset());
        std::uint32_t cursorRow = 0;
        std::uint32_t next = 0;
        for (std::uint32_t position = 0; position < plan.coldCount; ++position)
        {
            cold[position].postingID = arrays.Cold(position).posting;
            cold[position].firstRow = cursorRow;
            while (next < keptCount &&
                   PqKeyPosition(static_cast<std::uint32_t>(kept[next])) == position)
                rows[cursorRow++] = PqKeyRow(static_cast<std::uint32_t>(kept[next++]));
            cold[position].rowCount = cursorRow - cold[position].firstRow;
        }

        header.rowsWritten = cursorRow;
    }
}

// Key area bytes: the larger of the kept keys (R = maxRows) and the phase-1 route list.
inline std::size_t KeyAreaBytes(std::uint32_t routeLimit, std::uint32_t maxRows)
{
    const std::size_t keys = std::size_t(PqKeptKeyCapacity(maxRows)) * sizeof(std::uint64_t);
    const std::size_t route = std::size_t(routeLimit) * sizeof(SizeType);
    return keys > route ? keys : route;
}

// Dynamic shared memory of one PqSelectRows block: ADC table, plan entries and key area.
inline std::size_t SharedBytes(std::uint32_t subspaces, std::uint32_t routeLimit,
                               std::uint32_t maxRows)
{
    const std::size_t table = std::size_t(subspaces) * 256 * sizeof(float);
    const std::size_t entries = std::size_t(routeLimit) * sizeof(PlanEntry);
    return table + entries + KeyAreaBytes(routeLimit, maxRows);
}

// Static shared memory allowance (plan scalars, histogram, alignment) used to decide on asking for
// more than 48 KiB; RequirePqSelectionSharedMemory checks the exact compiled size.
constexpr std::size_t kStaticSharedAllowance = 2048;
static_assert(sizeof(PlanScalars) + 256 * sizeof(std::uint32_t) < kStaticSharedAllowance,
              "The static shared memory of the selection kernel exceeds its allowance");

} // namespace pq_select_detail
