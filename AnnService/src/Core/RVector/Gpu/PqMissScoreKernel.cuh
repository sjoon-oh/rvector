// GPU scoring of the covered postings of misses inside the lookup submission. Included by
// QueryCacheResident.cu inside its anonymous namespace, after the PQ selection kernel.
// Per routed miss, these kernels build a CSR list of the epoch's resident segments covering the
// postings of its PQ record; PostingScoreKernels.cuh then scores them like resident rows.
// The slot holds its epoch until the final completion, and the final copy waits for routeReady
// (recorded after these kernels), so every segment read stays allocated without a lease.
#pragma once

namespace pq_miss_detail
{

// Miss scoring status of one query, copied to the host with the route packet (PqGpuMissStatus).
constexpr unsigned char kMissNone = static_cast<unsigned char>(PqGpuMissStatus::None);
constexpr unsigned char kMissScored = static_cast<unsigned char>(PqGpuMissStatus::Scored);
constexpr unsigned char kMissOverflow = static_cast<unsigned char>(PqGpuMissStatus::Overflow);

// Marker in the per-query segment counts for a query that gets no miss scoring.
constexpr std::uint32_t kNotScored = 0xffffffffu;

// Resident copy (row, candidate) of a covered posting; false if the epoch table lacks it (an
// inconsistency: the posting is skipped and the CPU coverage check rejects it).
__device__ bool CoveredCopy(const GpuResidentPostingTableView &table, const DeviceRowTable &rows, SizeType postingID,
                            const DeviceRow *&row, const GpuResidentCandidate *&candidate)
{
    const std::int32_t index = FindResidentPosting(table, postingID);
    if (index < 0)
        return false;

    const GpuResidentPostingEntry &entry = table.entries[index];
    row = &rows.Row(static_cast<int>(entry.cacheRow));
    candidate = &row->candidates[entry.candidateIndex];
    return true;
}

// Phase 1 (one thread per query): segment count of the query's covered copies, or kNotScored
// (not routed, a hit, or a record that is not Selected).
__global__ void CountMissSegments(int count, const unsigned char *rowMask,
                                  const GpuDecision *decisions, const unsigned char *records,
                                  PqRowSelectionShape shape, GpuResidentPostingTableView table,
                                  DeviceRowTable rows, std::uint32_t *counts)
{
    const int query = blockIdx.x * blockDim.x + threadIdx.x;
    if (query >= count)
        return;

    // Records start at multiples of RecordBytes() (16-byte aligned): read the header in place.
    const unsigned char *record = records + std::size_t(query) * shape.RecordBytes();
    const PqRowSelectionHeader &header = *reinterpret_cast<const PqRowSelectionHeader *>(record);
    if (rowMask[query] == 0 || decisions[query].outcome == GpuOutcome::Hit ||
        header.status != static_cast<std::uint32_t>(PqRowSelectionStatus::Selected))
    {
        counts[query] = kNotScored;
        return;
    }

    // Sum the segments of every covered copy (whole or prefix) the record lists.
    const auto *covered =
        reinterpret_cast<const PqCoveredPosting *>(record + shape.CoveredOffset());
    std::uint32_t segments = 0;
    for (std::uint32_t index = 0; index < header.coveredPostings; ++index)
    {
        const DeviceRow *row = nullptr;
        const GpuResidentCandidate *candidate = nullptr;
        if (CoveredCopy(table, rows, covered[index].postingID, row, candidate))
            segments += candidate->segmentCount;
    }

    counts[query] = segments;
}

// Phase 2 (one thread; at most maxBatch queries): CSR offsets in query order and statuses.
// A query that no longer fits gets Overflow and an empty range; later ones may still fit.
__global__ void ScanMissSegments(int count, const std::uint32_t *counts, std::uint32_t capacity,
                                 std::uint32_t *offsets, unsigned char *status)
{
    if (blockIdx.x != 0 || threadIdx.x != 0)
        return;

    std::uint32_t total = 0;
    for (int query = 0; query < count; ++query)
    {
        offsets[query] = total;
        const std::uint32_t segments = counts[query];
        if (segments == kNotScored)
        {
            status[query] = kMissNone;
            continue;
        }

        if (segments > capacity - total)
        {
            status[query] = kMissOverflow;
            continue;
        }

        total += segments;
        status[query] = kMissScored;
    }

    offsets[count] = total;
}

// Phase 3 (one thread per query): copies the query's segment descriptors into its CSR range
// (they point into the epoch's segments and are not owned).
__global__ void FillMissSegments(int count, const unsigned char *records, PqRowSelectionShape shape,
                                 GpuResidentPostingTableView table, DeviceRowTable rows,
                                 const std::uint32_t *offsets, const unsigned char *status,
                                 GpuResidentSegment *segments)
{
    const int query = blockIdx.x * blockDim.x + threadIdx.x;
    if (query >= count || status[query] != kMissScored)
        return;

    const unsigned char *record = records + std::size_t(query) * shape.RecordBytes();
    const PqRowSelectionHeader &header = *reinterpret_cast<const PqRowSelectionHeader *>(record);
    const auto *covered =
        reinterpret_cast<const PqCoveredPosting *>(record + shape.CoveredOffset());

    // Same walk as CountMissSegments, so exactly offsets[query + 1] - offsets[query] descriptors.
    std::uint32_t cursor = offsets[query];
    for (std::uint32_t index = 0; index < header.coveredPostings; ++index)
    {
        const DeviceRow *row = nullptr;
        const GpuResidentCandidate *candidate = nullptr;
        if (!CoveredCopy(table, rows, covered[index].postingID, row, candidate))
            continue;
        for (std::uint32_t edge = 0; edge < candidate->segmentCount; ++edge)
            segments[cursor++] = row->segments[candidate->firstSegment + edge];
    }
}

} // namespace pq_miss_detail
