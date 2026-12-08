// Residency publication preparation: mutation planning, segment checks, posting preparation
// and epoch input construction.
#include "src/Core/RVector/Core/Residency/ResidencyImpl.h"

namespace SPTAG
{
namespace RVECTOR
{

// Diffs the proposed rows against the current ones (by generation and pointer identity) into a
// Mutation. Does not modify live state.
Residency::Impl::Mutation Residency::Impl::PrepareMutation(
    const std::deque<std::shared_ptr<OwnedRow>> &next) const
{
    Mutation mutation;
    mutation.totals = activeTotals;
    mutation.segmentBytes = activeSegmentBytes;
    mutation.activePostings = postingDirectory.size();

    // Only inserted, removed or changed rows walk their posting edges.
    std::unordered_map<std::uint64_t, const OwnedRow *> previous;
    std::unordered_set<std::uint64_t> survivors;
    previous.reserve(rows.size());
    survivors.reserve(next.size());
    for (const auto &row : rows)
        previous.emplace(row->generation, row.get());

    std::map<SizeType, std::shared_ptr<OwnedPosting>> proposedOwners;

    // Adds or removes one row's edges in the proposed totals and per-CID reverse lists (copied
    // from the live list on first touch).
    const auto changeEdges = [&](const OwnedRow &row, bool add) {
        ChangeTotal(mutation.totals.seeds, row.totals.seeds, add);
        ChangeTotal(mutation.totals.candidates, row.totals.candidates, add);
        ChangeTotal(mutation.totals.segments, row.totals.segments, add);

        for (const auto &posting : row.postings)
        {
            const SizeType cid = posting->postingID;
            auto found = mutation.reverseNodes.find(cid);
            if (found == mutation.reverseNodes.end())
            {
                const auto current = reverseRows.find(cid);
                found =
                    mutation.reverseNodes
                        .emplace(cid, current == reverseRows.end() ? std::vector<std::uint64_t>{} : current->second)
                        .first;
                mutation.touched.push_back(cid);
                proposedOwners.emplace(cid, posting);
            }

            std::vector<std::uint64_t> &references = found->second;
            if (add)
                references.push_back(row.generation);
            else
            {
                const auto target = std::find(references.begin(), references.end(), row.generation);
                if (target == references.end())
                    throw std::logic_error("Missing resident reverse reference");
                references.erase(target);
            }
        }
    };

    // Pass 1: a new row adds its edges; a changed row (same generation, other postings) swaps.
    for (const auto &row : next)
    {
        survivors.insert(row->generation);

        const auto old = previous.find(row->generation);
        if (old == previous.end())
            changeEdges(*row, true);
        else if (old->second != row.get() && old->second->postings != row->postings)
        {
            // Shared CIDs cancel out before physical accounting.
            changeEdges(*old->second, false);
            changeEdges(*row, true);
        }

        if (old == previous.end() || old->second != row.get())
        {
            mutation.changedCacheRows.push_back(static_cast<std::uint32_t>(row->cacheRow));
            mutation.rowNodes.emplace(row->generation, row.get());
        }
    }

    // Pass 2: rows missing from the proposed list remove their edges.
    for (const auto &row : rows)
    {
        if (!survivors.count(row->generation))
        {
            changeEdges(*row, false);
            mutation.removedGenerations.push_back(row->generation);
            mutation.changedCacheRows.push_back(static_cast<std::uint32_t>(row->cacheRow));
        }
    }

    // Sorted and unique: the GPU epoch builder's cache row delta.
    std::sort(mutation.changedCacheRows.begin(), mutation.changedCacheRows.end());
    mutation.changedCacheRows.erase(
        std::unique(mutation.changedCacheRows.begin(), mutation.changedCacheRows.end()),
        mutation.changedCacheRows.end());

    // Vacated cache rows not yet in the free list return to it at commit.
    for (const auto cacheRow : mutation.changedCacheRows)
    {
        const bool occupied = std::any_of(
            next.begin(), next.end(), [&](const auto &row) { return row->cacheRow == cacheRow; });
        if (!occupied && !freeCacheRows.count(cacheRow))
            mutation.freeCacheRowNodes.insert(cacheRow);
    }

    // Prepare map nodes now so the commit inserts without allocating; failure edits no state.
    for (const auto cid : mutation.touched)
    {
        auto &references = mutation.reverseNodes.at(cid);
        std::sort(references.begin(), references.end());

        const auto current = postingDirectory.find(cid);
        if (references.empty())
        {
            if (current != postingDirectory.end())
            {
                mutation.removedOwners.insert(current->second.get());
                ChangeTotal(mutation.removedBytes, current->second->segmentBytes, true);
                --mutation.activePostings;
            }
        }
        else
        {
            auto owner = current != postingDirectory.end() ? current->second : proposedOwners.at(cid);
            mutation.directoryNodes.emplace(cid, owner);
            if (current == postingDirectory.end())
            {
                mutation.addedOwners.push_back(owner);
                ChangeTotal(mutation.addedBytes, owner->segmentBytes, true);
                ++mutation.activePostings;
            }
        }
    }

    ChangeTotal(mutation.segmentBytes, mutation.removedBytes, false);
    ChangeTotal(mutation.segmentBytes, mutation.addedBytes, true);
    return mutation;
}

// Checks one segment and returns its byte layout (matrix: validRows x vector bytes).
Residency::Impl::ValidatedSegment Residency::Impl::ValidateSegment(
    const HostSegment &source, std::uint64_t expectedRow, std::uint64_t endRowLimit,
    const SegmentErrors &errors) const
{
    // Rows: non-empty, contiguous, within the row limit; plane sizes must not overflow.
    ValidatedSegment layout;
    std::uint64_t matrixBytes = 0;
    std::uint64_t idsBytes = 0;
    if (source.validRows == 0 || source.firstSourceRow != expectedRow ||
        !CheckedPostingAdd(expectedRow, source.validRows, layout.endRow) || layout.endRow > endRowLimit ||
        !CheckedPostingMultiply(source.validRows,
                                GpuVectorBytes(config.valueType, config.dimension), matrixBytes) ||
        !CheckedPostingMultiply(source.validRows, sizeof(SizeType), idsBytes) ||
        !CheckedPostingAdd(matrixBytes, alignof(SizeType) - 1, layout.alignedMatrix))
        throw std::invalid_argument(errors.coverage);

    // The VID plane starts at the matrix size rounded up to SizeType alignment.
    layout.alignedMatrix -= layout.alignedMatrix % alignof(SizeType);
    if (!CheckedPostingAdd(layout.alignedMatrix, idsBytes, layout.bytes) ||
        layout.bytes > config.maxSegmentBytes ||
        layout.bytes > (std::numeric_limits<std::size_t>::max)())
        throw std::invalid_argument(errors.byteLimit);

    // The immutable segment data must have exactly this final layout.
    if (!source.data || source.data->size() != layout.bytes)
        throw std::invalid_argument(errors.bytes);
    return layout;
}

// Describes a validated segment: unpadded rows at offset 0, VIDs at idsOffset. The decoded data
// is uploaded later as is; `segment` is filled then.
void Residency::Impl::AppendSegment(OwnedPosting &posting, const HostSegment &source,
                                    const ValidatedSegment &layout, std::uint64_t firstRow) const
{
    OwnedSegment segment;
    segment.descriptor.segmentBytes = layout.bytes;
    segment.descriptor.matrixOffset = 0;
    segment.descriptor.idsOffset = layout.alignedMatrix;
    segment.descriptor.rowStride = GpuVectorBytes(config.valueType, config.dimension);
    segment.descriptor.firstSourceRow = firstRow;
    segment.descriptor.validRows = source.validRows;
    segment.descriptor.postingID = posting.postingID;
    segment.pendingUpload = source.data;

    posting.segments.push_back(std::move(segment));

    ChangeTotal(posting.segmentBytes, layout.bytes, true);
}

// Validates one posting input and returns its owner: an existing resident, staged or token
// owner for reuse, else a new owner whose segments are [matrix][pad][VIDs] (uploaded later).
// Every row is certified against the canonical VID mirror, also on reuse.
std::shared_ptr<OwnedPosting> Residency::Impl::PreparePosting(
    const HostPosting &input, const std::map<SizeType, std::shared_ptr<OwnedPosting>> *staged)
{
    if (input.postingID < 0 || input.postingID == MaxSize || input.effectiveRows == 0)
        throw std::invalid_argument("Invalid resident Posting identity/extent");

    // Existing owner of this CID: committed directory, then staged set.
    std::shared_ptr<OwnedPosting> existing;
    const auto active = postingDirectory.find(input.postingID);
    if (active != postingDirectory.end())
        existing = active->second;
    if (!existing && staged)
    {
        const auto prepared = staged->find(input.postingID);
        if (prepared != staged->end())
            existing = prepared->second;
    }

    // A READY token must come from this manager for the same layout/CID.
    if (input.readyToken)
    {
        // Only the certified READY path issues tokens; still check device/layout.
        const residency_detail::ResidentPostingCertificate &token = *input.readyToken->state_->certificate;
        const residency_detail::ResidentPostingDescriptor &tokenDescriptor = *token.descriptor;
        if (tokenDescriptor.valueType != config.valueType ||
            tokenDescriptor.dimension != config.dimension || tokenDescriptor.device != config.device ||
            token.authority != tokenAuthority || token.posting->postingID != input.postingID ||
            token.posting->effectiveRows != input.effectiveRows ||
            (existing && existing != token.posting))
            throw std::invalid_argument("READY reuse token identity mismatch");

        existing = token.posting;
    }

    // Reuse only with the same row count.
    if (existing && existing->effectiveRows != input.effectiveRows)
        throw std::invalid_argument(QueryCacheExtentChangedReason);

    // Pure reuse: no segments supplied.
    if (input.segments.empty())
    {
        if (!existing)
            throw std::invalid_argument("Reuse requested for a nonresident Posting");

        ObserveReuse(*existing);
        return existing;
    }

    // New owner: segments must cover rows [0, effectiveRows) contiguously.
    auto posting = std::make_shared<OwnedPosting>();

    // One table reference per certified row; on a throw the lease releases the rows so far.
    posting->canonicalVids = CanonicalVidLease(canonicalTable);
    posting->postingID = input.postingID;
    posting->effectiveRows = input.effectiveRows;

    const SegmentErrors originalSegmentErrors = {
        "Incomplete/noncontiguous original Posting coverage", "Resident segment exceeds byte limit",
        "Invalid immutable decoded Posting planes"};
    std::uint64_t expectedRow = 0;

    for (const auto &source : input.segments)
    {
        const auto layout =
            ValidateSegment(source, expectedRow, input.effectiveRows, originalSegmentErrors);

        const unsigned char *coordinates = source.data->data();
        const unsigned char *segmentIDs = coordinates + layout.alignedMatrix;

        // Exact reserve: validRows is bounded by the checked segment size.
        posting->canonicalVids.Reserve(static_cast<std::size_t>(source.validRows));

        // Certify each row; lease index i is source row i (segments are contiguous from 0).
        for (std::size_t row = 0; row < source.validRows; ++row)
        {
            // Copy with memcpy: no typed objects inside byte storage.
            SizeType vectorID = 0;
            std::memcpy(&vectorID, segmentIDs + row * sizeof(SizeType), sizeof(SizeType));

            // A supplied row must match the existing owner's VID at the same index.
            if (existing && expectedRow + row < existing->canonicalVids.vids.size() &&
                existing->canonicalVids.vids.at(expectedRow + row) != vectorID)
                throw std::invalid_argument("Immutable resident original row VID changed");

            CertifyVector(posting->canonicalVids, vectorID,
                          coordinates + row * GpuVectorBytes(config.valueType, config.dimension));
        }

        if (existing)
        {
            // Validated again, but the certified owner needs no decode or DMA.
            expectedRow = layout.endRow;
            continue;
        }

        AppendSegment(*posting, source, layout, expectedRow);
        expectedRow = layout.endRow;
    }

    if (expectedRow != input.effectiveRows)
        throw std::invalid_argument("READY segment must cover every effective original row");

    if (existing)
    {
        ObserveReuse(*existing);
        return existing;
    }

    return posting;
}

// Builds the GPU epoch input, sharing immutable row-local arrays. Generation sets the GPU tie
// order independently of physical cache rows.
GpuEpochInput Residency::Impl::BuildInput(const std::deque<std::shared_ptr<OwnedRow>> &next,
                                                              const std::shared_ptr<EpochLifetime> &lifetime,
                                                              std::uint64_t nextGeneration,
                                                              const Mutation &mutation) const
{
    GpuEpochInput input;
    input.valueType = config.valueType;
    input.dimension = config.dimension;
    input.epochGeneration = nextGeneration;
    input.persistentSegmentOwner = lifetime;

    auto recencyView = std::make_shared<RecencyView>();
    recencyView->clock = recencyClock;
    input.recencyView = recencyView;

    // Share the current epoch's rows; only changedCacheRows are rebuilt (cache row delta).
    if (currentEpoch)
    {
        input.rows = currentEpoch->Input().rows;
        input.rowData = currentEpoch->Input().rowData;
        input.hasCacheRowDelta = true;
        input.deltaBaseGeneration = generation;
        input.changedCacheRows = mutation.changedCacheRows;
    }

    std::size_t cacheRowCount = 0;

    // Width includes inactive gaps; logical row order must not depend on compacting them.
    for (const auto &row : next)
        cacheRowCount = (std::max)(cacheRowCount, row->cacheRow + 1);
    if (input.hasCacheRowDelta && cacheRowCount < input.rows.size())
    {
        // The highest cache row was removed: fall back to a full build (no out-of-range delta).
        input.hasCacheRowDelta = false;
        input.deltaBaseGeneration = 0;
        input.changedCacheRows.clear();
    }

    input.rows.resize(cacheRowCount);
    input.rowData.resize(cacheRowCount);

    // Host cells mirror physical cache rows, null for inactive gaps.
    recencyView->rows.resize(cacheRowCount);
    for (const auto &row : next)
        recencyView->rows[row->cacheRow] = row->recency;

    for (const auto cacheRow : mutation.changedCacheRows)
    {
        if (cacheRow < cacheRowCount)
        {
            input.rows[cacheRow] = {};
            input.rowData[cacheRow].reset();
        }
    }

    // Fill active cache row descriptors; unoccupied rows stay inactive.
    for (const auto &row : next)
    {
        if (input.hasCacheRowDelta &&
            !std::binary_search(mutation.changedCacheRows.begin(), mutation.changedCacheRows.end(),
                                row->cacheRow))
            continue;

        // Row metadata is built once and shared by all later epochs.
        if (!row->metadata)
        {
            auto data = std::make_shared<GpuCacheRowData>();
            data->representative = row->representative;
            data->seeds = row->seeds;

            // Candidate edges index row-local segments.
            for (const auto &posting : row->postings)
            {
                GpuResidentCandidate candidate;
                candidate.postingID = posting->postingID;
                candidate.effectiveRows = posting->effectiveRows;
                candidate.firstSegment = NarrowIndex(data->segments.size());
                candidate.segmentCount = NarrowIndex(posting->segments.size());
                data->candidates.push_back(candidate);
                for (const auto &segment : posting->segments)
                    data->segments.push_back(segment.descriptor);
            }

            row->metadata = std::move(data);
        }

        // firstCandidate/firstSeed stay 0: candidates and seeds live in row->metadata.
        auto &descriptor = input.rows[row->cacheRow];
        descriptor.generation = row->generation;
        descriptor.coverageRevision = row->coverageRevision;
        descriptor.order = row->generation; // Insertion-based GPU tie order.
        descriptor.active = true;
        descriptor.radiusSquared = row->radiusSquared;
        descriptor.candidateCount = NarrowIndex(row->postings.size());
        descriptor.baseCandidateCount = NarrowIndex(row->basePostingCount);
        descriptor.seedCount = NarrowIndex(row->seeds->seedIDs.size());

        input.rowData[row->cacheRow] = row->metadata;
    }

    return input;
}

} // namespace RVECTOR
} // namespace SPTAG
