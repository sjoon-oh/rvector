// Residency: READY tokens, the public API (rows, pending publication, queries, statistics,
// eviction, reset), Impl construction and canonical-VID/certificate bookkeeping.
// Immutable epochs separate row eviction from last-reader segment reclamation.

#include "src/Core/RVector/Core/Residency/ResidencyImpl.h"

namespace SPTAG
{
namespace RVECTOR
{

ReadyPostingToken::ReadyPostingToken(std::shared_ptr<const State> state) : state_(std::move(state))
{
}

Residency::Impl::Impl(ResidencyConfig options)
    : config(std::move(options)),

      // The recency clock runs up to its default limit (uint64 maximum).
      recencyClock(std::make_shared<RecencyClock>())
{
    // Value type and dimension must pass the GPU numeric contract.
    if (config.device < 0 ||
        !MakeGpuNumericContract(config.valueType, config.dimension).supported ||
        config.maxRows == 0 || config.maxCandidatesPerRow == 0 || config.maxSeedsPerRow == 0 ||
        config.maxCanonicalVectors == 0 || config.maxLiveEpochs == 0 ||
        config.maxEpochSegments == 0 || config.maxEpochSeeds == 0 ||
        config.maxEpochCandidates == 0 || config.postingArenaLeaseCapacity == 0 ||
        config.postingArenaLeaseCapacity > QueryCacheMaxPostingArenaLeases ||
        config.cacheBytes == 0 || config.maxSegmentBytes == 0 ||
        config.retiredBytes > config.cacheBytes ||

        // Both asynchronous hooks are required (no synchronous fallback).
        !config.beginOwnedUpload || !config.beginEpochFactory)
    {
        throw std::invalid_argument("Invalid certified resident cache configuration");
    }

    // Required: counters and timers are updated without a null check.
    if (!config.observation)
        throw std::invalid_argument("QueryCache residency: observation collector required");

    // Bound the worst-case host owner-list arithmetic (no admission budget).
    std::uint64_t hostListBound = 0;
    if (!CheckedPostingMultiply((std::min)(config.maxEpochCandidates, config.maxEpochSegments),
                                sizeof(std::shared_ptr<OwnedPosting>), hostListBound) ||
        !CheckedPostingMultiply(hostListBound, config.maxLiveEpochs, hostListBound))
        throw std::invalid_argument("Resident host owner-list bound overflow");

    for (std::size_t cacheRow = 0; cacheRow < config.maxRows; ++cacheRow)
        freeCacheRows.insert(cacheRow);

    SPTAGLIB_LOG(Helper::LogLevel::LL_Info,
                 "QueryCache residency ready: rows=%zu dimension=%d cacheBytes=%llu "
                 "segmentBytes=%llu retiredBytes=%llu eviction_policy=lru\n",
                 config.maxRows, config.dimension,
                 static_cast<unsigned long long>(config.cacheBytes),
                 static_cast<unsigned long long>(config.maxSegmentBytes),
                 static_cast<unsigned long long>(config.retiredBytes));
}

// Counts and logs a rejected update; the result carries the current epoch generation.
ResidencyResult Residency::Impl::Failure(ResidencyStatus status,
                                                             const std::string &reason)
{
    if (status == ResidencyStatus::BudgetDenied)
        Observe(config.observation, &ObservationCollector::residencyBudgetDenied);
    else if (status == ResidencyStatus::InvalidInput)
        Observe(config.observation, &ObservationCollector::residencyInvalidInput);
    else if (status == ResidencyStatus::BackendFailure)
        Observe(config.observation, &ObservationCollector::residencyBackendFailed);

    SPTAGLIB_LOG(status == ResidencyStatus::BackendFailure ? Helper::LogLevel::LL_Error
                                                                     : Helper::LogLevel::LL_Debug,
                 "QueryCache residency update rejected: status=%d epoch=%llu reason=%s\n", static_cast<int>(status),
                 static_cast<unsigned long long>(generation), reason.c_str());
    return {status, 0, generation, reason};
}

std::vector<std::shared_ptr<EpochLifetime>> Residency::Impl::LiveEpochs() const
{
    std::vector<std::shared_ptr<EpochLifetime>> live;

    // Weak tracking does not keep retired epochs alive; only current/reader owners do.
    for (const auto &weak : epochs)
    {
        if (std::shared_ptr<residency_detail::EpochLifetime> epoch = weak.lock())
        {
            live.push_back(std::move(epoch));
        }
    }

    return live;
}

// Certifies `vectorID` against `coordinates` into `lease`. Throws on a coordinate conflict or
// when the bounded table is full of live VIDs.
void Residency::Impl::CertifyVector(CanonicalVidLease &lease, SizeType vectorID,
                                              const unsigned char *coordinates)
{
    if (vectorID < 0 || vectorID == MaxSize || coordinates == nullptr)
    {
        throw std::invalid_argument("Invalid canonical resident VID/vector");
    }

    // One VID must mean the same coordinates everywhere, so device unique-K dedup cannot hide
    // conflicting scores. The table keeps a 64-bit hash of the vector bytes.
    const std::uint64_t hash =
        HashCanonicalCoordinates(coordinates, GpuVectorBytes(config.valueType, config.dimension));

    // The lease records the VID only on success, so unwinding releases exactly what was acquired.
    switch (lease.Acquire(vectorID, hash))
    {
    case CanonicalVidTable::Result::Ok:
        return;
    case CanonicalVidTable::Result::Conflict:
        throw std::invalid_argument("Same VID has different canonical typed coordinates");
    case CanonicalVidTable::Result::Full:
        // Entries leave with their last owner, so a full table holds only live owners.
        throw std::length_error("Canonical VID mirror capacity is occupied");
    }

    throw std::logic_error("Unknown canonical VID table result");
}

// Returns the posting's certificate, created on first use; every segment must be READY and the
// contiguous source rows must cover effectiveRows.
std::shared_ptr<ResidentPostingCertificate> Residency::Impl::CertificateFor(
    const std::shared_ptr<OwnedPosting> &posting, std::shared_ptr<const void> source)
{
    if (std::shared_ptr<residency_detail::ResidentPostingCertificate> existing = posting->certificate.lock())
        return existing;

    auto descriptor = std::make_shared<ResidentPostingDescriptor>();
    descriptor->valueType = config.valueType;
    descriptor->dimension = config.dimension;
    descriptor->device = config.device;
    descriptor->postingID = posting->postingID;
    descriptor->effectiveRows = posting->effectiveRows;

    std::uint64_t covered = 0;
    for (const auto &segment : posting->segments)
    {
        // A certificate may never expose an unfinished DMA or a fragmented prefix.
        if (segment.pendingUpload || !segment.allocation.owner || !segment.allocation.data ||
            segment.descriptor.data != segment.allocation.data ||
            segment.allocation.bytes != segment.descriptor.segmentBytes ||
            segment.descriptor.firstSourceRow != covered ||
            !CheckedPostingAdd(covered, segment.descriptor.validRows, covered))
            throw std::logic_error("Resident certificate requires a complete READY prefix");
    }

    if (covered != posting->effectiveRows)
        throw std::logic_error("Resident certificate prefix extent mismatch");

    auto certificate = std::make_shared<ResidentPostingCertificate>();
    certificate->posting = posting;
    certificate->descriptor = std::move(descriptor);
    certificate->source = std::move(source);
    certificate->authority = tokenAuthority;
    const auto committed = postingDirectory.find(posting->postingID);
    certificate->wasPublished = committed != postingDirectory.end() && committed->second == posting;

    certificates.push_back(certificate);
    posting->certificate = certificate;
    return certificate;
}

Residency::Residency(ResidencyConfig config)
    : m_impl(new Impl(std::move(config)))
{
}

Residency::~Residency() = default;

// Exports a row's host-side identity, radius and per-CID coverage (sorted by CID); no GPU pin.
bool Residency::GetRowInfo(std::uint64_t generation, RowInfo &info) const
{
    const Residency::Impl &state = *m_impl;
    const auto found = state.rowDirectory.find(generation);
    if (found == state.rowDirectory.end())
        return false;
    const residency_detail::OwnedRow &row = *found->second;

    RowInfo current;
    current.generation = row.generation;
    current.coverageRevision = row.coverageRevision;
    current.radiusSquared = row.radiusSquared;
    current.basePostingCount = row.basePostingCount;
    for (const auto &posting : row.postings)
        current.coverage.push_back(
            {posting->postingID, 0, posting->effectiveRows, posting->effectiveRows});

    // CID order, independent of the base/supplement order of the device arrays.
    std::sort(current.coverage.begin(), current.coverage.end(),
              [](const auto &left, const auto &right) { return left.postingID < right.postingID; });

    info = std::move(current);
    return true;
}

// Plans LRU victims (oldest first, ties by generation) until their marginal unique segment bytes
// cover requiredSegmentBytes and minVictims rows are chosen, or maxVictims is reached. A posting
// counts only when its last row reference goes and no READY token pins it.
std::vector<std::uint64_t> Residency::SelectSpaceVictims(
    std::uint64_t requiredSegmentBytes, const std::vector<std::uint64_t> &excludedGenerations,
    std::size_t maxVictims, std::uint64_t *predictedReclaimBytes, std::size_t minVictims) const
{
    const Residency::Impl &state = *m_impl;
    std::vector<std::uint64_t> result;
    if (predictedReclaimBytes)
        *predictedReclaimBytes = 0;

    // Nothing to plan without a byte deficit or a row-count request, or without any room.
    if ((!requiredSegmentBytes && !minVictims) || !maxVictims)
        return result;

    const std::set<std::uint64_t> excluded(excludedGenerations.begin(), excludedGenerations.end());

    struct Candidate
    {
        std::uint64_t use;
        const OwnedRow *row;
    };

    std::vector<Candidate> candidates;
    for (const auto &row : state.rows)
    {
        if (!excluded.count(row->generation))
            candidates.push_back({row->recency->lastUse.load(std::memory_order_relaxed), row.get()});
    }

    std::sort(candidates.begin(), candidates.end(), [](const auto &left, const auto &right) {
        return left.use < right.use || (left.use == right.use && left.row->generation < right.row->generation);
    });

    // No credit for postings pinned by a READY token: the requesting transaction may hold it, so
    // waiting would deadlock. Old-epoch GPU readers do finish, so their wait is real.
    std::unordered_set<const OwnedPosting *> tokenPinned;
    for (const auto &weak : state.readyTokens)
    {
        if (const std::shared_ptr<const ReadyPostingToken> token = weak.lock())
            tokenPinned.insert(token->state_->certificate->posting.get());
    }

    for (const auto &weak : state.certificates)
    {
        if (const std::shared_ptr<residency_detail::ResidentPostingCertificate> certificate = weak.lock())
            if (certificate->externalPins.load(std::memory_order_acquire) != 0)
                tokenPinned.insert(certificate->posting.get());
    }

    // Count marginal unique bytes: removing one of several references releases nothing.
    std::map<SizeType, std::size_t> remaining;
    std::uint64_t released = 0;
    for (const auto &candidate : candidates)
    {
        if (result.size() >= maxVictims)
            break;

        result.push_back(candidate.row->generation);
        for (const auto &posting : candidate.row->postings)
        {
            auto found = remaining.find(posting->postingID);
            if (found == remaining.end())
                found = remaining.emplace(posting->postingID, state.reverseRows.at(posting->postingID).size()).first;
            if (--found->second == 0 && !tokenPinned.count(posting.get()))
                Impl::ChangeTotal(released, posting->segmentBytes, true);
        }

        // Stop once both the byte deficit and the requested row count are covered.
        if (released >= requiredSegmentBytes && result.size() >= minVictims)
            break;
    }

    if (predictedReclaimBytes)
        *predictedReclaimBytes = released;

    // Zero credit still removes shared edges; only positive credit justifies a retirement wait.
    return result;
}

std::vector<std::uint64_t> Residency::PendingRowGenerations() const
{
    std::vector<std::uint64_t> result;
    if (!m_impl->pending)
        return result;

    result.reserve(m_impl->pending->next.size());
    for (const auto &row : m_impl->pending->next)
        result.push_back(row->generation);
    return result;
}

bool Residency::HasPending() const noexcept
{
    return static_cast<bool>(m_impl->pending);
}

PublicationPhase Residency::GetPendingPhase() const
{
    if (!m_impl->pending)
        throw std::logic_error("No resident publication is pending");
    return m_impl->pending->phase;
}

bool Residency::AdvancePending(std::size_t workQuantum, std::uint64_t submissionBytes)
{
    return m_impl->Advance(workQuantum, submissionBytes);
}

std::shared_ptr<const GpuEpoch> Residency::CandidateEpoch() const
{
    // Only a completed transaction's epoch; Control still decides whether to publish it.
    if (!m_impl->pending || m_impl->pending->phase != PublicationPhase::Ready)
        return {};
    return m_impl->pending->epoch;
}

const std::vector<ResidencyResult> &Residency::PendingResults() const
{
    if (!m_impl->pending)
        throw std::logic_error("No resident publication is pending");
    return m_impl->pending->results;
}

// Makes the READY transaction visible and returns its results with the committed epoch generation.
std::vector<ResidencyResult> Residency::CommitPending()
{
    Residency::Impl &state = *m_impl;
    if (!state.pending || state.pending->phase != PublicationPhase::Ready)
        throw std::logic_error("Only a READY resident publication may commit");

    // Allocates nothing: every resource was reserved before Control's final nonce validation.
    state.Commit();

    std::vector<ResidencyResult> results = std::move(state.pending->results);
    for (auto &result : results)
        if (result.status == ResidencyStatus::Published)
            result.epochGeneration = state.generation;

    state.RecordElapsed(&ObservationCollector::publicationNs, &ObservationCollector::publicationTimingCount,
                        state.pending->started);
    state.pending.reset();
    return results;
}

void Residency::AbortPending()
{
    Residency::Impl &state = *m_impl;
    if (!state.pending)
        return;

    // Backend owners retain or quarantine unfinished DMA; an abort never changes the resident
    // base, the row clock or the LRU directory.
    state.RecordElapsed(&ObservationCollector::publicationNs, &ObservationCollector::publicationTimingCount,
                        state.pending->started);
    state.pending.reset();
}

std::vector<HostPosting> Residency::ExportReadyPendingPostings()
{
    Residency::Impl &state = *m_impl;
    if (!state.pending || state.pending->phase != PublicationPhase::Ready)
    {
        throw std::logic_error("Posting export requires a READY resident proposal");
    }

    // Only a completed transaction certifies its segment owners (an upload alone does not).
    state.readyTokens.erase(std::remove_if(state.readyTokens.begin(), state.readyTokens.end(),
                                           [](const auto &weak) { return weak.expired(); }),
                            state.readyTokens.end());

    std::vector<HostPosting> postings;
    postings.reserve(state.pending->mutation.addedOwners.size());
    std::set<SizeType> seen;
    for (const auto &owner : state.pending->mutation.addedOwners)
    {
        if (!seen.insert(owner->postingID).second)
        {
            throw std::logic_error("Pending proposal has duplicate physical Posting owners");
        }

        for (const auto &segment : owner->segments)
        {
            if (segment.pendingUpload || !segment.allocation.owner || !segment.allocation.data ||
                segment.allocation.bytes != segment.descriptor.segmentBytes ||
                segment.descriptor.data != segment.allocation.data)
            {
                throw std::logic_error("Pending Posting lacks completed READY ownership");
            }
        }

        // Retain one posting and its source; no row, metadata or old epoch is pinned.
        HostPosting posting;
        posting.postingID = owner->postingID;
        posting.effectiveRows = owner->effectiveRows;
        posting.readyToken = Impl::TokenForCertificate(state.CertificateFor(owner, state.pending->lifetime->source));
        state.readyTokens.push_back(posting.readyToken);
        postings.push_back(std::move(posting));
    }

    return postings;
}

// READY token for a current posting with the same effective rows (null otherwise). It pins only
// that posting and its source and is tracked weakly.
std::shared_ptr<const ReadyPostingToken> Residency::AcquireReadyPosting(SizeType postingID,
                                                                                            std::uint64_t effectiveRows)
{
    Residency::Impl &state = *m_impl;
    const auto found = state.postingDirectory.find(postingID);
    if (found == state.postingDirectory.end() || found->second->effectiveRows != effectiveRows ||
        !state.currentLifetime)
        return {};

    auto token = Impl::TokenForCertificate(state.CertificateFor(found->second, state.currentLifetime->source));

    state.readyTokens.erase(std::remove_if(state.readyTokens.begin(), state.readyTokens.end(),
                                           [](const auto &weak) { return weak.expired(); }),
                            state.readyTokens.end());
    state.readyTokens.push_back(token);
    return token;
}

// Removes rows from the next logical directory; shared postings and old epochs may defer
// physical reclamation until their last reader completes.
ResidencyResult Residency::BeginEvictBatch(const std::vector<std::uint64_t> &generations)
{
    Residency::Impl &state = *m_impl;
    if (state.pending)
        throw std::logic_error("A resident publication is already pending");
    if (generations.empty() || !state.currentLifetime)
        return state.Failure(ResidencyStatus::InvalidInput, "Empty eviction batch");

    std::deque<std::shared_ptr<OwnedRow>> next = state.rows;
    const std::set<std::uint64_t> targets(generations.begin(), generations.end());
    if (targets.size() != generations.size())
        return state.Failure(ResidencyStatus::InvalidInput, "Duplicate eviction target");

    for (const auto generation : targets)
    {
        const auto target =
            std::find_if(next.begin(), next.end(), [&](const auto &row) { return row->generation == generation; });
        if (target == next.end())
            return state.Failure(ResidencyStatus::StaleRow, "Eviction row generation is no longer current");
        next.erase(target);
    }

    try
    {
        // One publication retires all victims; shared segments stay owned until surviving
        // references and old GPU readers release them.
        auto result = state.BeginPublish(std::move(next), state.currentLifetime->source, generations.front());
        if (state.pending)
        {
            state.pending->results = {result};
            state.pending->explicitEviction = true;
            state.pending->removedRows = targets.size();
        }

        return result;
    }
    catch (const std::exception &error)
    {
        AbortPending();
        return state.Failure(ResidencyStatus::BackendFailure, error.what());
    }
}

std::shared_ptr<const GpuEpoch> Residency::CurrentEpoch() const
{
    return m_impl->currentEpoch;
}

ResidencyStats Residency::Stats() const
{
    ResidencyStats result = m_impl->Measure();
    result.residentDirectoryHostBytes = m_impl->MeasureResidentHostBytes(&result.residentExternalPins);
    return result;
}

ResidencyStats Residency::Usage() const
{
    // Same accounting as Stats() without the host-byte scan and row totals.
    return m_impl->Measure();
}

bool Residency::HasPosting(SizeType postingID, std::uint64_t effectiveRows) const
{
    // Control-thread directory lookup; no walk over the cached rows.
    const auto found = m_impl->postingDirectory.find(postingID);
    return found != m_impl->postingDirectory.end() && found->second->effectiveRows == effectiveRows;
}

void Residency::Reset(bool shutdown)
{
    if (m_impl->pending)
        throw std::logic_error("Reset requires the pending publication to be settled");

    // Allocate the new free-row set first, so a failure leaves the manager untouched.
    std::set<std::size_t> freeCacheRows;
    for (std::size_t cacheRow = 0; cacheRow < m_impl->config.maxRows; ++cacheRow)
        freeCacheRows.insert(cacheRow);

    Observe(m_impl->config.observation,
            shutdown ? &ObservationCollector::shutdownRemovedRows : &ObservationCollector::resetRemovedRows,
            m_impl->rows.size());

    // Old GPU tickets keep pinning their epochs, sources and segments until completion.
    m_impl->rows.clear();

    // Owners pinned by old readers or tokens outlive the directory; clear their flag.
    for (const auto &entry : m_impl->postingDirectory)
        entry.second->inDirectory = false;

    m_impl->postingDirectory.clear();
    m_impl->reverseRows.clear();
    m_impl->rowDirectory.clear();
    m_impl->freeCacheRows.swap(freeCacheRows);
    m_impl->activeTotals = {};
    m_impl->activeSegmentBytes = 0;
    m_impl->currentEpoch.reset();
    m_impl->currentLifetime.reset();
}

} // namespace RVECTOR
} // namespace SPTAG
