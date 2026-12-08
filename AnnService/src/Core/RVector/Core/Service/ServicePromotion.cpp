// Service promotion candidate queue: completed DemandMisses handed to Control for Demand Push.
#include "src/Core/RVector/Core/Service/ServiceImpl.h"

namespace SPTAG
{
namespace RVECTOR
{

namespace
{
// Salt of the candidate admission draw (the only draw of a row).
constexpr std::uint64_t kCandidateAdmissionSalt = 0xc7;
} // namespace

// Offers a completed DemandMiss as a delayed candidate. Skips failed rows, lost admission draws
// and duplicates; drops on a full queue or batch quota. Optional learning never fails serving.
void Service::Impl::OfferCandidate(ServiceBatch &batch, int rowIndex)
{
    auto &row = batch.rows[rowIndex];

    // At most once, after a successful CPU path, while the queue is on and not stopping.
    if (row.candidateOffered || row.cpuStatus != ErrorCode::Success ||
        row.mode != QueryRequestMode::DemandMiss || config.promotionQueueCapacity == 0 ||
        stopRequested.load())
        return;
    row.candidateOffered = true;

    // Admission draw with probability p: a query missing n times tries with 1 - (1 - p)^n, so
    // frequent misses win slots without a frequency table. Deterministic per nonce, row and seed.
    if (!Sample(batch.nonce, rowIndex, config.samplingSeed, kCandidateAdmissionSalt,
                config.candidateAdmitProbability))
    {
        ++candidateSampledOut;
        return;
    }

    // A full queue drops the offer before the duplicate lookup (counted as dropped).
    if (candidates.size() >= config.promotionQueueCapacity)
    {
        ++candidateDropped;
        return;
    }

    // An exact duplicate (bytes and search shape) of a waiting candidate is not queued.
    std::shared_ptr<const ServiceRowQuery> rowQuery = RowQuery(batch, rowIndex);
    if (candidateKeys.count(rowQuery) != 0)
    {
        ++candidateDeduplicated;
        return;
    }

    // Per-batch quota: at most a quarter of the queue (minimum one) per source batch.
    const std::size_t batchQuota = (std::max)(std::size_t(1), config.promotionQueueCapacity / 4);
    const auto counted = candidatesPerBatch.find(batch.nonce);
    const std::size_t sameBatch = counted == candidatesPerBatch.end() ? 0 : counted->second;
    if (sameBatch >= batchQuota)
    {
        ++candidateDropped;
        return;
    }

    // The only insertion; it stamps the current time, keeping arrival order for expiry. Queue
    // and both indexes change all or nothing (an allocation failure is caught by PromoteRow).
    const auto key = candidateKeys.insert(rowQuery).first;
    try
    {
        auto &batchCount = candidatesPerBatch[batch.nonce];
        try
        {
            candidates.push_back({std::move(rowQuery), row.searchData, batch.nonce + rowIndex,
                                  std::chrono::steady_clock::now(), batch.nonce});
        }
        catch (...)
        {
            // Remove a count entry created just now.
            if (batchCount == 0)
                candidatesPerBatch.erase(batch.nonce);
            throw;
        }

        ++batchCount;
    }
    catch (...)
    {
        candidateKeys.erase(key);
        throw;
    }

    ++candidateAccepted;
    candidatePending.store(candidates.size());
}

// Removes one candidate from both indexes just before it leaves the queue (keys are unique).
void Service::Impl::UnindexCandidate(const ServiceCandidate &candidate) noexcept
{
    candidateKeys.erase(candidate.rowQuery);
    const auto counted = candidatesPerBatch.find(candidate.sourceBatch);
    if (counted != candidatesPerBatch.end() && --counted->second == 0)
        candidatesPerBatch.erase(counted);
}

// Per-row step after CPU completion: offers the miss once (CpuDone + candidateOffered).
void Service::Impl::PromoteRow(ServiceBatch &batch, int rowIndex)
{
    if (!batch.rows[rowIndex].CpuDone())
        return;
    try
    {
        OfferCandidate(batch, rowIndex);
    }
    catch (...)
    {
        // An allocation failure drops the offer like a full queue.
        ++candidateDropped;
    }
}

// Dispatcher: expires old candidates, then hands the oldest to Control. Busy ends the turn and
// keeps the candidate; a refusal drops it.
void Service::Impl::PumpCandidates()
{
    const std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now();

    // Expire after promotionTTLMS (arrival order: stop at the first young one); stop cancels all.
    while (!candidates.empty() &&
           (stopRequested.load() ||
            std::chrono::duration_cast<std::chrono::milliseconds>(now - candidates.front().offered)
                    .count() >= config.promotionTTLMS))
    {
        // Removal point 1 (expiry or stop): unindex, then leave the queue.
        UnindexCandidate(candidates.front());
        candidates.pop_front();

        if (stopRequested.load())
        {
            ++promotionShutdownDropped;
            ++candidateCanceled;
        }
        else
            ++candidateExpired;
    }

    candidatePending.store(candidates.size());
    if (candidates.empty())
        return;

    // Hand over the oldest candidates in FIFO order.
    constexpr std::size_t kCandidateHandoffsPerTurn = 64;
    std::size_t handed = 0;
    for (auto it = candidates.begin(); it != candidates.end() && handed < kCandidateHandoffsPerTurn;)
    {
        // On Accepted Control holds its own references, so the queue entry can go.
        ControlCandidateAdmission admission = ControlCandidateAdmission::Invalid;
        try
        {
            admission =
                links.control->OfferPromotionCandidate(it->rowQuery, it->searchData, it->nonce);
        }
        catch (...)
        {
            // Never fails serving; the candidate is dropped below.
            admission = ControlCandidateAdmission::Invalid;
        }

        if (admission == ControlCandidateAdmission::Busy)
        {
            // Control is full: keep this and every later candidate.
            ++candidateHandoffBusy;
            break;
        }

        if (admission == ControlCandidateAdmission::Accepted)
        {
            ++candidateDequeued;
            ++handed;
        }
        else
        {
            ++candidateHandoffFailed;
            ++candidateDropped;
        }

        // Removal point 2 (handoff, any outcome): unindex, then leave the queue.
        UnindexCandidate(*it);
        it = candidates.erase(it);
    }

    candidatePending.store(candidates.size());
}

} // namespace RVECTOR
} // namespace SPTAG
