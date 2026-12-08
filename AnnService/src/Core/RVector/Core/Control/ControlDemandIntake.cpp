// Control: Demand Push intake (request/route shape check, promotion candidate intake).
#include "src/Core/RVector/Core/Control/ControlImpl.h"

namespace SPTAG
{
namespace RVECTOR
{

// Section: demand push.
//
// Structural check of a request/route pair: value type, dimension, seed shape, source owner.
bool Control::Impl::DemandShapeValid(const ServiceRowQuery &rowQuery,
                                     const PostingSearchData &searchData) const noexcept
{
    // READY reuse skips the preparation preflight, so check the typed owner before admission.
    const VectorValueType type = config.residency.valueType;
    const int dimension = config.residency.dimension;
    const SearchSettings &settings = rowQuery.settings;
    const QueryBlock *query = rowQuery.query.get();

    return settings.sourceOwner && query && query->count == 1 && query->valueType == type &&
           query->dimension == dimension &&
           query->values.size() == std::uint64_t(dimension) * GetValueTypeSize(type) &&
           QueryCacheSeedOwnerValid(searchData.seeds, type, dimension) &&
           QueryCacheSeedCoordinatesValid(searchData.seeds, searchData.seedCoordinates.get(), type,
                                          dimension);
}

// Section: promotion candidate intake.
//
// Producer side (Service dispatcher, for a DemandMiss answered on the CPU): checks the shape,
// reserves one candidate unit and appends to the intake list. Never blocks on Control work.
ControlCandidateAdmission Control::Impl::QueueCandidate(
    std::shared_ptr<const ServiceRowQuery> rowQuery,
    std::shared_ptr<const PostingSearchData> searchData, std::uint64_t nonce)
{
    demandPushCandidateOffered.fetch_add(1, std::memory_order_relaxed);

    // A closed or failed Control accepts nothing new.
    if ((gate.load(std::memory_order_acquire) & closedBit) || failed.load(std::memory_order_acquire))
        return ControlCandidateAdmission::Stopped;

    // The request and route must match this cache's shape and carry a source owner.
    if (!rowQuery || !searchData || !DemandShapeValid(*rowQuery, *searchData))
    {
        demandPushCandidateInvalid.fetch_add(1, std::memory_order_relaxed);
        return ControlCandidateAdmission::Invalid;
    }

    // Reserve one unit first; the CAS loop keeps concurrent producers within the bound.
    std::uint64_t outstanding = candidateOutstanding.load(std::memory_order_relaxed);
    do
    {
        if (outstanding >= config.demandPushCandidateCapacity)
        {
            demandPushCandidateBusy.fetch_add(1, std::memory_order_relaxed);
            return ControlCandidateAdmission::Busy;
        }
    } while (!candidateOutstanding.compare_exchange_weak(outstanding, outstanding + 1, std::memory_order_acq_rel,
                                                         std::memory_order_relaxed));

    // On an allocation failure the caller still owns its candidate; only the unit is returned.
    try
    {
        std::lock_guard<std::mutex> lock(candidateIntakeMutex);
        candidateIntake.push_back(
            {std::move(rowQuery), std::move(searchData), nonce, QueryCacheSteadyNowNs()});
    }
    catch (...)
    {
        candidateOutstanding.fetch_sub(1, std::memory_order_acq_rel);
        demandPushCandidateBusy.fetch_add(1, std::memory_order_relaxed);
        return ControlCandidateAdmission::Busy;
    }

    demandPushCandidateAccepted.fetch_add(1, std::memory_order_relaxed);
    demandPushCandidatePending.store(candidateOutstanding.load(std::memory_order_relaxed), std::memory_order_relaxed);

    wake.notify_all();
    return ControlCandidateAdmission::Accepted;
}

// Control thread: moves the intake list out and creates one DemandRecord per candidate.
// While Control is closing, entries are dropped and their units returned.
void Control::Impl::DrainCandidateIntake()
{
    std::vector<CandidateIntake> intake;
    {
        std::lock_guard<std::mutex> lock(candidateIntakeMutex);
        intake.swap(candidateIntake);
    }

    if (intake.empty())
        return;

    const bool stopping = (gate.load(std::memory_order_acquire) & closedBit) != 0 || failed.load();

    for (auto &entry : intake)
    {
        // Dropping an entry (closing, or an allocation failure below) settles it.
        const auto drop = [this] {
            candidateOutstanding.fetch_sub(1, std::memory_order_acq_rel);
            demandPushCandidateSettled.fetch_add(1, std::memory_order_relaxed);
        };

        if (stopping)
        {
            drop();
            continue;
        }

        try
        {
            auto record = std::make_shared<DemandRecord>();
            record->id = ++nextDemandId;
            record->nonce = entry.nonce;
            record->rowQuery = std::move(entry.rowQuery);
            record->searchData = std::move(entry.searchData);
            record->fromCandidate = true;
            record->intakeSteadyNs = entry.intakeSteadyNs;

            demandRecords.push_back(std::move(record));
            demandPushCandidateRecords.fetch_add(1, std::memory_order_relaxed);
        }
        catch (...)
        {
            // The record never entered demandRecords, so SettleDemand will not see it.
            drop();
        }
    }

    demandPushPending.store(demandRecords.size(), std::memory_order_relaxed);
    demandPushCandidatePending.store(candidateOutstanding.load(std::memory_order_relaxed), std::memory_order_relaxed);
}

// Control thread, at commit: adds the intake -> commit latency of a published candidate.
void Control::Impl::RecordCandidateLatency(const DemandRecord &record) noexcept
{
    if (!record.fromCandidate || record.stage == DemandStage::Settled)
        return;

    // The published count is also the sample count of the latency sum.
    demandPushCandidatePublished.fetch_add(1, std::memory_order_relaxed);
    const std::uint64_t now = QueryCacheSteadyNowNs();
    const std::uint64_t latency = now > record.intakeSteadyNs ? now - record.intakeSteadyNs : 0;
    demandPushCandidateLatencySumNs.fetch_add(latency, std::memory_order_relaxed);
}

} // namespace RVECTOR
} // namespace SPTAG
