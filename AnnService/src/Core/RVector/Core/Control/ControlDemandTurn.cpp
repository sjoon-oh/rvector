// Control Demand Push: preparation jobs, plan check, pressure relief, AdvanceDemandRecords().
#include "src/Core/RVector/Core/Control/ControlImpl.h"

namespace SPTAG
{
namespace RVECTOR
{

// Detaches one binding from its shared preparation job (one follower fewer).
void Control::Impl::DetachDemandBinding(DemandPreparationBinding &binding)
{
    if (binding.job && binding.job->followers)
        --binding.job->followers;
    binding.neededPostings.clear();
    binding.job.reset();
}

// Detaches all bindings of a record; keepPlan allocates a fresh working-owner bundle.
void Control::Impl::ClearDemandPreparation(DemandRecord &record, bool keepPlan)
{
    for (auto &binding : record.preparations)
        DetachDemandBinding(binding);
    record.preparations.clear();
    record.postings.clear();

    // A pending transaction may hold the old bundle for DMA: replace it, never clear it.
    if (keepPlan)
        record.workingOwners = std::make_shared<std::vector<std::shared_ptr<const void>>>();
    else
        record.workingOwners.reset();
    record.readyToPublish = false;
}

// Finishes a record and counts a failed preparation. Idempotent; used by noexcept drain paths.
void Control::Impl::SettleDemand(const std::shared_ptr<DemandRecord> &record, bool failedPreparation)
{
    if (record->stage == DemandStage::Settled)
        return;

    // Final settlement: no replacement owner bundle.
    ClearDemandPreparation(*record, false);
    if (failedPreparation)
        ++demandPushFailed;

    // A candidate record returns its capacity unit once (Settled check above).
    if (record->fromCandidate)
    {
        candidateOutstanding.fetch_sub(1, std::memory_order_acq_rel);
        demandPushCandidateSettled.fetch_add(1, std::memory_order_relaxed);
        if (failedPreparation)
            demandPushCandidateFailed.fetch_add(1, std::memory_order_relaxed);
        demandPushCandidatePending.store(candidateOutstanding.load(std::memory_order_relaxed),
                                         std::memory_order_relaxed);
    }

    record->workingOwners.reset();
    record->stage = DemandStage::Settled;
}

// Takes a READY result and accounts its bytes/postings once per job (job.accounted).
std::shared_ptr<const PostingPreparationResult> Control::Impl::AccountReadyDemandPreparation(
    DemandPreparationJob &job)
{
    const std::shared_ptr<const PostingPreparationResult> prepared =
        job.ticket->SharePreparedResult();

    // The I/O happened even if the last follower was canceled; count it once per job,
    // across harvest and orphan retirement.
    if (!job.accounted)
    {
        job.accounted = true;
        demandPushSegmentBytes.fetch_add(prepared->segmentBytes, std::memory_order_relaxed);
        demandPushReadBytes.fetch_add(prepared->logicalReadBytes, std::memory_order_relaxed);
        demandPushPreparedPostings.fetch_add(prepared->postings.size(), std::memory_order_relaxed);
    }

    return prepared;
}

// Retires unfollowed jobs: stops queued ones, accounts READY ones, drops keys, completes lease.
void Control::Impl::RetireDemandPreparations()
{
    for (auto iterator = demandJobs.begin(); iterator != demandJobs.end();)
    {
        const std::shared_ptr<DemandPreparationJob> &job = *iterator;
        const std::shared_ptr<DemandPreparationTicket> &ticket = job->ticket;
        if (job->followers != 0)
        {
            ++iterator;
            continue;
        }

        DemandPreparationState state = ticket->preparationState.load(std::memory_order_acquire);

        // A running job cannot be stopped; retire it on a later pass.
        if (state == DemandPreparationState::Running)
        {
            ++iterator;
            continue;
        }

        if (state == DemandPreparationState::Queued &&
            !ticket->preparationState.compare_exchange_strong(
                state, DemandPreparationState::Stopped, std::memory_order_acq_rel))
        {
            ++iterator;
            continue;
        }

        if (state == DemandPreparationState::Ready)
            AccountReadyDemandPreparation(*job);

        // Erase only this job's keys that still point to it; a newer job may own the same CID.
        for (const PreparationKey &key : job->keys)
        {
            const auto found = demandPreparing.find(key);
            if (found != demandPreparing.end() && found->second.lock() == job)
                demandPreparing.erase(found);
        }

        // Shared idempotent lease; only final retirement marks the ticket consumed.
        ticket->lease.Complete();
        if (ticket->preparationState.load(std::memory_order_acquire) !=
            DemandPreparationState::Stopped)
            ticket->preparationState.store(DemandPreparationState::Consumed,
                                           std::memory_order_release);

        iterator = demandJobs.erase(iterator);
    }

    demandPushPreparedJobs.store(demandJobs.size(), std::memory_order_relaxed);
}

// Posting ranges to prepare: the row part of the route (nearest heads if rowCut, else all).
std::vector<PostingRowRange> Control::Impl::DemandWanted(const DemandRecord &record) const
{
    return record.searchData->RowCoverage().ranges;
}

// Checks the route's row part is a valid coverage within maxRouteRanges (false: settle as
// failed). The route is immutable, so only the first call starts plan revision 1.
bool Control::Impl::PlanDemand(DemandRecord &record)
{
    PostingRowRangeList normalized;
    if (NormalizePostingCoverage(record.searchData->RowCoverage(), config.maxRouteRanges,
                                 normalized) != TransitionContractError::Success)
        return false;

    record.planDirty = false;

    // First plan: nothing is prepared yet, so there is nothing to trim.
    if (record.planRevision == 0)
    {
        ++record.planRevision;
        record.readyToPublish = false;
    }

    return true;
}

// Attaches a record to a shared job for posting `cid`; followers rise on the first join.
void Control::Impl::FollowDemandPreparation(DemandRecord &record,
                                            const std::shared_ptr<DemandPreparationJob> &job,
                                            SizeType cid)
{
    auto found = std::find_if(record.preparations.begin(), record.preparations.end(),
                              [&](const auto &binding) { return binding.job == job; });
    if (found == record.preparations.end())
    {
        ++job->followers;
        record.preparations.push_back({job, {cid}, false});
    }
    else if (std::find(found->neededPostings.begin(), found->neededPostings.end(), cid) ==
             found->neededPostings.end())
    {
        found->neededPostings.push_back(cid);
        found->harvested = false;
    }
}

// Breaks hold-and-wait: if the registry is full or a job is byte-blocked, withdraws one
// incomplete plan's preparation (scans <= 16 records, once per 5 ms); keeps READY plans.
void Control::Impl::RelieveDemandPreparationPressure()
{
    const std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now();
    if (now < nextDemandPressureCleanup)
        return;

    // Pressure signals: no free job slot, or a job waiting for byte budget.
    const bool registryFull = demandJobs.size() >= demandJobLimit;
    const bool byteBlocked = std::any_of(demandJobs.begin(), demandJobs.end(), [](const auto &job) {
        return job->ticket->byteBudgetBlocked.load(std::memory_order_acquire);
    });

    if (!registryFull && !byteBlocked)
        return;

    // The withdrawn record keeps its observation and nonce.
    const std::size_t count = demandRecords.size();
    for (std::size_t offset = 0; offset < (std::min)(count, std::size_t(16)); ++offset)
    {
        const auto &record = demandRecords[(demandPressureCursor + offset) % count];
        if (record->stage != DemandStage::Queued || record->readyToPublish ||
            record->preparations.empty())
            continue;

        const bool hasPrepared = std::any_of(
            record->preparations.begin(), record->preparations.end(), [](const auto &binding) {
                return binding.job->ticket->preparationState.load(std::memory_order_acquire) ==
                       DemandPreparationState::Ready;
            });

        if (!hasPrepared)
            continue;

        const std::vector<PostingRowRange> wanted = DemandWanted(*record);
        const bool complete = !wanted.empty() && std::all_of(wanted.begin(), wanted.end(), [&](const auto &range) {
            return std::any_of(record->postings.begin(), record->postings.end(), [&](const auto &posting) {
                return posting.postingID == range.postingID && posting.effectiveRows == range.effectiveRows;
            });
        });

        if (complete)
            continue;

        // Never reuse these jobs (not even for this record), or alternating withdrawals
        // could keep them alive forever.
        for (const auto &binding : record->preparations)
            binding.job->reusable = false;
        record->forceFreshPreparation = true;

        ClearDemandPreparation(*record);
        ++record->planRevision;
        ++demandPushPressureCleanups;

        record->planDirty = true;
        record->retryAfter = now + std::chrono::milliseconds(5);
        nextDemandPressureCleanup = record->retryAfter;
        break;
    }

    demandPressureCursor = count ? (demandPressureCursor + 16) % count : 0;
    RetireDemandPreparations();
}

// Harvest step: Queued/Running sets `preparing`, a non-Ready state sets `failed` and stops,
// and a READY job adds its postings once per binding (`harvested`).
Control::Impl::DemandHarvest Control::Impl::HarvestDemandPreparations(
    const std::shared_ptr<DemandRecord> &record)
{
    DemandHarvest harvest;
    for (auto &binding : record->preparations)
    {
        const std::shared_ptr<DemandPreparationTicket> &ticket = binding.job->ticket;
        const DemandPreparationState state =
            ticket->preparationState.load(std::memory_order_acquire);
        if (state == DemandPreparationState::Running ||
            state == DemandPreparationState::Queued)
        {
            harvest.preparing = true;
            continue;
        }

        if (state != DemandPreparationState::Ready)
        {
            harvest.failed = true;
            break;
        }

        if (binding.harvested)
            continue;

        binding.harvested = true;
        harvest.harvested = true;
        const std::shared_ptr<const PostingPreparationResult> prepared =
            AccountReadyDemandPreparation(*binding.job);
        if (prepared->workingOwner)
            record->workingOwners->push_back(prepared->workingOwner);

        for (const auto &posting : prepared->postings)
        {
            if (std::find(binding.neededPostings.begin(), binding.neededPostings.end(), posting.postingID) ==
                binding.neededPostings.end())
                continue;

            const bool exists =
                std::any_of(record->postings.begin(), record->postings.end(),
                            [&](const auto &value) { return value.postingID == posting.postingID; });
            if (!exists)
                record->postings.push_back(posting);
        }
    }

    return harvest;
}

// Resolve step: attaches READY resident postings and joins or starts preparation jobs for
// novel ones. Returns true when every wanted posting is available.
bool Control::Impl::ResolveWantedPostings(const std::shared_ptr<DemandRecord> &record,
                                                   bool &preparationSpaceChecked)
{
    // Each wanted posting is attached, resident READY (token), or novel.
    const std::vector<PostingRowRange> wanted = DemandWanted(*record);
    if (wanted.empty())
    {
        SettleDemand(record);
        return false;
    }

    std::vector<SizeType> novel;
    for (const auto &range : wanted)
    {
        const auto existing =
            std::find_if(record->postings.begin(), record->postings.end(),
                         [&](const auto &posting) { return posting.postingID == range.postingID; });
        if (existing != record->postings.end())
            continue;

        if (auto ready = manager->AcquireReadyPosting(range.postingID, range.effectiveRows))
        {
            HostPosting posting;
            posting.postingID = range.postingID;
            posting.effectiveRows = range.effectiveRows;
            posting.readyToken = std::move(ready);
            record->postings.push_back(std::move(posting));
            ++demandPushReusePostings;
        }
        else
            novel.push_back(range.postingID);
    }

    // Novel postings: join a shared job of the same key or start a new one.
    if (!novel.empty())
    {
        // Arena space preflight, once per turn, before optional SSD preparation.
        if (!pendingTransaction && !preparationSpaceChecked)
        {
            preparationSpaceChecked = true;
            if (!DemandHasSpace(record, wanted, nullptr, false))
                return false;
        }

        std::vector<SizeType> uncovered;
        bool merged = false;
        for (const auto cid : novel)
        {
            const auto range = std::find_if(wanted.begin(), wanted.end(),
                                            [&](const auto &value) { return value.postingID == cid; });
            const PreparationKey key = KeyFor(*record, *range);
            const auto found = demandPreparing.find(key);
            auto shared = record->forceFreshPreparation || found == demandPreparing.end()
                              ? nullptr
                              : found->second.lock();
            if (shared && !shared->reusable)
                shared.reset();

            const DemandPreparationState sharedState =
                shared ? shared->ticket->preparationState.load(std::memory_order_acquire)
                       : DemandPreparationState::Stopped;
            if (shared && (sharedState == DemandPreparationState::Queued ||
                           sharedState == DemandPreparationState::Running ||
                           sharedState == DemandPreparationState::Ready))
            {
                FollowDemandPreparation(*record, shared, cid);
                ++demandPushPreparedSharedPostings;
                merged = true;
            }
            else
                uncovered.push_back(cid);
        }

        if (merged)
            ++demandPushMergedObservations;

        // Uncovered postings start a new job (retry in 5 ms if the registry is full).
        if (!uncovered.empty())
        {
            PublishDemandPreparation(record, std::move(uncovered), record->searchData, wanted);
        }

        return false;
    }

    return true;
}

bool Control::Impl::PublishDemandPreparation(const std::shared_ptr<DemandRecord> &record,
                                             std::vector<SizeType> postings,
                                             std::shared_ptr<const PostingSearchData> searchData,
                                             const std::vector<PostingRowRange> &wanted)
{
    // A full job registry delays the record by 5 ms (settled jobs are retired first).
    RetireDemandPreparations();
    if (demandJobs.size() >= demandJobLimit)
    {
        record->retryAfter = std::chrono::steady_clock::now() + std::chrono::milliseconds(5);
        return false;
    }

    auto ticket = std::make_shared<DemandPreparationTicket>();
    ticket->nonce = record->nonce;
    ticket->rowQuery = record->rowQuery;
    ticket->searchData = std::move(searchData);
    ticket->wantedPostings = std::move(postings);
    if (!config.demandChannel->TryPublish(ticket))
        return false;

    // The job owns the ticket; each wanted key now points to it (newest job wins).
    const auto job = std::make_shared<DemandPreparationJob>();
    job->ticket = ticket;
    for (const auto cid : ticket->wantedPostings)
    {
        const auto range = std::find_if(wanted.begin(), wanted.end(),
                                        [&](const auto &value) { return value.postingID == cid; });
        const PreparationKey key = KeyFor(*record, *range);
        job->keys.push_back(key);
        demandPreparing[key] = job;
    }

    demandJobs.push_back(job);
    demandPushPreparedJobs.store(demandJobs.size(), std::memory_order_relaxed);
    MaxAtomic(demandPushPreparedJobsPeak, demandJobs.size());

    for (const auto cid : ticket->wantedPostings)
        FollowDemandPreparation(*record, job, cid);

    if (pendingTransaction)
        ++demandPushPreparationsWhilePending;
    return true;
}

// One record's visit: settle if stopping, replan if dirty, harvest, skip an unchanged READY
// record, else spend one quantum unit to replan and resolve; marks readyToPublish if complete.
void Control::Impl::VisitDemandRecord(const std::shared_ptr<DemandRecord> &record, DemandTurn &turn)
{
    if (record->stage != DemandStage::Queued)
        return;

    const bool dirtyAtVisitStart = record->planDirty;

    // Records do not expire: they end by commit, failed plan/preparation, or shutdown.
    if (turn.stopping)
    {
        SettleDemand(record);
        return;
    }

    // Replan a dirty record before inspecting its preparations.
    if (record->planDirty && !PlanDemand(*record))
    {
        SettleDemand(record, true);
        return;
    }

    // Harvest phase.
    const DemandHarvest harvest = HarvestDemandPreparations(record);

    // A failed preparation settles the record; a running one makes it wait.
    if (harvest.failed)
    {
        SettleDemand(record, true);
        return;
    }

    if (harvest.preparing)
        return;

    // Skip a READY record with no commit and no new harvest since: its result cannot change.
    // ValidateDemandTransaction still checks the record before commit.
    if (record->readyToPublish && !dirtyAtVisitStart && !harvest.harvested &&
        record->readyEpochGeneration == turn.committedEpochGeneration)
        return;

    // Throttle: at most `quantum` records per turn; honour the retry backoff.
    if (!turn.quantum)
        return;
    if (std::chrono::steady_clock::now() < record->retryAfter)
        return;

    --turn.quantum;
    record->readyToPublish = false;

    // Planning reads only the committed directory, so a pending transaction does not block it.
    if (!PlanDemand(*record))
    {
        SettleDemand(record, true);
        return;
    }

    if (!ResolveWantedPostings(record, turn.preparationSpaceChecked))
        return;

    record->readyToPublish = true;
    record->readyEpochGeneration = turn.committedEpochGeneration;
}

// One demand-push turn: visits every queued record once (VisitDemandRecord()).
// Complete records become readyToPublish; the transaction is started elsewhere.
void Control::Impl::AdvanceDemandRecords()
{
    // New promotion candidates become records first, so this turn visits them.
    DrainCandidateIntake();

    // `quantum` bounds the records that start new planning/preparation work this turn.
    DemandTurn turn;
    turn.stopping = (gate.load(std::memory_order_acquire) & closedBit) != 0 || failed.load();
    turn.quantum = 16;
    const std::size_t recordCount = demandRecords.size();
    
    // Committed epoch generation (0 without an epoch); unchanged means no commit since.
    const std::shared_ptr<const GpuEpoch> committedEpoch = manager->CurrentEpoch();
    turn.committedEpochGeneration = committedEpoch ? committedEpoch->Input().epochGeneration : 0;
    
    // Rotate preparation visits so the same READY prefix cannot consume every turn.
    const std::size_t firstRecord = recordCount ? demandTurnCursor % recordCount : 0;
    demandTurnCursor = recordCount ? (firstRecord + 16) % recordCount : 0;

    for (std::size_t offset = 0; offset < recordCount; ++offset)
        VisitDemandRecord(demandRecords[(firstRecord + offset) % recordCount], turn);

    // The central arbiter starts transactions. Drop settled records, retire unfollowed jobs.
    demandRecords.erase(
        std::remove_if(demandRecords.begin(), demandRecords.end(),
                       [](const auto &record) { return record->stage == DemandStage::Settled; }),
        demandRecords.end());
    
    RetireDemandPreparations();
    RelieveDemandPreparationPressure();

    demandPushPending.store(demandRecords.size(), std::memory_order_relaxed);
}

} // namespace RVECTOR
} // namespace SPTAG
