// Service: the dispatcher loop and batch retirement.
#include "src/Core/RVector/Core/Service/ServiceImpl.h"

namespace SPTAG
{
namespace RVECTOR
{

// Settles one batch: responses (then publication), then promotions, over its changed rows or every
// row on a full visit. Returns the rows visited; adds the two times when stage timing is on.
std::size_t Service::Impl::SettleBatch(const std::shared_ptr<ServiceBatch> &batch, bool fullVisit,
                                       std::uint64_t &responsesNs, std::uint64_t &promotionsNs)
{
    const bool timed = config.captureStageTiming;

    // On the first observed cancellation every row must forward it to its join.
    if (!batch->cancelSeen && batch->canceled->load(std::memory_order_acquire))
    {
        batch->cancelSeen = true;
        MarkBatchChanged(*batch);
    }

    // Marks are cleared before the visit, so a row that changes again is listed for the next pass.
    const bool full = fullVisit || batch->fullScan;
    visitRows.clear();
    if (!full)
        visitRows.swap(batch->changedRows);
    for (const int rowIndex : full ? batch->changedRows : visitRows)
        batch->rows[rowIndex].changeQueued = false;
    batch->changedRows.clear();
    batch->fullScan = false;

    if (!full && visitRows.empty())
        return 0;

    if (full)
        ++dispatchFullScans;
    else
        dispatchChangedRows.fetch_add(visitRows.size(), std::memory_order_relaxed);

    // Calls `step(rowIndex)` for every row, or for the visited rows only.
    const auto forRows = [&](bool everyRow, const auto &step) {
        if (everyRow)
        {
            for (int rowIndex = 0; rowIndex < static_cast<int>(batch->rows.size()); ++rowIndex)
                step(rowIndex);
        }
        else
        {
            for (const int rowIndex : visitRows)
                step(rowIndex);
        }
    };

    // 1. Responses and publication; a failure fails the batch's promise once.
    const std::uint64_t responsesStartNs = timed ? QueryCacheSteadyNowNs() : 0;
    try
    {
        forRows(full, [&](int rowIndex) { RespondRow(*batch, rowIndex); });
        PublishResponses(*batch);
    }
    catch (...)
    {
        CloseAdmission();
        if (!batch->publicDone)
        {
            batch->promise.set_exception(std::current_exception());
            NotifySettled(*batch);
            batch->publicDone = true;
            ++settled;
            ++failed;
        }
    }

    // 2. Promotions: misses whose CPU side finished offer a promotion candidate.
    const std::uint64_t promotionsStartNs = timed ? QueryCacheSteadyNowNs() : 0;
    forRows(full, [&](int rowIndex) { PromoteRow(*batch, rowIndex); });
    if (timed)
    {
        const std::uint64_t endNs = QueryCacheSteadyNowNs();
        responsesNs += promotionsStartNs - responsesStartNs;
        promotionsNs += endNs - promotionsStartNs;
    }

    // Anything settled here may change the retirement predicate.
    batch->retireCheck = true;
    return full ? batch->rows.size() : visitRows.size();
}

// Section: dispatcher loop and shutdown.

// Pass step 2: drains GPU notices, route packets and finals, then submits ready groups to free GPU
// slots. Any exception fails the GPU backend (FailGpu) instead of leaving the dispatcher.
void Service::Impl::PollAndSubmitGpu()
{
    try
    {
        // Only the drain is timed (PollGpu section).
        {
            DispatchScope scope(*this, ServiceDispatchSection::PollGpu);
            PollGpu();
        }

        SubmitGpuBatchGroups();
    }
    catch (const std::exception &error)
    {
        FailGpu(error.what());
    }
    catch (...)
    {
        FailGpu("unknown GPU dispatch exception");
    }
}

// Pass step 3: settles every active batch and, with stage timing, adds the summed times and
// visited rows. Returns whether this pass is a full sweep.
bool Service::Impl::SettleActiveBatches(bool timed)
{
    // Summed locally and recorded once per pass, avoiding per-batch timer scopes.
    std::uint64_t responsesNs = 0;
    std::uint64_t promotionsNs = 0;
    std::uint64_t rowsVisited = 0;

    // A batch is visited for its changed rows (MarkRowChanged) or in full after a batch-wide
    // change; every kFullSweepIntervalNs a pass visits all rows, bounding a missed mark's delay.
    const std::uint64_t passNowNs = QueryCacheSteadyNowNs();
    const bool fullSweep = passNowNs - lastFullSweepNs >= kFullSweepIntervalNs;
    if (fullSweep)
        lastFullSweepNs = passNowNs;

    for (const auto &batch : active)
        rowsVisited += SettleBatch(batch, fullSweep, responsesNs, promotionsNs);

    if (timed && !active.empty())
    {
        AddDispatchTime(ServiceDispatchSection::Responses, responsesNs);
        AddDispatchTime(ServiceDispatchSection::Promotions, promotionsNs);
        dispatchRowsScanned += rowsVisited;
    }

    return fullSweep;
}

// Pass step 4: hands batches whose response and physical/control children are done to the
// reclaim thread. Without `fullSweep` only batches changed since their last check are tested.
void Service::Impl::RetireBatches(bool timed, bool fullSweep)
{
    const std::uint64_t retireStartNs = timed ? QueryCacheSteadyNowNs() : 0;
    for (auto iterator = active.begin(); iterator != active.end();)
    {
        // A responded batch may still pin CPU/GPU owners. The predicate can only turn true after
        // a change, so only changed batches are tested (all on a full sweep).
        if (!fullSweep && !(*iterator)->retireCheck)
        {
            ++iterator;
            continue;
        }

        (*iterator)->retireCheck = false;
        if (!Retired(**iterator))
        {
            ++iterator;
            continue;
        }

        --activeExecutionSlots;
        --activeRequests;

        // The reclaim thread gets the last owning reference.
        retiredBatches.push_back(std::move(*iterator));
        iterator = active.erase(iterator);
    }

    HandRetired(retiredBatches);

    if (timed)
        AddDispatchTime(ServiceDispatchSection::Retire, QueryCacheSteadyNowNs() - retireStartNs);
}

// End of a pass: waits at most 100 us for a producer or CPU completion (Wait section).
void Service::Impl::WaitForDispatchWork()
{
    DispatchScope waitScope(*this, ServiceDispatchSection::Wait);
    std::unique_lock<std::mutex> lock(dispatchWakeMutex);
    dispatchWake.wait_for(lock, std::chrono::microseconds(100));
}

// Dispatcher loop: admission, CPU/GPU completion, new GPU work and response joins (blocking CPU
// searches run elsewhere); shutdown then collects the drain proofs.
void Service::Impl::Dispatch()
{
    activeQueryCacheWorker = this;
    
    for (;;)
    {
        const std::uint64_t passStartNs = config.captureStageTiming ? QueryCacheSteadyNowNs() : 0;

        // 1. Admit pending requests into free execution slots.
        AdmitPending();
        UpdateExecutionSlotCounts();

        // 2. Reclaim completed phases, then submit ready work to free GPU slots.
        PollCpu();
        PollAndSubmitGpu();

        // 3. Settle responses, then optional promotions.
        const bool timed = config.captureStageTiming;
        const bool fullSweep = SettleActiveBatches(timed);

        // 4. Retire batches whose response and physical/control children are done.
        RetireBatches(timed, fullSweep);
        
        // Requests admitted now are prepared next pass, so Responses never sees an unset join.
        PumpDemandPreparations();
        
        // Candidates go to Control and use no background slot.
        PumpCandidates();
        UpdateExecutionSlotCounts();

        // Exit only after stop and a full drain of requests, CPU jobs, candidates and demand.
        if (stopRequested.load(std::memory_order_acquire) && activeRequests.load() == 0 &&
            activeCpuJobs.load() == 0 && candidates.empty() && pendingDemand.empty())
            break;

        // Busy time of this pass, excluding the idle wait.
        if (timed)
            AddDispatchTime(ServiceDispatchSection::Pass, QueryCacheSteadyNowNs() - passStartNs);

        WaitForDispatchWork();
    }

    // 5. Collect the I/O, control-upload and CUDA drain proofs. All CPU jobs have ended, so
    // ioProof only needs StopIO to succeed.
    bool ioStopSucceeded = true;
    try
    {
        links.cpu->StopIO();
    }
    catch (...)
    {
        ioStopSucceeded = false;
    }

    ioProof = ioStopSucceeded;

    // controlProof needs both StopAdmission and Drain to succeed.
    bool controlStopSucceeded = true;
    try
    {
        links.control->StopAdmission();
    }
    catch (...)
    {
        controlStopSucceeded = false;
    }

    try
    {
        links.control->Drain();
        controlProof = controlStopSucceeded;
    }
    catch (...)
    {
        controlProof = false;
        SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "QueryCache control/upload drain is unproven\n");
    }

    // Drain CUDA work and release the GPU backend on this thread.
    std::string error;
    gpuProof = gpu->Drain(error);

    // Destroyed on its dispatcher owner; after an unproven drain its quarantine retains slots,
    // queries and epoch pins.
    gpu.reset();

    workersStop.store(true, std::memory_order_release);
    workerWake.notify_all();
    activeQueryCacheWorker = nullptr;
}

} // namespace RVECTOR
} // namespace SPTAG
