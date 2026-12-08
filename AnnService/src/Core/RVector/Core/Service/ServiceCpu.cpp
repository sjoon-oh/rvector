// Service: CPU job queueing, worker loops, the CPU row job and CPU completion polling.
#include "src/Core/RVector/Core/Service/ServiceImpl.h"
#include "src/Core/RVector/Core/Service/ServiceCpuTasks.h"

namespace SPTAG
{
namespace RVECTOR
{

// Dispatcher: ends a row's CPU side after its physical phase, merges GPU miss scores (if any)
// and reports to the join.
void Service::Impl::FinishCpu(const std::shared_ptr<ServiceBatch> &batch, int rowIndex)
{
    auto &row = batch->rows[rowIndex];

    // Callers (PollCpu, FailGpu) finish only Parked rows.
    if (row.cpuStage != RowCpuStage::Parked)
        throw std::logic_error("CPU sequence completed twice or before physical completion");

    // Parked -> Done.
    row.cpuStage = RowCpuStage::Done;

    // The next dispatcher pass settles this row.
    MarkRowChanged(*batch, rowIndex);

    // A miss with GPU-scored postings merges them before the join learns the CPU side finished;
    // other misses evaluated their whole scope on the CPU.
    if (row.cpuResult.gpuMissCoverage && row.cpuStatus == ErrorCode::Success)
        MergeGpuMissResults(*batch, row);

    row.join.OnCpuComplete(row.cpuStatus);
}

// Merges the GPU top-K over the row's covered postings (carried by the route packet) into the
// canonical CPU result; VIDs scored by both sides collapse into one entry. A failed merge fails
// the row's CPU status.
void Service::Impl::MergeGpuMissResults(const ServiceBatch &batch, ServiceRow &row)
{
    // The packet view the evaluation used: the row's missK results.
    const PqRowSelectionRef selection =
        PacketPqSelection(row.deviceRoutePacket, row.deviceRouteIndex);
    if (!selection.missResults)
    {
        // Unreachable while the evaluation saw miss results in this packet; fail the row.
        row.cpuStatus = ErrorCode::Fail;
        return;
    }

    const GpuPostingResult *results = selection.missResults.get();
    std::vector<BasicResult> branch;
    branch.reserve(std::size_t(batch.settings.k));
    for (int rank = 0; rank < selection.missK && int(branch.size()) < batch.settings.k; ++rank)
    {
        const GpuPostingResult &result = results[rank];

        // Padding ends the sorted list.
        if (result.vectorID < 0)
            break;
        branch.emplace_back(result.vectorID, result.distance);
    }

    try
    {
        branch = ValidBranch(branch, batch.settings.k);

        // The merged list replaces the row's CPU Top-K.
        if (MergeGpuBranchIntoCpu(batch, row, branch, config.maxUniqueCandidates) !=
            TransitionContractError::Success)
        {
            row.cpuStatus = ErrorCode::Fail;
            return;
        }

        ++missGpuMerged;
    }
    catch (const std::exception &)
    {
        row.cpuStatus = ErrorCode::Fail;
    }
}

// The dispatcher's one GPU/CPU Top-K merge. Both branches are canonical lists of at most k
// entries; a VID seen twice must score bit-identically (exact contract) or keeps the smaller
// score (tolerant). Output is sorted by (distance, VID), independent of branch order.
TransitionContractError Service::Impl::MergeGpuBranchIntoCpu(
    const ServiceBatch &batch, ServiceRow &row, const std::vector<BasicResult> &gpuBranch,
    std::size_t candidateLimit)
{
    // Scores follow the batch's numeric contract (bitwise or tolerant).
    const QueryBlock &queries = *batch.queries;
    const GpuNumericContract contract =
        MakeGpuNumericContract(queries.valueType, queries.dimension);
    const CanonicalTopKLimits limits{std::size_t(batch.settings.k), candidateLimit, candidateLimit,
                                     contract.scoreTolerance};

    std::vector<BasicResult> merged;
    const TransitionContractError status =
        MergeCanonicalTopK(gpuBranch, row.cpuResult.topK, limits, merged);
    if (status == TransitionContractError::Success)
        row.cpuResult.topK = std::move(merged);
    return status;
}

// Queues a classified demand miss's one native CPU phase (at most one per row at a time). The
// job keeps its ServiceBatch alive after caller completion.
void Service::Impl::EnqueueCpu(const std::shared_ptr<ServiceBatch> &batch, int rowIndex)
{
    auto &row = batch->rows[rowIndex];
    if (row.CpuDone())
        return;
    if (row.cpuStage == RowCpuStage::InFlight)
        return; // The already queued phase covers the demand.
    
    // One native phase: route from the GPU heads, then evaluation (skipping GPU-scored postings).
    if (!row.CpuIdle())
        throw std::logic_error("A row may own only one physical CPU phase at a time");

    // NotStarted -> InFlight until PollCpu sees the job complete.
    row.cpuStage = RowCpuStage::InFlight;
    ++activeCpuJobs;

    // Row jobs use the demand ring; Demand Push preparations use the background ring.
    ServiceCpuJob job{ServiceCpuJob::Row{batch, rowIndex}};
    if (!jobs.bounded_push(std::move(job)))
        std::terminate(); // One phase per row fits the preallocated ring.
    workerWake.notify_one();
}

// Section: CPU worker threads (job selection and loops).

namespace
{
// Lets a Demand Push job clear the selecting worker's background debt when it starts.
void AttachBackgroundDebt(service_detail::ServiceCpuJob &job, std::size_t &backgroundDebt) noexcept
{
    if (auto *demand = std::get_if<service_detail::ServiceCpuJob::Demand>(&job.work))
        demand->backgroundDebt = &backgroundDebt;
}
} // namespace

// Picks a worker's next CPU job. Demand jobs come first, but after promotionBackgroundBurst of
// them a background job is due (per-worker debt, cleared when it starts). False if both are empty.
bool Service::Impl::SelectCpuJob(ServiceCpuJob &job, std::size_t &backgroundDebt)
{
    // A due background job goes first.
    if (backgroundDebt >= config.promotionBackgroundBurst && backgroundJobs.pop(job))
    {
        AttachBackgroundDebt(job, backgroundDebt);
        ++promotionFairSelections;
        return true;
    }

    // Default lane: demand jobs accrue debt for the background lane.
    if (jobs.pop(job))
    {
        backgroundDebt = (std::min)(config.promotionBackgroundBurst, backgroundDebt + 1);
        return true;
    }

    // No demand job waiting: serve background work.
    if (backgroundJobs.pop(job))
    {
        AttachBackgroundDebt(job, backgroundDebt);
        return true;
    }

    return false;
}

// CPU worker thread: interleaves up to cpuSearchMaxActive resumable jobs while SSD reads are
// pending; exits once stopped with an empty window.
void Service::Impl::Worker()
{
    activeQueryCacheWorker = this;
    CpuSearchWindow window(config.cpuSearchMaxActive, config.cpuPipelineStats);
    std::size_t backgroundDebt = 0;

    for (;;)
    {
        bool progressed = window.Progress();

        // With room: demand preparations and row jobs join the window; batch routes run inline.
        if (window.HasRoom())
        {
            ServiceCpuJob job;
            const bool found = SelectCpuJob(job, backgroundDebt);
            if (found)
            {
                if (auto *demand = std::get_if<ServiceCpuJob::Demand>(&job.work))
                {
                    try
                    {
                        window.Admit(std::make_unique<DemandPreparationJob>(*this, *demand));
                    }
                    catch (...)
                    {
                        FinishDemandPreparation(*demand, DemandPreparationState::Failed);
                    }

                    progressed = true;
                    continue;
                }

                // Batch route of a batch that skipped the GPU lookup; posts its own completion.
                if (auto *batchRoute = std::get_if<ServiceCpuJob::BatchRoute>(&job.work))
                {
                    RunBatchRoute(std::move(*batchRoute));
                    continue;
                }

                // Row job; if admission throws, fail the row and post its completion at once.
                ServiceCpuJob::Row &rowJob = std::get<ServiceCpuJob::Row>(job.work);
                try
                {
                    window.Admit(std::make_unique<RowJob>(*this, rowJob));
                }
                catch (...)
                {
                    rowJob.batch->rows[std::size_t(rowJob.rowIndex)].cpuStatus = ErrorCode::Fail;
                    if (!cpuCompletions.bounded_push(job))
                        std::terminate();
                    dispatchWake.notify_one();
                }

                progressed = true;
            }
            else if (workersStop.load(std::memory_order_acquire) && window.Empty())
                break;
        }

        // Nothing progressed: sleep until woken (longer when the window is empty).
        if (!progressed)
        {
            const std::uint64_t started = QueryCacheSteadyNowNs();

            // Queued jobs and stop wake the worker; the 30 us bound polls AIO completions.
            std::unique_lock<std::mutex> lock(workerWakeMutex);
            workerWake.wait_for(lock,
                                window.Empty() ? std::chrono::microseconds(1000) : std::chrono::microseconds(30));

            config.cpuPipelineStats->idleNs.fetch_add(QueryCacheSteadyNowNs() - started);
        }
    }

    activeQueryCacheWorker = nullptr;
}

// Section: completion polling (CPU and GPU) and recency.

// Dispatcher: drains CPU completions. Batch-route and demand-preparation jobs update counters;
// a row job moves its row InFlight -> Parked and finishes the row's CPU side.
void Service::Impl::PollCpu()
{
    ServiceCpuJob completion;

    // Drain without waiting; the queue publishes worker writes before the dispatcher reads them.
    while (cpuCompletions.pop(completion))
    {
        // A finished batch route; its packet reaches the rows like a GPU route packet.
        if (const auto *batchRoute = std::get_if<ServiceCpuJob::BatchRoute>(&completion.work))
        {
            --activeCpuJobs;
            if (batchRoute->packet->status != ErrorCode::Success)
                ++batchRouteFailures;

            DeliverRouteToRows(batchRoute->batch, 0, batchRoute->packet);
            MarkBatchChanged(*batchRoute->batch);
            continue;
        }

        // Demand-preparation completion: only bookkeeping.
        if (std::holds_alternative<ServiceCpuJob::Demand>(completion.work))
        {
            --activeCpuJobs;
            --demandPreparationActive;
            continue;
        }

        // Row completion; each row owns at most one physical CPU phase.
        const ServiceCpuJob::Row &done = std::get<ServiceCpuJob::Row>(completion.work);
        auto &row = done.batch->rows[std::size_t(done.rowIndex)];
        if (row.cpuStage != RowCpuStage::InFlight)
            throw std::logic_error("Duplicate CPU phase completion");

        // InFlight -> Parked; FinishCpu below ends the CPU side.
        row.cpuStage = RowCpuStage::Parked;
        --activeCpuJobs;

        // The route step ran too, so the row's route is ready from now on (CpuPhaseEnded).
        MarkRowChanged(*done.batch, done.rowIndex);
        FinishCpu(done.batch, done.rowIndex);
    }
}

// Row job start: prepare the posting search, then create the evaluation child. Lookup fixed the
// row's mode before queueing.
std::unique_ptr<CpuSearchTask> Service::Impl::RowJob::Start()
{
    ServiceBatch &batch = *work.batch;
    ServiceRow &row = JobRow();
    const QueryBlock &queries = *batch.queries;

    // Prepare from the row's GPU heads; without heads fall back to RouteOneRow.
    if (row.deviceRoutePacket)
    {
        StageTimer timer(service.config.captureStageTiming, service.cpuRoutePlanNs,
                         service.cpuRoutePlanTimingCount);

        // Row deviceRouteIndex of the packet's [count, capacity] head plane.
        const GpuRoutePacket &packet = *row.deviceRoutePacket;
        const BasicResult *heads = packet.heads.data() + row.deviceRouteIndex * packet.capacity;
        row.searchData = service.links.cpu->PreparePostingSearch(
            queries, work.rowIndex, batch.settings, heads, packet.capacity);
    }
    else
    {
        row.searchData = service.links.cpu->RouteOneRow(queries, work.rowIndex, batch.settings);
    }

    // The data is immutable and shared by later phases; a row without it fails.
    if (!row.searchData)
        throw std::runtime_error("CPU side returned no posting search data");
    if (row.searchData->seeds->seedIDs.size() > std::size_t(batch.settings.headCapacity))
        throw std::runtime_error("CPU route exceeded bounded seed capacity");

    // Evaluation child: skips postings the lookup already scored. It borrows the batch, which
    // this job keeps alive.
    std::unique_ptr<CpuSearchTask> evaluation =
        service.links.cpu->BeginEvaluate(batch, work.rowIndex);
    if (!evaluation)
        throw std::runtime_error("CPU evaluator returned no task");
    return evaluation;
}

// Row job post-work: native Demand output keeps its order and padding and must hold exactly K
// entries; other branches are re-validated into canonical form.
void Service::Impl::RowJob::Finish()
{
    ServiceRow &row = JobRow();
    const int k = work.batch->settings.k;
    if (!row.cpuResult.nativeOrderedResult)
        row.cpuResult.topK = ValidBranch(row.cpuResult.topK, k);
    else if (row.cpuResult.topK.size() != std::size_t(k))
        throw std::runtime_error("Native Demand did not preserve ordered K");
}

// Row job end (success, cancel or failure): posts to the dispatcher's completion ring, the only
// place a physical CPU phase ends.
void Service::Impl::RowJob::OnEnd(ChildTaskEnd) noexcept
{
    // Last read of the row: after bounded_push the dispatcher owns it, so Status() uses this copy.
    finalStatus = JobRow().cpuStatus;
    if (!service.cpuCompletions.bounded_push(ServiceCpuJob{work}))
        std::terminate();

    // A completion wakes only the dispatcher (its single consumer).
    service.dispatchWake.notify_one();
}

// A failed step of the row job is logged; ChildTask then cancels it and drains the child.
void Service::Impl::RowJob::OnError(const char *what) noexcept
{
    if (what)
        SPTAGLIB_LOG(Helper::LogLevel::LL_Error,
                     "CPU pipeline child failed request=%llu row=%d: %s\n",
                     static_cast<unsigned long long>(work.batch->nonce), work.rowIndex, what);
}

// Worker side of a batch-route job: one RouteBatch call; an exception yields a failed packet so
// rows fall back to RouteOneRow. Only the dispatcher attaches the packet to the rows.
void Service::Impl::RunBatchRoute(ServiceCpuJob::BatchRoute job) noexcept
{
    const ServiceBatch &batch = *job.batch;
    std::shared_ptr<const GpuRoutePacket> packet;
    try
    {
        packet = links.cpu->RouteBatch(*batch.queries, batch.settings);
        if (!packet || packet->count != batch.queries->count ||
            packet->routed.size() != std::size_t(packet->count) ||
            packet->heads.size() != std::size_t(packet->count) * std::size_t(packet->capacity))
            throw std::runtime_error("Batch route returned a malformed packet");

        batchRouteRows.fetch_add(std::uint64_t(packet->count), std::memory_order_relaxed);
    }
    catch (...)
    {
        // A failed packet of the right shape: no row is routed.
        auto failed = std::make_shared<GpuRoutePacket>();
        failed->count = batch.queries->count;
        failed->capacity = 0;
        failed->status = ErrorCode::Fail;
        failed->routed.assign(std::size_t(failed->count), 0);
        packet = std::move(failed);
    }

    job.packet = std::move(packet);
    if (!cpuCompletions.bounded_push(ServiceCpuJob{std::move(job)}))
        std::terminate();
    dispatchWake.notify_one();
}

} // namespace RVECTOR
} // namespace SPTAG
