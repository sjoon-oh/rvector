// Internal declarations of the QueryCache service (Core/Service.h). Service::Impl owns the
// ingress queue, execution slots, GPU groups, CPU worker pool and dispatcher thread; its records
// live in namespace service_detail. Service sources:
//
//   Service/ServiceHelpers.h         stateless helpers shared by the service sources
//   Service/ServiceRow.h             row stages, query row, client batch and GPU group records
//   Service/ServiceJobs.h            CPU-pool jobs and delayed promotion candidates
//   Service/ServiceDispatchTiming.h  dispatcher time sections
//   Service/ServiceCpuTasks.h        resumable CPU tasks (only ServiceCpu/ServiceDemand.cpp)
//   Service.cpp                      construction, Stop, capacity arithmetic, public facade
//   Service/ServiceAdmission.cpp     admission: pending slots, batch creation, Submit, Prepare
//   Service/ServiceCpu.cpp           CPU job queueing, workers, row job, CPU completion polling
//   Service/ServiceDemand.cpp        Demand Push preparation jobs
//   Service/ServiceGpuSubmit.cpp     GPU group formation and submission, the batch route
//   Service/ServiceGpuEvents.cpp     GPU lookup classification, recency, completions, failure
//   Service/ServiceResponse.cpp      joining the GPU and CPU branches into public responses
//   Service/ServicePromotion.cpp     promotion candidate queue handed to Control
//   Service/ServiceDispatch.cpp      dispatcher loop and state retirement
//   Service/ServiceStats.cpp         Stats() and Diagnostics()
#pragma once

#include "src/Core/RVector/Core/Service/ServiceHelpers.h"
#include "src/Core/RVector/Core/Service/ServiceDispatchTiming.h"
#include "src/Core/RVector/Core/Service/ServiceJobs.h"
#include "src/Core/RVector/Core/Service/ServiceRow.h"

#include <unordered_map>
#include <unordered_set>

namespace SPTAG
{
namespace RVECTOR
{

using namespace service_detail;

// Ownership: producers publish batches; one dispatcher owns states and GPU groups; workers
// report completions. Public completion and final reclamation are separate events.
class Service::Impl
{
    // Dispatcher-only FIFO of waiting promotion candidates (expire after promotionTTLMS).
    std::deque<ServiceCandidate> candidates;

    // Dispatcher-only indexes over `candidates` (UnindexCandidate before an entry leaves): one
    // waiting request per duplicate key, and waiting candidates per batch (no zero entries).
    std::unordered_set<std::shared_ptr<const ServiceRowQuery>, ServiceCandidateKeyHash,
                       ServiceCandidateKeyEqual>
        candidateKeys;
    std::unordered_map<std::uint64_t, std::size_t> candidatesPerBatch;

    // Demand-preparation tickets taken from the control channel, and how many are running.
    std::deque<std::shared_ptr<DemandPreparationTicket>> pendingDemand;
    std::size_t demandPreparationActive = 0;

    std::unique_ptr<PromotionBudget> promotionBudget;

  public:
    PromotionBudgetStats PromotionBudgetSnapshot() const noexcept
    {
        return promotionBudget->Snapshot();
    }

    // Byte limit of the promotion budget while a cache snapshot restore runs (0 = configured).
    void SetPromotionByteLimit(std::uint64_t bytes) noexcept
    {
        promotionBudget->SetSegmentByteLimit(bytes);
    }

    // Immutable configuration, non-null role links and the GPU backend (freed by the dispatcher).
    ServiceConfig config;
    ServiceLinks links;
    std::unique_ptr<IGpuResident> gpu;

    // Pending batches: producers publish, only the dispatcher pops.
    PendingQueue<std::shared_ptr<ServiceBatch>> ingress;

    // Rings sized per row (QueueCapacity), so bounded_push never fails: demand CPU jobs,
    // demand-preparation jobs, worker-to-dispatcher completions.
    BoundedPostingQueue<ServiceCpuJob> jobs;
    BoundedPostingQueue<ServiceCpuJob> backgroundJobs;
    BoundedPostingQueue<ServiceCpuJob> cpuCompletions;

    // Dispatcher-owned: States holding execution slots, and GPU groups in flight.
    std::vector<std::shared_ptr<ServiceBatch>> active;
    std::vector<std::shared_ptr<ServiceBatchGroup>> gpuGroups;

    // Only the dispatcher uses this buffer; the group epoch owns every pointed-to cell.
    std::vector<RecencyCell *> recencyScratch;

    std::vector<std::thread> workers;
    std::thread dispatcher;

    // The "qc-reclaim" thread destroys retired batches outside the lock; Stop() ends it after the
    // dispatcher, so every ServiceBatch dies before the service owners.
    std::mutex reclaimMutex;
    std::condition_variable reclaimWake;
    std::vector<std::shared_ptr<ServiceBatch>> reclaimPending; // guarded by reclaimMutex
    bool reclaimStop = false;                           // guarded by reclaimMutex
    std::thread reclaimer;

    // Moves this pass's retired States to the reclaim thread (one lock per pass).
    void HandRetired(std::vector<std::shared_ptr<ServiceBatch>> &retired)
    {
        if (retired.empty())
            return;

        {
            std::lock_guard<std::mutex> lock(reclaimMutex);
            for (auto &batch : retired)
                reclaimPending.push_back(std::move(batch));
        }

        retired.clear();
        reclaimWake.notify_one();
    }

    // Reclaim thread body: destroys handed-over States until stopped and drained.
    void Reclaim()
    {
        std::vector<std::shared_ptr<ServiceBatch>> batch;
        for (;;)
        {
            {
                std::unique_lock<std::mutex> lock(reclaimMutex);
                reclaimWake.wait(lock, [&] { return reclaimStop || !reclaimPending.empty(); });
                if (reclaimPending.empty() && reclaimStop)
                    return;
                batch.swap(reclaimPending);
            }

            // Destruction happens here, outside the lock.
            reclaimedStates.fetch_add(batch.size(), std::memory_order_relaxed);
            batch.clear();
        }
    }

    // Stops the reclaim thread after it destroyed everything handed over (idempotent).
    void StopReclaimer()
    {
        {
            std::lock_guard<std::mutex> lock(reclaimMutex);
            reclaimStop = true;
        }

        reclaimWake.notify_one();
        if (reclaimer.joinable())
            reclaimer.join();
    }

    // Publisher gate: the top bit closes admission, the low bits count producers inside Submit.
    static constexpr std::uint64_t admissionClosed = std::uint64_t{1} << 63;
    std::atomic<std::uint64_t> publisherGate{0};
    std::mutex publisherWaitMutex;
    std::condition_variable publishersDone;

    std::mutex pendingWaitMutex;
    std::condition_variable pendingSlotFreed;

    // pendingBatches, executingBatches and admissionWaiters are generated counters (below).

    // Execution slots currently held by serving batches (dispatcher only).
    std::size_t activeExecutionSlots = 0;

    // Admission open; dispatcher must drain and exit; workers must stop (set by Dispatch).
    std::atomic<bool> accepting{true};
    std::atomic<bool> stopRequested{false};
    std::atomic<bool> workersStop{false};

    // dispatchWake: only the dispatcher waits (100 us); notified by Submit, completions, stop.
    // workerWake: only CPU workers wait (30 us with I/O pending, 1 ms idle); one notify per job,
    // all at stop. Notifies skip the mutex; the bounded waits cover a lost wake-up.
    std::mutex dispatchWakeMutex;
    std::condition_variable dispatchWake;
    std::mutex workerWakeMutex;
    std::condition_variable workerWake;

    std::mutex stopMutex;

    // stopped = Stop completed; gpuFailed latches a fatal GPU error; *Proof = drain proven.
    bool stopped = false;
    bool gpuFailed = false;
    bool gpuProof = false;
    bool ioProof = false;
    bool controlProof = false;

    // One nonce per query row.
    std::atomic<std::uint64_t> nextNonce{1};

    // One atomic per COUNTER entry of Observation/ServiceCounters.def (memory orders there);
    // FIELD entries get none. ReservePending also bounds pendingBatches with a CAS loop.
#define QUERY_CACHE_SERVICE_COUNTER(field, order, key, unit, summary, description)                \
    std::atomic<std::uint64_t> field{0};
#define QUERY_CACHE_SERVICE_FIELD(field, key, unit, summary, description) // No atomic member.
#include "inc/Core/RVector/Core/Observation/ServiceCounters.def"
#undef QUERY_CACHE_SERVICE_FIELD
#undef QUERY_CACHE_SERVICE_COUNTER

    // Dispatcher time accounting (gated by captureStageTiming): written only by the dispatcher,
    // read by Stop() after dispatcher.join(), so plain integers suffice. Pass contains PollGpu,
    // Responses, Promotions and Retire (sums are NOT additive); Wait lies outside Pass.
    std::array<ServiceDispatchTimer, static_cast<std::size_t>(ServiceDispatchSection::Count)>
        dispatchTimers;

    // Rows visited by SettleBatch, summed over passes (stage timing only; like dispatchTimers).
    std::uint64_t dispatchRowsScanned = 0;

    // Adds this scope's positive elapsed ns and one count to a dispatcher section (no-op with
    // timing off), also when unwound by an exception.
    class DispatchScope
    {
      public:
        DispatchScope(Impl &owner, ServiceDispatchSection section)
            : enabled_(owner.config.captureStageTiming), timer_(owner.dispatchTimers[static_cast<std::size_t>(section)])
        {
            if (enabled_)
                start_ = std::chrono::steady_clock::now();
        }

        ~DispatchScope()
        {
            if (!enabled_)
                return;

            const std::int64_t elapsed =
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start_).count();
            if (elapsed > 0)
                timer_.ns += static_cast<std::uint64_t>(elapsed);
            ++timer_.count;
        }

        DispatchScope(const DispatchScope &) = delete;
        DispatchScope &operator=(const DispatchScope &) = delete;

      private:
        bool enabled_ = false;
        ServiceDispatchTimer &timer_;
        std::chrono::steady_clock::time_point start_;
    };

    // Adds an already measured duration; cheaper than one scope per state.
    void AddDispatchTime(ServiceDispatchSection section, std::uint64_t elapsedNs) noexcept
    {
        auto &timer = dispatchTimers[static_cast<std::size_t>(section)];
        timer.ns += elapsedNs;
        ++timer.count;
    }

    PostingShutdownReport shutdown;

// Section: capacity and host-reservation arithmetic (static; also exposed to the Runtime).

    // Execution slots (batches held until physical retirement): max(cpuWorkers, gpuSlots).
    // Throws std::invalid_argument for unsupported pool sizes.
    static std::size_t ExecutionSlots(const ServiceConfig &configuration)
    {
        if (configuration.topM < 1 || configuration.topM > 16 ||
            (configuration.cpuWorkers != 4 && configuration.cpuWorkers != 8 &&
             configuration.cpuWorkers != 16) ||
            configuration.gpuSlots == 0 || configuration.gpuSlots > 64 ||
            configuration.promotionBackgroundJobs > 4096)
            throw std::invalid_argument("Invalid QueryCache execution slot capacity");
        return (std::max)(static_cast<std::size_t>(configuration.cpuWorkers),
                          configuration.gpuSlots);
    }

    // Capacity of `active`: execution slots plus background learning slots.
    static std::size_t StateCapacity(const ServiceConfig &configuration)
    {
        return static_cast<std::size_t>(
            Add(ExecutionSlots(configuration), configuration.promotionBackgroundJobs));
    }

    static std::size_t QueueCapacity(const ServiceConfig &configuration);

    Impl(ServiceConfig configuration, std::unique_ptr<IGpuResident> backend,
         ServiceLinks serviceLinks);

    ~Impl()
    {
        Stop();
    }

// Section: producer-side admission (Submit, pending slots, publisher gate).

    // Wakes WaitForPendingSlot waiters after the pending count or admission state changed.
    void NotifyPendingSlotFreed()
    {
        // Notify under the waiters' mutex to avoid a lost wake.
        std::lock_guard<std::mutex> lock(pendingWaitMutex);
        pendingSlotFreed.notify_all();
    }

    // Closes admission: new Submit/WaitForPendingSlot calls fail; waiters are woken.
    void CloseAdmission() noexcept
    {
        accepting.store(false, std::memory_order_release);
        publisherGate.fetch_or(admissionClosed, std::memory_order_acq_rel);
        NotifyPendingSlotFreed();
    }

    bool EnterPublisher() noexcept;

    // Leaves the publisher gate; the last producer after closure wakes the waiting thread.
    void LeavePublisher() noexcept
    {
        const std::uint64_t previous = publisherGate.fetch_sub(1, std::memory_order_acq_rel);
        if ((previous & admissionClosed) && (previous & ~admissionClosed) == 1)
        {
            std::lock_guard<std::mutex> lock(publisherWaitMutex);
            publishersDone.notify_all();
        }
    }

    bool ReservePending();

    // Releases a pending slot (dispatcher pop or submit rollback) and wakes waiting producers.
    void ReleasePending()
    {
        pendingBatches.fetch_sub(1, std::memory_order_acq_rel);
        NotifyPendingSlotFreed();
    }

    bool WaitForPendingSlot(const std::shared_ptr<std::atomic<bool>> &cancellation);

    std::shared_ptr<ServiceBatch> MakeServiceBatch(const BatchRequest &request);

    // Allocates per-row state once the dispatcher reserved an execution slot.
    void ActivateBatch(ServiceBatch &batch)
    {
        batch.rows.resize(batch.queries->count);
    }

    ServiceSubmission Submit(BatchRequest &request);

    void AdmitPending();

    void UpdateExecutionSlotCounts() noexcept;

    void CheckEpoch(const ServiceBatch &batch, const GpuEpoch &epoch) const;

    void Prepare(ServiceBatch &batch);

    void FinishCpu(const std::shared_ptr<ServiceBatch> &batch, int rowIndex);

    void EnqueueCpu(const std::shared_ptr<ServiceBatch> &batch, int rowIndex);

    void DeliverRoute(ServiceBatchGroup &group, const std::shared_ptr<const GpuRoutePacket> &packet);

    // Route packet -> rows of one batch (shared by DeliverRoute and the batch route).
    void DeliverRouteToRows(const std::shared_ptr<ServiceBatch> &batch, int firstRow,
                            const std::shared_ptr<const GpuRoutePacket> &packet);

    // One batch-route job for a batch that skips the GPU lookup.
    void BeginBatchRoute(const std::shared_ptr<ServiceBatch> &batch);

    // Worker side of a batch-route job; runs inline and posts its completion.
    void RunBatchRoute(ServiceCpuJob::BatchRoute job) noexcept;

    void QueueCpuAfterRoute(const std::shared_ptr<ServiceBatch> &batch, int rowIndex);

    // Merges the GPU results over the covered postings into a miss's CPU result.
    void MergeGpuMissResults(const ServiceBatch &batch, ServiceRow &row);

    // Merges a GPU branch (<= k entries) and the row's CPU Top-K into one canonical Top-K;
    // `candidateLimit` bounds joined and unique candidates. Success replaces row.cpuResult.topK;
    // on failure the row is unchanged and the caller handles it.
    static TransitionContractError MergeGpuBranchIntoCpu(const ServiceBatch &batch, ServiceRow &row,
                                                         const std::vector<BasicResult> &gpuBranch,
                                                         std::size_t candidateLimit);

// Section: GPU lookup notice to per-row classification.

    void Lookup(const std::shared_ptr<ServiceBatch> &batch, const GpuResidentNotice *notice);

    // Section: resumable CPU jobs (row job, demand preparation).

    // Resumable CPU tasks hold `Impl &`, so they are members; see Service/ServiceCpuTasks.h.
    class RowJob;

    void FinishDemandPreparation(const ServiceCpuJob::Demand &job,
                                 DemandPreparationState result) noexcept;

    class DemandPreparationJob;

    void PumpDemandPreparations();

    bool SelectCpuJob(ServiceCpuJob &job, std::size_t &backgroundDebt);

    void Worker();

// Section: GPU groups (formation, submission).

    // Submitted group of a completion token; an unknown token is a fatal identity error.
    std::shared_ptr<ServiceBatchGroup> FindSubmittedGroup(std::uint64_t token)
    {
        for (const auto &group : gpuGroups)
            if (group->submitted && group->submission->token == token)
                return group;

        recencyStaleIdentities.fetch_add(1, std::memory_order_relaxed);
        throw std::runtime_error("GPU completion has an unknown request nonce");
    }

    // Groups only prepared, unsubmitted batches with equal settings, dtype and shape.
    bool Compatible(const ServiceBatch &first, const ServiceBatch &next) const
    {
        return !next.gpuSubmitted && !next.gpuDone && next.prepared &&
               first.settings == next.settings &&
               first.queries->valueType == next.queries->valueType &&
               first.queries->dimension == next.queries->dimension;
    }

    std::shared_ptr<ServiceBatchGroup> MakeServiceBatchGroup(
        const std::shared_ptr<ServiceBatch> &first);

    void SubmitGpuBatchGroups();

    void PollCpu();

    // Counts a recency identity violation and throws (corrupt GPU selection/epoch mapping).
    [[noreturn]] void FailRecencyIdentity(const char *message)
    {
        recencyStaleIdentities.fetch_add(1, std::memory_order_relaxed);
        throw std::runtime_error(message);
    }

    void RecordGpuRecency(const ServiceBatchGroup &group,
                          const GpuResidentCompletion &completion);

    // One member's notice cut from a group-wide notice/completion; hit rows are validated.
    template <typename GroupOutput>
    GpuResidentNotice SliceNotice(const std::shared_ptr<ServiceBatch> &batch, int firstRow,
                                  const GroupOutput &output);

    // PollGpu steps (ServiceGpuEvents.cpp).
    void DrainNotices(std::string &error);

    void DrainRoutePackets(std::string &error);

    void ValidateFinalRows(const std::shared_ptr<ServiceBatchGroup> &group,
                           const GpuResidentCompletion &completion, int k,
                           std::vector<std::vector<BasicResult>> &validatedRows);

    void StoreFinalResults(const std::shared_ptr<ServiceBatchGroup> &group,
                           const GpuResidentCompletion &completion,
                           std::vector<std::vector<BasicResult>> &validatedRows);

    void SettleFinal(GpuResidentCompletion &completion);

    void DrainFinals(std::string &error);

    void PollGpu();

    void FailGpu(const std::string &reason);

    // PublishResponses publishes once all rows responded (true if it published now).
    void RespondRow(ServiceBatch &batch, int rowIndex);

    bool PublishResponses(ServiceBatch &batch);

    // Section: optional promotion (candidate queue handed to Control).

    std::shared_ptr<const ServiceRowQuery> RowQuery(ServiceBatch &batch, int rowIndex);

    void OfferCandidate(ServiceBatch &batch, int rowIndex);

    // Removes a candidate from the indexes; call before it leaves the queue.
    void UnindexCandidate(const ServiceCandidate &candidate) noexcept;

    // Per-row promotion step of SettleBatch: a completed miss offers a candidate.
    void PromoteRow(ServiceBatch &batch, int rowIndex);

    void PumpCandidates();

// Section: dispatcher events.

    // Marks one row changed (CPU completion) so the next pass settles it; listed at most once,
    // not while the batch awaits a full visit. Dispatcher only.
    void MarkRowChanged(ServiceBatch &batch, int rowIndex)
    {
        auto &row = batch.rows[rowIndex];
        batch.retireCheck = true;
        if (batch.fullScan || row.changeQueued)
            return;

        row.changeQueued = true;
        batch.changedRows.push_back(rowIndex);
    }

    // Batch-wide change: the next pass visits every row. Dispatcher only.
    void MarkBatchChanged(ServiceBatch &batch)
    {
        batch.fullScan = true;
        batch.retireCheck = true;
    }

    // Wakes the waiter right after the batch promise is settled. Dispatcher only.
    static void NotifySettled(const ServiceBatch &batch)
    {
        if (batch.completionSignal)
            batch.completionSignal->Notify();
    }

    // Settles changed rows (all with `fullVisit`); returns the rows visited.
    std::size_t SettleBatch(const std::shared_ptr<ServiceBatch> &batch, bool fullVisit,
                            std::uint64_t &responsesNs, std::uint64_t &promotionsNs);

    // Safety net: every kFullSweepIntervalNs one pass visits every row, bounding the delay of a
    // path that forgot to mark its change.
    static constexpr std::uint64_t kFullSweepIntervalNs = 1000000;
    std::uint64_t lastFullSweepNs = 0;

    // Rows of one batch visited in the current pass (reused buffer, dispatcher only).
    std::vector<int> visitRows;

    // States retired this pass, handed to the reclaim thread at its end (dispatcher only).
    std::vector<std::shared_ptr<ServiceBatch>> retiredBatches;

    // Section: retirement, the dispatcher loop and shutdown.

    // A batch retires after physical CPU/GPU completion, not at response: an InFlight or Parked
    // row still owns CPU work. Promotion candidates never hold the ServiceBatch.
    bool Retired(const ServiceBatch &batch) const
    {
        if (!batch.publicDone || !batch.gpuDone)
            return false;
        for (const auto &row : batch.rows)
            if (row.cpuStage == RowCpuStage::InFlight || row.cpuStage == RowCpuStage::Parked)
                return false;
        return true;
    }

    // Pass steps (ServiceDispatch.cpp); SettleActiveBatches returns true on a full sweep.
    void PollAndSubmitGpu();

    bool SettleActiveBatches(bool timed);

    void RetireBatches(bool timed, bool fullSweep);

    void WaitForDispatchWork();

    void Dispatch();

    PostingShutdownReport Stop();
};

} // namespace RVECTOR
} // namespace SPTAG
