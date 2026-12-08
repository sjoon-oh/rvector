// QueryCache Service: construction, shutdown, capacity arithmetic and the public facade.
// Flow: Submit -> dispatcher admits and submits to the GPU -> each row is a FastHit or a
// DemandMiss (CPU native path) -> per-row join settles the batch -> misses become candidates.
// Threading: producers call Submit; ONE dispatcher thread owns batches, rows and GPU/candidate
// containers; cpuWorkers threads run CPU jobs; Control owns residency.
#include "src/Core/RVector/Core/Service/ServiceImpl.h"
#include "inc/Helper/ThreadName.h"

namespace SPTAG
{
namespace RVECTOR
{

// Capacity of each child-job ring: a row owns at most one physical phase at a time, so it is
// sized by the execution slots, not by the pending queue.
std::size_t Service::Impl::QueueCapacity(const ServiceConfig &configuration)
{
    if (configuration.pendingSlots == 0 || configuration.pendingSlots > 1048576 ||
        configuration.maxBatch < 1 || configuration.maxBatch > 2048)
        throw std::invalid_argument("Invalid QueryCache pending capacity/batch");

    // A completion is consumed before its continuation is enqueued.
    return static_cast<std::size_t>(
        Add(Add(Multiply(ExecutionSlots(configuration), configuration.maxBatch),
                configuration.promotionBackgroundJobs),
            configuration.promotionBackgroundJobs));
}

// Validates config and links, creates the promotion budget, starts the workers and dispatcher.
Service::Impl::Impl(ServiceConfig configuration, std::unique_ptr<IGpuResident> backend,
                              ServiceLinks serviceLinks)
    : config(configuration), links(std::move(serviceLinks)), gpu(std::move(backend)),
      jobs(QueueCapacity(configuration)), backgroundJobs(QueueCapacity(configuration)),
      cpuCompletions(QueueCapacity(configuration))
{
    // Phase 1: reject an invalid configuration or a missing link (worker and slot counts were
    // checked by ExecutionSlots() above). Promotion is always on.
    if (config.cpuSearchMaxActive < 1 || !config.cpuPipelineStats || config.maxK < 1 || config.maxK > 4096 ||
        config.maxHeadCapacity < config.maxK || config.maxRanges == 0 ||
        config.maxUniqueCandidates < static_cast<std::size_t>(config.maxK) ||
        config.promotionPreparedCapacity == 0 || config.promotionPreparedCapacity > 4096 ||
        config.promotionWindowRows == 0 || config.promotionWindowRows > 4096 ||
        config.promotionQueueCapacity > 65536 || config.promotionTTLMS == 0 ||
        config.promotionBackgroundBurst == 0 || !links.cpu || !links.control ||
        config.deviceRouteMinHeads < 1 || !links.demandChannel ||
        !gpu || config.maxPromotionJobs == 0 || config.promotionBackgroundJobs == 0 ||
        config.promotionBytes == 0)
        throw std::invalid_argument("Invalid QueryCache service policy or links");

    // Lookup counters are updated without a null check.
    if (!config.observation)
        throw std::invalid_argument("QueryCache service: observation collector required");

    // Phase 2: promotion budget. Window rows, capture jobs (<= CPU search slots) and background
    // jobs (<= capture jobs); every preparation takes one credit of each.
    const std::uint64_t windowRows = (std::min)(config.promotionWindowRows, config.promotionPreparedCapacity);
    const std::uint64_t cpuSearchSlots = Multiply(config.cpuWorkers, config.cpuSearchMaxActive);
    const std::size_t captureJobs =
        (std::min)(windowRows, (std::min)(config.maxPromotionJobs, std::size_t(cpuSearchSlots)));

    promotionBudget = std::make_unique<PromotionBudget>(PromotionBudgetConfig{
        windowRows, captureJobs, (std::min)(captureJobs, config.promotionBackgroundJobs), config.promotionBytes});

    // Phase 3: pre-reserve dispatcher containers.
    active.reserve(StateCapacity(config));
    gpuGroups.reserve(config.gpuSlots);
    recencyScratch.reserve(Multiply(config.maxBatch, config.topM));
    workers.reserve(config.cpuWorkers);

    // Phase 4: start threads; roll back started workers if one cannot be created.
    try
    {
        for (int worker = 0; worker < config.cpuWorkers; ++worker)
        {
            // Thread names for ps/top (15-character Linux limit).
            workers.emplace_back([this, worker] {
                Helper::SetCurrentThreadName("qc-worker", worker);
                Worker();
            });
        }

        // The reclaimer destroys retired batches handed over by the dispatcher.
        reclaimer = std::thread([this] {
            Helper::SetCurrentThreadName("qc-reclaim");
            Reclaim();
        });

        dispatcher = std::thread([this] {
            Helper::SetCurrentThreadName("qc-dispatch");
            Dispatch();
        });
    }
    catch (...)
    {
        workersStop.store(true);
        workerWake.notify_all();
        for (auto &worker : workers)
            worker.join();
        StopReclaimer();
        throw;
    }

    SPTAGLIB_LOG(Helper::LogLevel::LL_Info,
                 "QueryCache service initialized workers=%d max_batch=%d max_K=%d "
                 "pending_capacity=%llu unlimited=%d execution_slots=%llu\n",
                 config.cpuWorkers, config.maxBatch, config.maxK,
                 static_cast<unsigned long long>(config.pendingSlots),
                 config.unlimitedPendingQueue ? 1 : 0,
                 static_cast<unsigned long long>(ExecutionSlots(config)));
}

// Idempotent shutdown, never from a service thread. Joins the dispatcher (which drains all work
// and collects the drain proofs); ownership is retained if any proof is missing.
PostingShutdownReport Service::Impl::Stop()
{
    if (activeQueryCacheWorker == this)
        throw std::logic_error("QueryCache worker cannot drain its own service");

    std::lock_guard<std::mutex> serial(stopMutex);
    if (stopped)
        return shutdown;

    // Phase 1: close admission and wait for in-flight producers.
    {
        CloseAdmission();
        std::unique_lock<std::mutex> lock(publisherWaitMutex);
        publishersDone.wait(
            lock, [&] { return (publisherGate.load(std::memory_order_acquire) & ~admissionClosed) == 0; });
    }

    // Phase 2: ask the dispatcher to drain and join all threads.
    stopRequested.store(true, std::memory_order_release);
    dispatchWake.notify_one();
    dispatcher.join();
    for (auto &worker : workers)
        worker.join();

    // Destroy retired batches before the report so none outlives the owners it pins.
    StopReclaimer();

    // Phase 3: fill the shutdown report from the drain proofs.
    shutdown.admissionStopped = true;
    shutdown.cpuDrained = true;
    shutdown.ioDrained = ioProof;
    shutdown.computeDrainProven = gpuProof;
    shutdown.uploadDrainProven = gpuProof && controlProof;
    shutdown.ownershipRetained = !gpuProof || !ioProof || !controlProof;
    shutdown.restartRequired =
        PostingDeviceRestartRequired(config.device) || !gpuProof || !ioProof || !controlProof;
    shutdown.device = config.device;
    stopped = true;

    SPTAGLIB_LOG(Helper::LogLevel::LL_Info,
                 "QueryCache service drained accepted=%llu settled=%llu failed=%llu "
                 "fast=%llu demand=%llu gpu_proven=%d\n",
                 static_cast<unsigned long long>(accepted.load()), static_cast<unsigned long long>(settled.load()),
                 static_cast<unsigned long long>(failed.load()), static_cast<unsigned long long>(fastHits.load()),
                 static_cast<unsigned long long>(demandMisses.load()), gpuProof ? 1 : 0);

    if (config.captureStageTiming)
    {
        // Dispatcher time per section; sections nest, so sums are not additive. Plain counters
        // are final because the dispatcher was joined.
        std::ostringstream timing;
        for (std::size_t index = 0; index < dispatchTimers.size(); ++index)
        {
            const char *name = DispatchSectionName(static_cast<ServiceDispatchSection>(index));
            const std::uint64_t totalNs = dispatchTimers[index].ns;
            const std::uint64_t scopes = dispatchTimers[index].count;
            timing << (index ? " " : "") << "dispatch" << name << "Ns=" << totalNs << " dispatch"
                   << name << "Count=" << scopes;
        }

        timing << " dispatchRowsScanned=" << dispatchRowsScanned;
        SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "QueryCache optional stages %s\n", timing.str().c_str());
    }

    return shutdown;
}

// Reserves the quarantine slot first, so a failed drain can retain ownership instead of
// freeing buffers that native work may still use.
Service::Service(ServiceConfig config, std::unique_ptr<IGpuResident> gpu,
                                     ServiceLinks links)
{
    // The GPU backend reserves its own CUDA quarantine owner.
    if (!ReservePostingOwner(config.device, quarantine_))
        throw std::runtime_error("QueryCache service quarantine reservation unavailable");
    impl_ = std::make_unique<Impl>(std::move(config), std::move(gpu), std::move(links));
}

// Stops the service. Without an I/O or upload drain proof the Impl is leaked into the
// quarantine; failure to retain terminates the process.
Service::~Service()
{
    if (!impl_)
        return;
    const PostingShutdownReport report = impl_->Stop();
    if (!report.ioDrained || !report.uploadDrainProven)
    {
        if (!RetainPostingOwner(quarantine_, impl_.get()))
            std::terminate();
        impl_.release();
    }
}

// Public entry points forward to the implementation.
ServiceSubmission Service::TrySubmit(BatchRequest &request)
{
    return impl_->Submit(request);
}

bool Service::WaitForPendingSlot(std::shared_ptr<std::atomic<bool>> cancellation)
{
    return impl_->WaitForPendingSlot(cancellation);
}

PostingShutdownReport Service::StopAndDrain()
{
    return impl_->Stop();
}

void Service::SetSnapshotRestoreByteLimit(std::uint64_t bytes) noexcept
{
    impl_->SetPromotionByteLimit(bytes);
}

} // namespace RVECTOR
} // namespace SPTAG
