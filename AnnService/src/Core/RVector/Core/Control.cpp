// Control lifecycle, the control worker Run() loop and the public facade.
// One control writer publishes immutable epochs for independent serving readers.
#include "src/Core/RVector/Core/Control/ControlImpl.h"
#include "inc/Core/RVector/Core/Observation/StageTimer.h"
#include "inc/Helper/ThreadName.h"

namespace SPTAG
{
namespace RVECTOR
{
namespace
{
// Steps of one control turn in loop order; index the per-turn controlStep*Ns times.
enum ControlStep : std::size_t
{
    kStepRetire,       // RetireDemandPreparations
    kStepAdvance,      // AdvanceTransaction or FailPending
    kStepDemand,       // AdvanceDemandRecords
    kStepSchedule,     // StartNextTransaction
    kStepMirror,       // FlushDiagnosticMirrors
    kControlSteps
};
} // namespace

// Validates the config, starts the Control thread and blocks until it has initialized
// (a worker failure is rethrown here).
Control::Impl::Impl(ControlConfig options)
    : config(Validate(std::move(options)))
{
    // Residency uploads and builds epochs only through these async hooks (no sync fallback).
    if (!config.residency.beginOwnedUpload || !config.residency.beginEpochFactory)
        throw std::invalid_argument("QueryCache control requires upload and epoch factories");

    // Start the Control thread and wait for its initialization report.
    std::future<void> ready = initialized.get_future();
    worker = std::thread([this] {
        // Thread name for ps/top: the single residency/control writer.
        Helper::SetCurrentThreadName("qc-control");
        Run();
    });

    try
    {
        ready.get();
    }
    catch (...)
    {
        worker.join();
        throw;
    }
}

// Producer admission: false once closed; otherwise counts the caller in the gate's low bits
// (released by ProducerGuard).
bool Control::Impl::Enter() noexcept
{
    // High bit closes admission; shutdown waits for the producers counted in the low bits.
    std::uint64_t current = gate.load(std::memory_order_acquire);
    for (;;)
    {
        if (current & closedBit)
            return false;
        if (gate.compare_exchange_weak(current, current + 1, std::memory_order_acq_rel))
            return true;
    }
}

// Stops admission and joins the Control thread (idempotent). False when called on the Control
// thread or when Control has failed.
bool Control::Impl::StopAndDrain() noexcept
{
    std::lock_guard<std::mutex> lock(drainMutex);
    Stop();
    if (worker.joinable())
    {
        if (worker.get_id() == std::this_thread::get_id())
            return false;
        worker.join();
    }

    return !failed.load(std::memory_order_acquire);
}

// Drops the serving generations and zeroes every derived population counter and gauge.
void Control::Impl::ClearServingPopulation() noexcept
{
    eligibleGenerations.clear();
    committedResidentRows.store(0, std::memory_order_relaxed);
    servingEligibleRows.store(0, std::memory_order_relaxed);
}

// Adds one turn's timing; `steps` holds kControlSteps entries in ControlStep order.
// Control is the only writer; readers see relaxed values (diagnostics only).
void Control::Impl::RecordTurnTiming(const std::uint64_t *steps, std::uint64_t busy) noexcept
{
    controlTurns.fetch_add(1, std::memory_order_relaxed);
    controlTurnBusyNs.fetch_add(busy, std::memory_order_relaxed);

    controlStepRetireNs.fetch_add(steps[kStepRetire], std::memory_order_relaxed);
    controlStepAdvanceNs.fetch_add(steps[kStepAdvance], std::memory_order_relaxed);
    controlStepDemandNs.fetch_add(steps[kStepDemand], std::memory_order_relaxed);
    controlStepScheduleNs.fetch_add(steps[kStepSchedule], std::memory_order_relaxed);
    controlStepMirrorNs.fetch_add(steps[kStepMirror], std::memory_order_relaxed);
}

// Control thread main loop. Phase 1 initializes and reports to the constructor; phase 2 runs
// turns until admission is closed and all work has drained; phase 3 withdraws the view and
// resets residency.
void Control::Impl::Run() noexcept
{
    try
    {
        // Residency construction, CUDA uploads, mutation and stats reads stay on this thread.
        manager = std::make_unique<Residency>(config.residency);

        // At most one generation per cache row; reserved so commits never rehash.
        eligibleGenerations.reserve(config.residency.maxRows);

        // Default job bound: queued plus candidate records (each may own a preparation job);
        // an explicit demandPreparedJobLimit replaces it.
        demandJobLimit = Add(config.demandPushQueueCapacity, config.demandPushCandidateCapacity);
        if (config.demandPreparedJobLimit)
            demandJobLimit = config.demandPreparedJobLimit;
        demandPushPreparedJobLimit.store(demandJobLimit, std::memory_order_relaxed);

        Mirror(true);
        initialized.set_value();
    }
    catch (...)
    {
        failed.store(true);
        initialized.set_exception(std::current_exception());
        return;
    }

    // Log the resolved configuration once.
    SPTAGLIB_LOG(Helper::LogLevel::LL_Info,
                 "QueryCache control worker=1 radius_squared=%g "
                 "radius_policy=%s fixed_radius_active=%d\n",
                 config.fixedRadiusSquared, QueryCacheRadiusPolicyName(config.radiusPolicy),
                 config.radiusPolicy == RadiusPolicy::Fixed);
    SPTAGLIB_LOG(Helper::LogLevel::LL_Info,
                 "QueryCache snapshot restore group rows=%zu demand_prepared_job_limit=%llu "
                 "demand_ready_releases_window=1\n",
                 config.snapshotRestoreGroupRows, static_cast<unsigned long long>(demandJobLimit));
    SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "QueryCache publication rows=%zu\n",
                 config.publishRows);

    // Phase 2: safety step, then scheduling; an exception fails Control but the loop runs on
    // until drain.
    for (;;)
    {
        // lap(step) charges the time since the last boundary `mark` to that step.
        std::uint64_t steps[kControlSteps] = {};
        const std::uint64_t turnStart = QueryCacheSteadyNowNs();
        std::uint64_t mark = turnStart;
        const auto lap = [&mark, &steps](ControlStep step) noexcept {
            const std::uint64_t now = QueryCacheSteadyNowNs();
            steps[step] += now - mark;
            mark = now;
        };

        try
        {
            // Queued Control tasks (snapshot export, restore finish) run before this turn changes
            // anything; their time counts as the retire step.
            RunControlTasks(false);

            // Retire settled preparations first so bounded preparation credit frees promptly.
            RetireDemandPreparations();
            lap(kStepRetire);

            // Poll the pending transaction, or abort it after a failure.
            if (failed.load(std::memory_order_acquire))
                FailPending();
            else
                AdvanceTransaction();
            lap(kStepAdvance);

            // Neither native I/O nor an upload wait blocks another record.
            AdvanceDemandRecords();

            // A snapshot restore group (no searches meanwhile) advances one step; its time
            // counts as the demand step.
            AdvanceSnapshotGroup();
            lap(kStepDemand);
        }
        catch (const std::exception &error)
        {
            BackendFailed();
            SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "QueryCache control safety update failed: %s\n", error.what());
        }
        catch (...)
        {
            BackendFailed();
            SPTAGLIB_LOG(Helper::LogLevel::LL_Error,
                         "QueryCache control safety update failed: unknown exception\n");
        }

        try
        {
            StartNextTransaction();
        }
        catch (const std::exception &error)
        {
            BackendFailed();
            FailPending();
            SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "QueryCache scheduling failed: %s\n", error.what());
        }

        // After an exception, skipped safety laps are charged to the scheduling step.
        lap(kStepSchedule);

        // Refresh the diagnostic mirrors once per turn.
        FlushDiagnosticMirrors();
        lap(kStepMirror);

        // The busy part of the turn ends at the last lap.
        RecordTurnTiming(steps, mark - turnStart);

        // Exit only when admission is closed and no producer, transaction, record, job,
        // candidate or restore group remains.
        const std::uint64_t admission = gate.load(std::memory_order_acquire);
        if ((admission & closedBit) && !(admission & ~closedBit) && !pendingTransaction &&
            !manager->HasPending() && demandRecords.empty() && demandJobs.empty() &&
            candidateOutstanding.load(std::memory_order_acquire) == 0 && !snapshotGroup)
            break;

        // Bounded wait, so completions that do not wake Control are still noticed: 1 ms when
        // serving, 100 us in restore mode. wakeMutex protects sleeping only.
        const std::chrono::microseconds turnWait =
            snapshotGroup ? control_detail::kSnapshotRestoreTurnWait
                          : std::chrono::microseconds(1000);
        const std::uint64_t waitStart = QueryCacheSteadyNowNs();
        {
            std::unique_lock<std::mutex> lock(wakeMutex);
            wake.wait_for(lock, turnWait);
        }

        controlTurnWaitNs.fetch_add(QueryCacheSteadyNowNs() - waitStart, std::memory_order_relaxed);
    }

    // Fail queued Control tasks and refuse new ones; release any restore caller anyway.
    RunControlTasks(true);
    FinishSnapshotGroup(true);

    // Phase 3: drained. Withdraw the published view, reset residency and clear the population.
    std::atomic_store_explicit(&published, std::shared_ptr<const PublishedView>{},
                               std::memory_order_release);
    try
    {
        manager->Reset(true);

        // No generation survives a drain; old GPU readers may still own segments.
        ClearServingPopulation();

        // Force the final residency snapshot instead of leaving throttled stale bytes.
        Mirror(true);
    }
    catch (...)
    {
        BackendFailed();
        SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "QueryCache control final residency drain failed\n");
    }

    manager.reset();
    SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "QueryCache control accepted work drained\n");
}

// Public facade: thin forwarding wrappers over Impl.
Control::Control(ControlConfig config)
    : m_impl(std::make_unique<Impl>(std::move(config)))
{
}

Control::~Control() = default;

// IControlSide, called by the Service dispatcher.

// The currently published epoch (null when none is published).
std::shared_ptr<const GpuEpoch> Control::CurrentEpoch() noexcept
{
    return m_impl->Peek();
}

// Admission view (epoch and revision) built in one step; a null epoch means CPU bypass.
ControlAdmissionView Control::FreezeAdmission(std::uint64_t nonce) noexcept
{
    return m_impl->Admission(nonce);
}

// Demand Push is always on, so candidates always go to Control.
ControlCandidateAdmission Control::OfferPromotionCandidate(
    std::shared_ptr<const ServiceRowQuery> rowQuery,
    std::shared_ptr<const PostingSearchData> searchData, std::uint64_t nonce)
{
    return m_impl->QueueCandidate(std::move(rowQuery), std::move(searchData), nonce);
}

void Control::StopAdmission() noexcept
{
    m_impl->Stop();
}

bool Control::StopAndDrain() noexcept
{
    return m_impl->StopAndDrain();
}

ControlStats Control::Stats() const noexcept
{
    return m_impl->Statistics();
}

// An unproven drain must not look like a clean shutdown.
void Control::Drain()
{
    if (!StopAndDrain())
    {
        throw std::runtime_error("QueryCache control physical drain unproven");
    }
}

} // namespace RVECTOR
} // namespace SPTAG
