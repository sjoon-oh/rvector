// Control: statistics, diagnostic mirrors and Diagnostics().
#include "src/Core/RVector/Core/Control/ControlImpl.h"

namespace SPTAG
{
namespace RVECTOR
{

namespace
{

// Section: derived keys of the control line (computed values that ControlCounters.def cannot
// generate). Observation/ControlDerivedKeys.def documents each key below in the same order;
// keep both in sync. Every token starts with a space.

// Transaction keys: net eligible-row change, per-kind starts/commits, rows histogram.
void WriteDerivedTransactionKeys(std::ostream &output, const ControlStats &stats)
{
    output << " pending_eligible_net_change=" << stats.pendingEligibleNetChange;

    // The key carries the PublishKind value (0 removal, 3 replacement); arrays use its slot.
    for (const PublishKind kind : {PublishKind::Removal, PublishKind::Replacement})
    {
        const unsigned number = static_cast<unsigned>(kind);
        const std::size_t slot = PublishKindSlot(kind);
        output << " transaction_kind_" << number << "_starts=" << stats.transactionStarts[slot]
               << " transaction_kind_" << number
               << "_commits=" << stats.transactionKindCommits[slot];
    }

    // Log2 histogram of started Demand Push batch rows, comma-separated.
    output << " transaction_row_histogram=";
    for (std::size_t bucket = 0; bucket < stats.transactionRowHistogram.size(); ++bucket)
        output << (bucket ? "," : "") << stats.transactionRowHistogram[bucket];
}

// Squared-radius distribution of the published active rows (zeros without an epoch).
// Reads only the epoch's host mirror; no CUDA transfer.
void WriteDerivedRadiusKeys(std::ostream &output, const GpuEpoch *epoch)
{
    std::vector<float> radii;
    std::size_t zero = 0;
    if (epoch)
        for (const auto &row : epoch->Input().rows)
            if (row.active)
            {
                radii.push_back(row.radiusSquared);
                zero += row.radiusSquared == 0;
            }

    std::sort(radii.begin(), radii.end());

    // The value at index (n - 1) * percent / 100 of the sorted radii (0 without a row).
    const auto percentile = [&](std::size_t percent) {
        return radii.empty() ? 0.0f : radii[(radii.size() - 1) * percent / 100];
    };

    // Local stream, so max_digits10 precision does not leak into the caller's stream.
    std::ostringstream radius;
    radius << std::setprecision(std::numeric_limits<float>::max_digits10)
           << " radius_snapshot_rows=" << radii.size() << " radius_zero_rows=" << zero
           << " radius_min=" << percentile(0) << " radius_p50=" << percentile(50)
           << " radius_p95=" << percentile(95)
           << " radius_max=" << percentile(100);
    output << radius.str();
}

} // namespace

// Copies the relaxed atomic mirrors; counters are read independently (no atomic cut).
ControlStats Control::Impl::Statistics() const noexcept
{
    ControlStats output;
#define LOAD_CONTROL(name) output.name = name.load(std::memory_order_relaxed)

    // Each COUNTER entry of ControlCounters.def is copied by name; FIELD entries come below.
#define QUERY_CACHE_CONTROL_COUNTER(field, key, unit, summary, description)                       \
    output.field = field.load(std::memory_order_relaxed);
#define QUERY_CACHE_CONTROL_FIELD(field, key, unit, summary, description) // Filled below.
#include "inc/Core/RVector/Core/Observation/ControlCounters.def"
#undef QUERY_CACHE_CONTROL_FIELD
#undef QUERY_CACHE_CONTROL_COUNTER

    // Counters outside the .def list.
    LOAD_CONTROL(pendingEligibleNetChange);

    // Per-kind (indexed by counter slot) and histogram arrays.
    for (std::size_t slot = 0; slot < transactionStarts.size(); ++slot)
    {
        output.transactionStarts[slot] = transactionStarts[slot].load(std::memory_order_relaxed);
        output.transactionKindCommits[slot] =
            transactionKindCommits[slot].load(std::memory_order_relaxed);
    }

    for (std::size_t bucket = 0; bucket < transactionRowHistogram.size(); ++bucket)
        output.transactionRowHistogram[bucket] =
            transactionRowHistogram[bucket].load(std::memory_order_relaxed);

    output.demandPushPublished = demandPushPublished.load(std::memory_order_acquire);

    // Published observation credit certifies the immutable view below.
    output.demandPushPublishedObservations = demandPushPublishedObservations.load(std::memory_order_acquire);

    // Outstanding work for drain observers: demand-push records plus the pending transaction.
    output.activeCommands = output.demandPushPending + output.pendingTransactions;
#undef LOAD_CONTROL
    return output;
}

// Section: diagnostic mirrors and population counters.
//
// Refreshes the residency mirrors (diagnostics only) if the epoch changed, `force` is set or
// old readers may have retired. A turn only requests a forced refresh, so it pays for at most
// one ownership scan; start-up and the final drain call it directly.
void Control::Impl::Mirror(bool force)
{
    // Every residency mutation creates a new epoch; detect it without an extra reader pin.
    const std::shared_ptr<const GpuEpoch> epoch = manager->CurrentEpoch();
    const std::uint64_t epochGeneration = epoch ? epoch->Input().epochGeneration : 0;
    const std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now();
    const bool changed = !diagnosticInitialized ||
                         epochGeneration != diagnosticSnapshotEpochGeneration.load(std::memory_order_relaxed);

    // Retired reader owners are rechecked after the idle interval set below (>= 50 ms).
    const bool retirementDue = diagnosticHasRetiredOwners && now >= nextRetirementRefresh;
    if (!force && !changed && !retirementDue)
    {
        diagnosticRefreshSkipped.fetch_add(1, std::memory_order_relaxed);
        return;
    }

    // Diagnostic only: Residency::Publish computes exact ownership for budget approval.
    const std::uint64_t started = QueryCacheSteadyNowNs();
    const ResidencyStats stats = manager->Stats();

    activeRows.store(stats.activeRows, std::memory_order_relaxed);
    liveSegmentBytes.store(stats.liveSegmentBytes, std::memory_order_relaxed);
    liveMetadataBytes.store(stats.liveMetadataBytes, std::memory_order_relaxed);
    retiredBytes.store(stats.retiredBytes, std::memory_order_relaxed);
    residentDirectoryHostBytes.store(stats.residentDirectoryHostBytes, std::memory_order_relaxed);
    residentExternalPins.store(stats.residentExternalPins, std::memory_order_relaxed);

    // Old readers can finish without a mutation: recheck them at low frequency until reclaimed.
    diagnosticHasRetiredOwners = stats.retiredBytes != 0 || stats.liveEpochs > (epoch ? 1U : 0U);
    diagnosticInitialized = true;

    // The idle interval starts after accounting and is 19x the refresh cost (>= 50 ms), so
    // diagnostics use at most about 5% of the Control thread.
    const std::chrono::nanoseconds refreshCost =
        std::chrono::nanoseconds(static_cast<std::int64_t>(QueryCacheSteadyNowNs() - started));
    nextRetirementRefresh =
        std::chrono::steady_clock::now() + std::max(std::chrono::nanoseconds(std::chrono::milliseconds(50)),
                                                    refreshCost * kDiagnosticRefreshCostMultiple);

    diagnosticSnapshotEpochGeneration.store(epochGeneration, std::memory_order_relaxed);
    diagnosticSnapshotSteadyNs.store(QueryCacheSteadyNowNs(), std::memory_order_relaxed);
    diagnosticRefreshCount.fetch_add(1, std::memory_order_release);
}

// End of a Control turn: one mirror refresh, forced if the turn requested it.
void Control::Impl::FlushDiagnosticMirrors() noexcept
{
    const bool force = std::exchange(diagnosticRefreshRequested, false);
    try
    {
        Mirror(force);
    }
    catch (...)
    {
        BackendFailed();
    }
}

// All statistics as one key=value line: generated tokens (ControlCounters.def order), then the
// derived keys (ControlDerivedKeys.def). Reads only host mirrors; no CUDA transfer.
std::string Control::Diagnostics() const
{
    const ControlStats stats = Stats();

    // Immutable host mirror: no CUDA transfer, lock or policy side effect.
    const std::shared_ptr<const GpuEpoch> epoch = m_impl->DiagnosticEpoch();
    std::ostringstream output;

    // One " key=value" token per entry; an empty key (sizeof 1) is dropped at compile time.
#define QUERY_CACHE_CONTROL_WRITE_TOKEN(field, key)                                               \
    if constexpr (sizeof(key) > 1)                                                                \
        output << " " key "=" << stats.field;
#define QUERY_CACHE_CONTROL_COUNTER(field, key, unit, summary, description)                       \
    QUERY_CACHE_CONTROL_WRITE_TOKEN(field, key)
#define QUERY_CACHE_CONTROL_FIELD(field, key, unit, summary, description)                         \
    QUERY_CACHE_CONTROL_WRITE_TOKEN(field, key)
#include "inc/Core/RVector/Core/Observation/ControlCounters.def"
#undef QUERY_CACHE_CONTROL_FIELD
#undef QUERY_CACHE_CONTROL_COUNTER
#undef QUERY_CACHE_CONTROL_WRITE_TOKEN

    // Keys computed from arrays or several fields, or from fields of another type.
    WriteDerivedTransactionKeys(output, stats);
    WriteDerivedRadiusKeys(output, epoch.get());
    return output.str();
}

} // namespace RVECTOR
} // namespace SPTAG
