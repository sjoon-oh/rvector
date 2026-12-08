// Control: transaction scheduling and view publication.
#include "src/Core/RVector/Core/Control/ControlImpl.h"

namespace SPTAG
{
namespace RVECTOR
{

// Builds the next PublishedView from `epoch`; mutates no Control state.
PreparedView Control::Impl::PrepareView(std::shared_ptr<const GpuEpoch> epoch)
{
    if (admissionRevision == (std::numeric_limits<std::uint64_t>::max)())
        throw std::overflow_error("QueryCache view revision overflow");

    // Phase 1: view skeleton (epoch, revision).
    PreparedView prepared;
    prepared.view = std::make_shared<PublishedView>();
    prepared.view->epoch = std::move(epoch);
    prepared.view->revision = admissionRevision + 1;

    const GpuEpochInput &input = prepared.view->epoch->Input();
    const std::vector<GpuCacheRow> &rows = input.rows;
    prepared.liveGenerations.reserve(rows.size());

    // Phase 2: collect the active rows.
    for (const GpuCacheRow &row : rows)
    {
        if (!row.active)
            continue;
        prepared.liveGenerations.insert(row.generation);
        prepared.view->hasRows = true;
    }

    return prepared;
}

// Recomputes the eligible generations and the resident/eligible gauges (both count active rows).
void Control::Impl::RefreshServingPopulation(const PublishedView &view)
{
    eligibleGenerations.clear();
    for (const GpuCacheRow &row : view.epoch->Input().rows)
    {
        if (row.active)
            eligibleGenerations.insert(row.generation);
    }

    committedResidentRows.store(eligibleGenerations.size(), std::memory_order_relaxed);
    servingEligibleRows.store(eligibleGenerations.size(), std::memory_order_relaxed);
}

// Most rows the next content transaction may add (publishRows, within the cache rows).
std::size_t Control::Impl::TransactionRowLimit()
{
    return config.publishRows;
}

// Commits a PreparedView after the residency commit: counters, then one release store.
void Control::Impl::InstallView(PreparedView prepared)
{
    RefreshServingPopulation(*prepared.view);
    if (pendingTransaction)
        pendingTransaction->populationDirty = true;

    admissionRevision = prepared.view->revision;
    std::shared_ptr<const PublishedView> immutable = std::move(prepared.view);
    std::atomic_store_explicit(&published, std::move(immutable), std::memory_order_release);
}

// One scheduling turn (no pending transaction): a requested placement eviction first, else the
// kinds in publishOrder until one starts a transaction.
void Control::Impl::StartNextTransaction()
{
    // A snapshot restore group owns the transaction slot until it ends.
    if (pendingTransaction || snapshotGroup)
        return;

    // A placement eviction goes first (the next batch needs its space); it counts as a removal.
    if (TryPlacementEviction())
    {
        const PublishKind actual = PublishKindOf(pendingTransaction->kind);
        publishOrder.Started(actual);
        transactionStarts[PublishKindSlot(actual)].fetch_add(1);
        return;
    }

    // Try the kinds in alternating order; the first that starts a transaction wins.
    StageTimer planTimer(config.observation, &ObservationCollector::refillPlanningNs,
                                   &ObservationCollector::refillPlanningCount);
    const std::size_t targetRows = TransactionRowLimit();
    for (const auto kind : publishOrder.Order())
    {
        // The removal turn retries the arena-space evictions of waiting records.
        if (kind == PublishKind::Removal)
        {
            if (!(gate.load(std::memory_order_acquire) & closedBit) && !failed.load())
                RetryDemandSpaceEvictions();
        }
        else if (!(gate.load(std::memory_order_acquire) & closedBit) && !failed.load())
            BeginReadyDemandBatch(targetRows);
        if (pendingTransaction)
        {
            // Credit the kind that started; a Demand-space removal from BeginReadyDemandBatch
            // advances the removal turn, not the blocked content turn.
            const PublishKind actual = PublishKindOf(pendingTransaction->kind);
            publishOrder.Started(actual);
            transactionStarts[PublishKindSlot(actual)].fetch_add(1);
            break;
        }
    }
}

} // namespace RVECTOR
} // namespace SPTAG
