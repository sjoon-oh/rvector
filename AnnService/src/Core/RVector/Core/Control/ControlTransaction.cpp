// Control: the in-flight transaction state machine (start, advance, finish, fail).
#include "src/Core/RVector/Core/Control/ControlImpl.h"

namespace SPTAG
{
namespace RVECTOR
{

// Projects pendingEligibleNetChange: rows eligible after the pending transaction minus the
// current eligible count. Recomputed only when populationDirty.
void Control::Impl::UpdatePendingPopulation()
{
    if (!pendingTransaction || !pendingTransaction->populationDirty)
        return;

    control_detail::GpuTransaction &pending = *pendingTransaction;

    // Generations this transaction creates; other unpublished rows are not projected eligible.
    std::unordered_set<std::uint64_t> newRows;
    if (pending.kind == GpuTransaction::Kind::DemandReplacement ||
        pending.kind == GpuTransaction::Kind::SnapshotRestore)
        for (const auto &result : manager->PendingResults())
            newRows.insert(result.rowGeneration);

    // Published rows stay eligible; rows this transaction creates are eligible on arrival.
    std::int64_t projected = 0;
    for (const std::uint64_t generation : manager->PendingRowGenerations())
        projected += eligibleGenerations.count(generation) != 0 || newRows.count(generation) != 0;

    pendingEligibleNetChange.store(projected - std::int64_t(eligibleGenerations.size()), std::memory_order_relaxed);
    pending.populationDirty = false;
}

// Installs `pending` as the in-flight transaction and records its start statistics.
void Control::Impl::StartPending(GpuTransaction pending)
{
    pendingTransaction = std::move(pending);

    // Content rows of a Demand batch; removals have none.
    const std::size_t contentRows = pendingTransaction->demandInputs.size();
    if (contentRows)
    {
        // Log2 buckets count actual content starts, never failed planning attempts.
        std::size_t bucket = 0;
        for (std::size_t rows = contentRows;
             rows > 1 && bucket + 1 < transactionRowHistogram.size(); rows >>= 1)
            ++bucket;
        ++transactionRowHistogram[bucket];
    }

    pendingTransactions.store(1, std::memory_order_relaxed);
    UpdatePendingPopulation();
}

// Ends the in-flight transaction: Publishing records return to Queued (Settled ones stay).
void Control::Impl::ClearPending() noexcept
{
    if (pendingTransaction->demand)
        pendingTransaction->demand->EndPublishing();
    for (const auto &record : pendingTransaction->demandMembers)
        record->EndPublishing();

    pendingTransaction.reset();
    pendingTransactions.store(0, std::memory_order_relaxed);
    pendingEligibleNetChange.store(0, std::memory_order_relaxed);
}

// Failure path: aborts the manager transaction, settles its records as failed; caller logs.
void Control::Impl::FailPending() noexcept
{
    if (!pendingTransaction)
        return;

    ++transactionAborts;
    try
    {
        manager->AbortPending();
    }
    catch (...)
    {
    }

    // A restore group ends as failed (allocating its reason must not escape this noexcept path).
    if (pendingTransaction->kind == GpuTransaction::Kind::SnapshotRestore)
    {
        try
        {
            EndSnapshotTransaction(0, 0, "restore transaction failed");
        }
        catch (...)
        {
        }
    }

    if (pendingTransaction->demand)
        SettleDemand(pendingTransaction->demand, true);
    for (const auto &record : pendingTransaction->demandMembers)
        SettleDemand(record, true);

    ClearPending();
}

// Abort step: nothing publishable. Aborts, turns a replacement's placement failure into an
// eviction request and settles every demand record as failed.
void Control::Impl::AbortTransaction(
    const std::vector<ResidencyResult> &results)
{
    if (std::any_of(results.begin(), results.end(), [](const ResidencyResult &result) {
            return result.status == ResidencyStatus::BackendFailure;
        }))
        BackendFailed();

    if (pendingTransaction->kind == GpuTransaction::Kind::SnapshotRestore)
        EndSnapshotTransaction(0, results.size(),
                               results.empty() ? std::string("restore transaction aborted")
                                               : "restore transaction aborted: " +
                                                     results.front().reason);
    manager->AbortPending();

    // A replacement with no arena place requests an LRU eviction of as many rows.
    if (pendingTransaction->kind == GpuTransaction::Kind::DemandReplacement)
        RecordPlacementEvictionRequest(results);

    if (pendingTransaction->demand)
        SettleDemand(pendingTransaction->demand, true);
    for (const auto &record : pendingTransaction->demandMembers)
        SettleDemand(record, true);

    ++transactionAborts;
    ClearPending();
}

// View step before the private commit: prepares the host view of `candidate` and counts the
// eligible rows the commit removes. The caller keeps both alive until the commit ends.
void Control::Impl::PrepareTransactionView(const std::shared_ptr<const GpuEpoch> &candidate,
                                           std::optional<PreparedView> &preparedView)
{
    if (candidate)
        preparedView = PrepareView(candidate);

    if (preparedView)
    {
        // Count removed eligible rows (LRU for replacements, explicit otherwise).
        for (const auto generation : eligibleGenerations)
            if (!preparedView->liveGenerations.count(generation))
            {
                if (pendingTransaction->kind == GpuTransaction::Kind::DemandReplacement)
                    ++eligibleLruRowsRemoved;
                else
                    ++eligibleExplicitRowsRemoved;
            }
    }
}

// Settlement step after the residency commit: per-kind bookkeeping. Returns the demand records
// the commit published (0 for other kinds).
std::uint64_t Control::Impl::SettleCommitted(
    const std::vector<ResidencyResult> &committed)
{
    std::uint64_t publishedDemandObservations = 0;

    if (pendingTransaction->kind == GpuTransaction::Kind::DemandReplacement)
    {
        ++demandPushBatchTransactions;

        std::set<std::size_t> settledMembers;
        std::size_t inputs = 0;
        std::size_t edges = 0;
        for (std::size_t position = 0; position < committed.size(); ++position)
        {
            if (committed[position].status != ResidencyStatus::Published)
                continue;

            ++inputs;
            const GpuTransaction::DemandInput &input =
                pendingTransaction->demandInputs.at(position);
            edges += input.edges;
            for (const auto member : input.members)
                settledMembers.insert(member);
        }

        demandPushBatchInputs.fetch_add(inputs);
        publishedDemandObservations = settledMembers.size();
        demandPushCommittedEdges.fetch_add(edges);
        demandPushNewRepresentatives.fetch_add(inputs);

        for (const auto member : settledMembers)
        {
            // Record intake -> commit latency before settlement returns the capacity unit.
            RecordCandidateLatency(*pendingTransaction->demandMembers.at(member));
            SettleDemand(pendingTransaction->demandMembers.at(member));
        }
    }
    else if (pendingTransaction->kind == GpuTransaction::Kind::SnapshotRestore)
    {
        // The restore group ends here; it is all or nothing.
        const auto isPublished = [](const ResidencyResult &result) {
            return result.status == ResidencyStatus::Published;
        };

        const std::size_t published =
            std::size_t(std::count_if(committed.begin(), committed.end(), isPublished));
        EndSnapshotTransaction(published, committed.size(),
                               published == committed.size()
                                   ? std::string()
                                   : "not every restored row was published");
    }
    else if (pendingTransaction->kind == GpuTransaction::Kind::DemandEviction)
    {
        // Placement and arena-space (DemandHasSpace) evictions are counted apart.
        if (pendingTransaction->placementEviction)
        {
            ++placementEvictionCommits;
            placementEvictedRows.fetch_add(pendingTransaction->demandVictims);
        }
        else
        {
            ++demandEvictionCommits;
            demandPushEvictedRows.fetch_add(pendingTransaction->demandVictims);
        }
    }

    return publishedDemandObservations;
}

// Install step: installs the prepared view (or clears it when no epoch remains), then exposes
// the demand receipt counters.
void Control::Impl::InstallTransactionView(std::optional<PreparedView> &preparedView,
                                           std::uint64_t publishedDemandObservations)
{
    if (preparedView)
        InstallView(std::move(*preparedView));
    else
    {
        std::atomic_store_explicit(&published, std::shared_ptr<const PublishedView>{},
                                   std::memory_order_release);
        ClearServingPopulation();
    }

    // Receipts only after the view is installed, so READY settlement never looks like
    // visible new rows.
    if (pendingTransaction->kind == GpuTransaction::Kind::DemandReplacement)
    {
        demandPushPublished.fetch_add(1, std::memory_order_release);
    }

    if (publishedDemandObservations)
        demandPushPublishedObservations.fetch_add(publishedDemandObservations, std::memory_order_release);
}

// Statistics step: new replacement rows, and commits per PublishKind counter slot.
void Control::Impl::RecordTransactionCommit(
    const std::vector<ResidencyResult> &committed)
{
    if (pendingTransaction->kind == GpuTransaction::Kind::DemandReplacement)
    {
        demandNewRowsCommitted.fetch_add(std::count_if(committed.begin(), committed.end(), [](const auto &result) {
            return result.status == ResidencyStatus::Published;
        }));
    }

    ++transactionKindCommits[PublishKindSlot(PublishKindOf(pendingTransaction->kind))];

    // Diagnostic mirrors refresh at the end of the turn.
}

// State machine step, once per Control turn: polls the in-flight transaction; when finished,
// aborts it, waits for a Demand replan, or commits it and installs the new PublishedView.
void Control::Impl::AdvanceTransaction()
{
    // Phase 1: poll the pending transaction without blocking.
    if (!pendingTransaction)
        return;

    UpdatePendingPopulation();
    
    // Not finished: poll next turn. A restore (searches gated) uses the restore pace; others
    // keep Residency's default pace so Control turns stay short.
    const bool restorePace = pendingTransaction->kind == GpuTransaction::Kind::SnapshotRestore;
    const bool finished =
        restorePace ? manager->AdvancePending(control_detail::kSnapshotRestoreAdvanceSegments,
                                              control_detail::kSnapshotRestoreSubmissionBytes)
                    : manager->AdvancePending();
    if (!finished)
        return;

    // Phase 2: classify the results of the finished device work.
    const std::vector<ResidencyResult> results = manager->PendingResults();
    const bool anyReady = std::any_of(results.begin(), results.end(), [](const ResidencyResult &result) {
        return result.status == ResidencyStatus::Published;
    });

    // Nothing publishable: abort and clear.
    if (!anyReady)
    {
        AbortTransaction(results);
        return;
    }

    // Phase 3: demand transactions are revalidated; when invalid, wait for the replan.
    if (pendingTransaction->kind == GpuTransaction::Kind::DemandReplacement &&
        !ValidateDemandTransaction())
        return;

    // Phase 4: prepare the host view; all allocation precedes the private manager commit.
    const std::shared_ptr<const GpuEpoch> candidate = manager->CandidateEpoch();
    std::optional<PreparedView> preparedView;
    PrepareTransactionView(candidate, preparedView);

    // Phase 5: commit the private device transaction (single residency call).
    const std::vector<ResidencyResult> committed = manager->CommitPending();

    // Phase 6: per-kind bookkeeping (demand records, restore groups, eviction counters).
    const std::uint64_t publishedDemandObservations = SettleCommitted(committed);

    // Phase 7: install the new host view, or clear it when no epoch remains.
    InstallTransactionView(preparedView, publishedDemandObservations);

    // Phase 8: statistics.
    RecordTransactionCommit(committed);

    // `demand` is set only by an arena-space DemandEviction, whose record waits for the freed
    // space; content batches settled their members in phase 6.
    ClearPending();
}

} // namespace RVECTOR
} // namespace SPTAG
