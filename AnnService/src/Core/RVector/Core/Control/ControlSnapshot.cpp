// Control: QueryCache snapshot: Control-thread task queue, row export, restore groups and the
// rollback of a failed restore. A restore group publishes saved rows as one SnapshotRestore
// transaction while the runtime holds its search gate (no Demand Push records).
#include "src/Core/RVector/Core/Control/ControlImpl.h"

#include <future>

namespace SPTAG
{
namespace RVECTOR
{

bool Control::Impl::RunOnControlThread(std::function<bool(std::string &)> task,
                                       std::string &reason)
{
    // The Control thread fulfils this promise, without running the task once the loop ended.
    auto outcome = std::make_shared<std::promise<std::pair<bool, std::string>>>();
    std::future<std::pair<bool, std::string>> done = outcome->get_future();
    {
        std::lock_guard<std::mutex> lock(controlTaskMutex);
        if (controlTasksClosed)
        {
            reason = "Control stopped";
            return false;
        }

        controlTasks.push_back([task = std::move(task), outcome](bool stopping) {
            std::pair<bool, std::string> result{false, "Control stopped"};
            if (!stopping)
            {
                // Exceptions of the task become its failure reason; the Control turn goes on.
                result.second.clear();
                try
                {
                    result.first = task(result.second);
                }
                catch (const std::exception &error)
                {
                    result = {false, error.what()};
                }
                catch (...)
                {
                    result = {false, "unknown exception"};
                }
            }

            outcome->set_value(std::move(result));
        });
    }

    // Wake Control so the task runs next turn, then block until it has run.
    wake.notify_all();
    std::pair<bool, std::string> result = done.get();

    reason = std::move(result.second);
    return result.first;
}

void Control::Impl::RunControlTasks(bool stopping) noexcept
{
    // Run the tasks outside the mutex; stopping closes the queue for good.
    std::deque<std::function<void(bool)>> tasks;
    {
        std::lock_guard<std::mutex> lock(controlTaskMutex);
        if (stopping)
            controlTasksClosed = true;
        tasks.swap(controlTasks);
    }

    for (auto &task : tasks)
    {
        // Only fulfilling the promise can throw here; nothing is left to report then.
        try
        {
            task(stopping);
        }
        catch (...)
        {
        }
    }
}

bool Control::Impl::ExportSnapshotRowsNow(std::vector<ControlSnapshotRow> &rows,
                                          std::string &reason)
{
    // Phase 1: refuse while in-flight work can change the rows; the runtime retries later.
    if (failed.load(std::memory_order_acquire))
        reason = "Control failed";
    else if (pendingTransaction || manager->HasPending())
        reason = "a residency transaction is pending";
    else if (snapshotGroup)
        reason = "a snapshot restore group is running";
    else if (!demandRecords.empty())
        reason = "Demand Push records are queued";
    else if (candidateOutstanding.load(std::memory_order_acquire) != 0)
        reason = "promotion candidates are queued";
    if (!reason.empty())
        return false;

    // Phase 2: committed rows in LRU order; a never-published row (not expected) is skipped.
    std::vector<ControlSnapshotRow> exported;
    for (auto &row : manager->ExportRows())
    {
        if (!eligibleGenerations.count(row.generation))
            continue;
        ControlSnapshotRow entry;
        entry.row = std::move(row);
        exported.push_back(std::move(entry));
    }

    rows = std::move(exported);
    return true;
}

bool Control::Impl::InstallSnapshotGroup(SnapshotRestoreGroup group,
                                         std::shared_ptr<std::promise<SnapshotGroupOutcome>> done,
                                         std::string &reason)
{
    // Phase 1: one group at a time on an idle, open Control; rows <= the per-publication limit
    // that the GPU memory plan reserves for.
    const std::size_t rowLimit = (std::max)(config.publishRows, config.snapshotRestoreGroupRows);
    if ((gate.load(std::memory_order_acquire) & closedBit) || failed.load())
        reason = "Control stopped or failed";
    else if (snapshotGroup)
        reason = "another snapshot restore group is running";
    else if (pendingTransaction || manager->HasPending())
        reason = "a residency transaction is pending";
    else if (group.rows.empty() || group.rows.size() > rowLimit)
        reason = "a restore group needs 1.." + std::to_string(rowLimit) + " rows";
    else if (group.valueType != config.residency.valueType ||
             group.dimension != config.residency.dimension || !group.sourceOwner ||
             !group.rowQuery)
        reason = "the restore group does not match the cache";
    if (!reason.empty())
        return false;

    // Phase 2: one preparation ticket per planned read ticket (its query is never scored).
    auto state = std::make_unique<SnapshotGroupState>();
    state->tickets.reserve(group.tickets.size());
    for (const auto &planned : group.tickets)
    {
        auto ticket = std::make_shared<DemandPreparationTicket>();
        ticket->rowQuery = group.rowQuery;
        ticket->searchData = planned.searchData;
        ticket->wantedPostings = planned.postingIDs;
        state->tickets.push_back(std::move(ticket));
    }

    state->collected.assign(state->tickets.size(), false);
    state->report.rows = group.rows.size();
    state->report.tickets = group.tickets.size();
    state->group = std::move(group);
    state->done = std::move(done);

    snapshotGroup = std::move(state);
    return true;
}

void Control::Impl::AdvanceSnapshotGroup()
{
    if (!snapshotGroup)
        return;
    SnapshotGroupState &state = *snapshotGroup;

    // Stopping ends a group before its transaction starts; a started one ends via the
    // transaction state machine.
    const bool stopping =
        (gate.load(std::memory_order_acquire) & closedBit) != 0 || failed.load();
    if (!state.ended && stopping && !state.transactionStarted)
    {
        state.ended = true;
        state.failure = "Control stopped";
    }

    if (state.ended)
    {
        FinishSnapshotGroup(false);
        return;
    }

    // Step 1: hand tickets to the demand channel in plan order; a full channel defers the rest.
    while (state.handedOut < state.tickets.size() &&
           config.demandChannel->TryPublish(state.tickets[state.handedOut]))
        ++state.handedOut;

    // Step 2: collect each Ready ticket's postings once; any other end state fails the group.
    bool allCollected = state.handedOut == state.tickets.size();
    for (std::size_t index = 0; index < state.handedOut; ++index)
    {
        if (state.collected[index])
            continue;
        const DemandPreparationTicket &ticket = *state.tickets[index];
        const DemandPreparationState ticketState =
            ticket.preparationState.load(std::memory_order_acquire);
        if (ticketState == DemandPreparationState::Queued ||
            ticketState == DemandPreparationState::Running)
        {
            allCollected = false;
            continue;
        }

        if (ticketState != DemandPreparationState::Ready)
        {
            state.ended = true;
            state.failure = "read ticket " + std::to_string(index) + " did not complete";
            FinishSnapshotGroup(false);
            return;
        }

        const std::shared_ptr<const PostingPreparationResult> result = ticket.SharePreparedResult();
        for (const auto &posting : result->postings)
            state.prepared.emplace(posting.postingID, posting);
        state.report.preparedBytes += result->segmentBytes;
        state.collected[index] = true;
    }

    if (!allCollected || state.transactionStarted || pendingTransaction)
        return;

    // Step 3: publish all rows as one transaction in file order (keeps the snapshot's LRU
    // order); postings an earlier group uploaded are reused through READY tokens.
    std::vector<PromotionInput> inputs;
    inputs.reserve(state.group.rows.size());
    for (const auto &row : state.group.rows)
    {
        PromotionInput input;
        input.valueType = state.group.valueType;
        input.dimension = state.group.dimension;
        input.sourceOwner = state.group.sourceOwner;
        input.representative = row.representative;
        input.radiusSquared = row.radiusSquared;
        input.basePostingCount = row.basePostingCount;
        input.seeds = row.seeds;
        input.seedCoordinates = row.seedCoordinates;

        for (std::size_t position = 0; position < row.postingIDs.size(); ++position)
        {
            const SizeType postingID = row.postingIDs[position];
            const std::uint64_t effectiveRows = row.postingRows[position];
            const auto found = state.prepared.find(postingID);
            if (found != state.prepared.end() && found->second.effectiveRows == effectiveRows)
            {
                input.postings.push_back(found->second);
                continue;
            }

            auto ready = manager->AcquireReadyPosting(postingID, effectiveRows);
            if (!ready)
            {
                state.ended = true;
                state.failure = "posting " + std::to_string(postingID) +
                                " is neither prepared nor resident";
                FinishSnapshotGroup(false);
                return;
            }

            HostPosting posting;
            posting.postingID = postingID;
            posting.effectiveRows = effectiveRows;
            posting.readyToken = std::move(ready);
            input.postings.push_back(std::move(posting));
        }

        inputs.push_back(std::move(input));
    }

    const std::vector<ResidencyResult> results = manager->BeginPromoteBatch(std::move(inputs));
    if (!manager->HasPending())
    {
        state.ended = true;
        state.failure = "the residency refused the restore group: " +
                        (results.empty() ? std::string("no result") : results.front().reason);
        FinishSnapshotGroup(false);
        return;
    }

    GpuTransaction pending;
    pending.kind = GpuTransaction::Kind::SnapshotRestore;
    StartPending(std::move(pending));

    transactionStarts[PublishKindSlot(PublishKind::Replacement)].fetch_add(1);
    state.transactionStarted = true;

    // The started transaction reserved segment and metadata bytes; refresh the pending gauges.
    RequestDiagnosticRefresh();
}

void Control::Impl::EndSnapshotTransaction(std::size_t published, std::size_t inputs,
                                           std::string failure)
{
    // Called by the transaction state machine at commit/abort/failure; the next turn settles.
    if (!snapshotGroup)
        return;
    SnapshotGroupState &state = *snapshotGroup;

    state.report.published += published;
    if (failure.empty() && published != state.group.rows.size())
        failure = "the restore transaction published " + std::to_string(published) + " of " +
                  std::to_string(inputs) + " rows";
    state.failure = std::move(failure);
    state.ended = true;
}

bool Control::Impl::FinishSnapshotGroup(bool stopping) noexcept
{
    if (!snapshotGroup)
        return true;
    SnapshotGroupState &state = *snapshotGroup;

    if (stopping && !state.ended)
    {
        state.ended = true;
        state.failure = "Control stopped";
    }

    if (!state.ended)
        return false;

    // Phase 1: withdraw queued tickets; wait for Running ones (they own native I/O and lease)
    // unless the Control loop has ended.
    for (std::size_t index = 0; index < state.handedOut; ++index)
    {
        DemandPreparationTicket &ticket = *state.tickets[index];
        DemandPreparationState ticketState =
            ticket.preparationState.load(std::memory_order_acquire);
        if (ticketState == DemandPreparationState::Queued &&
            !ticket.preparationState.compare_exchange_strong(
                ticketState, DemandPreparationState::Stopped, std::memory_order_acq_rel))
            ticketState = ticket.preparationState.load(std::memory_order_acquire);
        if (ticketState == DemandPreparationState::Running && !stopping)
            return false;
    }

    // Phase 2: settle finished tickets like retired jobs (complete lease, mark Consumed).
    // Prepared segments keep their byte charge until their last owner lets go.
    for (std::size_t index = 0; index < state.handedOut; ++index)
    {
        DemandPreparationTicket &ticket = *state.tickets[index];
        const DemandPreparationState ticketState =
            ticket.preparationState.load(std::memory_order_acquire);
        if (ticketState == DemandPreparationState::Running)
            continue;
        ticket.lease.Complete();
        if (ticketState != DemandPreparationState::Stopped)
            ticket.preparationState.store(DemandPreparationState::Consumed,
                                          std::memory_order_release);
    }

    // Phase 3: release the caller and drop the group (its prepared postings go with it).
    std::unique_ptr<SnapshotGroupState> finished = std::move(snapshotGroup);
    try
    {
        SnapshotGroupOutcome outcome;
        outcome.success = finished->failure.empty();
        outcome.report = finished->report;
        outcome.reason = finished->failure;
        finished->done->set_value(std::move(outcome));
    }
    catch (...)
    {
        // Allocation failure while copying the outcome: release the caller with an empty failure.
        try
        {
            finished->done->set_value(SnapshotGroupOutcome{});
        }
        catch (...)
        {
        }
    }

    return true;
}

bool Control::Impl::ClearSnapshotRestoreNow(std::string &reason)
{
    if (snapshotGroup)
    {
        reason = "a snapshot restore group is running";
        return false;
    }

    // Rollback of a failed restore (search gate held): abort pending, detach all rows, withdraw
    // the published view. Old epochs held by GPU work keep their own owners.
    if (pendingTransaction)
        FailPending();
    manager->Reset(false);
    std::atomic_store_explicit(&published, std::shared_ptr<const PublishedView>{},
                               std::memory_order_release);

    ClearServingPopulation();
    Mirror(true);
    return true;
}

// Public facade.

bool Control::ExportSnapshotRows(std::vector<ControlSnapshotRow> &rows, std::string &reason)
{
    Impl &impl = *m_impl;
    return impl.RunOnControlThread(
        [&impl, &rows](std::string &why) { return impl.ExportSnapshotRowsNow(rows, why); },
        reason);
}

bool Control::RestoreSnapshotGroup(SnapshotRestoreGroup group, SnapshotGroupReport &report,
                                   std::string &reason)
{
    // Installed by a Control-thread task; fulfilled once the group ended and tickets settled.
    Impl &impl = *m_impl;
    auto done = std::make_shared<std::promise<SnapshotGroupOutcome>>();
    std::future<SnapshotGroupOutcome> outcome = done->get_future();
    auto holder = std::make_shared<SnapshotRestoreGroup>(std::move(group));
    if (!impl.RunOnControlThread(
            [&impl, holder, done](std::string &why) {
                return impl.InstallSnapshotGroup(std::move(*holder), done, why);
            },
            reason))
        return false;

    SnapshotGroupOutcome result = outcome.get();
    report = result.report;
    reason = std::move(result.reason);
    return result.success;
}

bool Control::ClearSnapshotRestore(std::string &reason)
{
    Impl &impl = *m_impl;
    return impl.RunOnControlThread(
        [&impl](std::string &why) { return impl.ClearSnapshotRestoreNow(why); }, reason);
}

} // namespace RVECTOR
} // namespace SPTAG
