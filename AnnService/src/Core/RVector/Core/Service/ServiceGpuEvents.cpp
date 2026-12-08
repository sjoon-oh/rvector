// Service GPU events: lookup classification, recency, PollGpu, route delivery and GPU failure.
#include "src/Core/RVector/Core/Service/ServiceImpl.h"

namespace SPTAG
{
namespace RVECTOR
{

// Classifies each row from its GPU decision: a miss starts CPU search, a hit is answered by the
// GPU alone. A null notice is a GPU bypass (all rows miss).
void Service::Impl::Lookup(const std::shared_ptr<ServiceBatch> &batch,
                           const GpuResidentNotice *notice)
{
    if (batch->lookupDone)
        throw std::logic_error("Duplicate GPU lookup notice");
    
    // Every row's join changes: settle the batch in full.
    MarkBatchChanged(*batch);

    if (notice && notice->decisions.size() != batch->rows.size())
        throw std::runtime_error("GPU notice shape mismatch");

    // The notice is already sliced to this batch; GPU posting work keeps running meanwhile.
    for (std::size_t index = 0; index < batch->rows.size(); ++index)
    {
        auto &row = batch->rows[index];

        const bool hit = notice && notice->decisions[index].outcome == GpuOutcome::Hit;
        if (notice)
        {
            row.decision = notice->decisions[index];
            row.nearSelectedCacheRows = NearSelectedCacheRows(*notice, index);
            if (row.nearSelectedCacheRows.size() > std::size_t(config.topM))
                throw std::runtime_error("QueryCache selected rows exceed service limit");
        }

        // Count each logical lookup once, including a final-only notice.
        if (!notice)
            Observe(config.observation, &ObservationCollector::lookupCpuBypass);
        else
        {
            switch (row.decision.outcome)
            {
            case GpuOutcome::Hit:
                Observe(config.observation, &ObservationCollector::lookupHit);
                break;
            case GpuOutcome::EmptyCache:
                Observe(config.observation, &ObservationCollector::lookupEmpty);
                break;
            case GpuOutcome::ConfidenceMiss:
                Observe(config.observation, &ObservationCollector::lookupConfidenceMiss);
                break;
            case GpuOutcome::CapacityMiss:
                Observe(config.observation, &ObservationCollector::lookupCapacityMiss);
                break;
            case GpuOutcome::DescriptorMiss:
                Observe(config.observation, &ObservationCollector::lookupDescriptorMiss);
                break;
            }
        }

        // A row is a fast hit or a demand miss; there is no third mode.
        row.join.OnLookupComplete(hit);
        row.mode = hit ? QueryRequestMode::FastHit : QueryRequestMode::DemandMiss;
        if (!hit)
        {
            // A miss runs the native CPU path after its device route.
            ++demandMisses;
            QueueCpuAfterRoute(batch, index);
        }
        else
        {
            // Hit identity was already validated in PollGpu.
            ++fastHits;
        }
    }

    batch->lookupDone = true;
}

// Touches the host recency (LRU evidence) of the cache rows that served a group's hits, once
// per distinct row with one clock sequence. A clock overflow only skips the update.
void Service::Impl::RecordGpuRecency(const ServiceBatchGroup &group,
                                               const GpuResidentCompletion &completion)
{
    if (completion.status != ErrorCode::Success)
        return;

    const GpuEpochInput &input = group.submission->epoch->Input();
    const std::shared_ptr<const RecencyView> &view = input.recencyView;
    recencyScratch.clear();
    std::uint64_t hitQueries = 0;

    // Resolve against the SUBMITTED epoch; validate every identity before any cell is written.
    for (const auto &batch : group.batches)
    {
        for (const auto &row : batch->rows)
        {
            if (row.decision.outcome != GpuOutcome::Hit)
                continue;
            
            ++hitQueries;
            
            for (const auto &selected : row.nearSelectedCacheRows)
            {
                if (selected.row < 0 || std::size_t(selected.row) >= input.rows.size())
                    FailRecencyIdentity("GPU selected row is outside its submitted epoch");
                
                const auto &descriptor = input.rows[selected.row];
                const auto &cell = view->rows[selected.row];

                if (!cell || !descriptor.active ||
                    descriptor.generation != selected.generation || cell->rowGeneration != selected.generation)
                    FailRecencyIdentity("GPU selected generation differs from its epoch cell");

                if (recencyScratch.size() == recencyScratch.capacity())
                    throw std::runtime_error("GPU recency scratch bound exceeded");

                recencyScratch.push_back(cell.get());
            }
        }
    }

    if (!hitQueries)
        return;
    if (!completion.coverage || completion.coverage->epochGeneration != input.epochGeneration)
        FailRecencyIdentity("GPU completion coverage differs from its submitted epoch");

    // Generations are unique within an epoch: sort and dedup for one atomic-max per row.
    std::sort(recencyScratch.begin(), recencyScratch.end(),
              [](const RecencyCell *left, const RecencyCell *right) {
                  return left->rowGeneration < right->rowGeneration;
              });

    const auto end = std::unique(recencyScratch.begin(), recencyScratch.end(),
                                 [](const RecencyCell *left, const RecencyCell *right) {
                                     return left->rowGeneration == right->rowGeneration;
                                 });

    std::uint64_t sequence = 0;
    if (!view->clock->TryReserve(sequence))
    {
        // Affects only future replacement evidence, not the response.
        recencyOverflowGroups.fetch_add(1, std::memory_order_relaxed);
        return;
    }

    for (auto item = recencyScratch.begin(); item != end; ++item)
        QueryCacheRecencyTouch(**item, sequence);

    recencyTouchedRows.fetch_add(std::distance(recencyScratch.begin(), end), std::memory_order_relaxed);
}

// Slices one batch's rows [firstRow, firstRow + count) out of a group notice or final; selection
// row r owns [r * stride, (r + 1) * stride). Every hit row is identity-checked; a mismatch throws.
template <typename GroupOutput>
GpuResidentNotice Service::Impl::SliceNotice(const std::shared_ptr<ServiceBatch> &batch,
                                             int firstRow, const GroupOutput &output)
{
    GpuResidentNotice origin;
    origin.token = batch->nonce;
    origin.coverage = output.coverage;
    origin.nearSelectionStride = output.nearSelectionStride;

    const int first = firstRow;
    const int end = first + batch->queries->count;
    origin.decisions.assign(output.decisions.begin() + first, output.decisions.begin() + end);
    origin.nearSelections.assign(output.nearSelections.begin() + first * output.nearSelectionStride,
                             output.nearSelections.begin() + end * output.nearSelectionStride);

    // Validate every hit row before any row of the batch is resolved.
    for (std::size_t row = 0; row < origin.decisions.size(); ++row)
    {
        if (origin.decisions[row].outcome == GpuOutcome::Hit)
            ValidateGpuCoverageIdentity(origin, static_cast<int>(row));
    }

    return origin;
}

// PollGpu step 1: consumes every EARLY lookup notice and splits it into per-batch notices.
// A failed poll throws with the backend message in `error`.
void Service::Impl::DrainNotices(std::string &error)
{
    // EARLY notices unblock CPU misses without waiting for the final result copy.
    for (;;)
    {
        GpuResidentNotice notice;
        
        const GpuPollStatus status = gpu->PollNotice(notice, error);
        if (status == GpuPollStatus::RuntimeFailure)
            throw std::runtime_error("GPU notice polling failed: " + error);
        if (status != GpuPollStatus::Ready)
            break;
        
        ValidateGpuQCNearSelections(notice);
        const std::shared_ptr<ServiceBatchGroup> group = FindSubmittedGroup(notice.token);
    
        // Host time from submission to the notice (once per group).
        gpuGroupNoticeSeenNs.fetch_add(QueryCacheSteadyNowNs() - group->submittedNs, std::memory_order_relaxed);

        if (notice.decisions.size() != std::size_t(group->submission->queries->count))
            throw std::runtime_error("GPU grouped notice shape mismatch");
    
        std::vector<GpuResidentNotice> origins;
        origins.reserve(group->batches.size());
        
        // Slice every batch (and validate its hits) before the first Lookup resolves any row.
        int firstRow = 0;
        for (const auto &batch : group->batches)
        {
            origins.push_back(SliceNotice(batch, firstRow, notice));
            firstRow += batch->queries->count;
        }
        
        for (std::size_t member = 0; member < group->batches.size(); ++member)
            Lookup(group->batches[member], &origins[member]);
    }
}

// PollGpu step 2: consumes every available device route packet.
void Service::Impl::DrainRoutePackets(std::string &error)
{
    // A packet may arrive before or after its notice.
    for (;;)
    {
        GpuRoutePacket packet;
        const GpuPollStatus status = gpu->PollRoute(packet, error);
        if (status == GpuPollStatus::RuntimeFailure)
            throw std::runtime_error("GPU route polling failed: " + error);
        if (status != GpuPollStatus::Ready)
            break;
        
        const std::shared_ptr<ServiceBatchGroup> group = FindSubmittedGroup(packet.token);
        
        // Host time from submission to the route packet.
        gpuGroupRouteSeenNs.fetch_add(QueryCacheSteadyNowNs() - group->submittedNs, std::memory_order_relaxed);
        DeliverRoute(*group, std::make_shared<const GpuRoutePacket>(std::move(packet)));
    }
}

// Checks every row's final decision and selections against its early notice and turns the
// [count, K] result plane into validated branches in flat group-row order. Throws on mismatch.
void Service::Impl::ValidateFinalRows(
    const std::shared_ptr<ServiceBatchGroup> &group,
    const GpuResidentCompletion &completion, int k,
    std::vector<std::vector<BasicResult>> &validatedRows)
{
    // firstRow: the group row of the batch's first query.
    std::size_t firstRow = 0;
    for (const auto &batch : group->batches)
    {
        for (std::size_t originalRow = 0; originalRow < batch->rows.size(); ++originalRow)
        {
            // Flat GPU row for the [K] result plane and the [topM] selection plane.
            const std::size_t rowIndex = firstRow + originalRow;
            auto &row = batch->rows[originalRow];

            const auto &decision = completion.decisions[rowIndex];
            if (decision.outcome != row.decision.outcome || decision.row != row.decision.row ||
                decision.rowGeneration != row.decision.rowGeneration ||
                decision.representativeDistance != row.decision.representativeDistance)
                FailRecencyIdentity("GPU final decision differs from its gate notice");

            // For hits, the final selected rows must equal the early ones.
            if (decision.outcome == GpuOutcome::Hit)
            {
                const std::uint32_t nearSelectedCount = decision.nearSelectedCount;
                if (nearSelectedCount > unsigned(completion.nearSelectionStride) ||
                    nearSelectedCount != row.nearSelectedCacheRows.size())
                    FailRecencyIdentity("GPU final selected count changed");

                for (std::size_t choice = 0; choice < row.nearSelectedCacheRows.size(); ++choice)
                {
                    const auto &selected =
                        completion.nearSelections[rowIndex * completion.nearSelectionStride + choice];
                    const auto &expected = row.nearSelectedCacheRows[choice];
                    if (selected.row != expected.row || selected.generation != expected.generation ||
                        selected.distance != expected.distance ||
                        selected.coverageRevision != expected.coverageRevision)
                        FailRecencyIdentity("GPU final selected identity changed");
                }
            }

            std::vector<BasicResult> results;
            results.reserve(k);

            // K ranks in order; distance bits and padding are preserved.
            for (int position = 0; position < k; ++position)
            {
                const auto &result = completion.results[rowIndex * k + position];
                results.emplace_back(result.vectorID, result.distance);
            }

            validatedRows.push_back(ValidBranch(results, k));
        }

        firstRow += batch->rows.size();
    }
}

// Moves each validated GPU Top-K onto its row, reports the GPU search to the joins and marks
// every member batch GPU-done.
void Service::Impl::StoreFinalResults(
    const std::shared_ptr<ServiceBatchGroup> &group,
    const GpuResidentCompletion &completion,
    std::vector<std::vector<BasicResult>> &validatedRows)
{
    // firstRow: the group row of the batch's first query.
    std::size_t firstRow = 0;
    for (const auto &batch : group->batches)
    {
        for (std::size_t originalRow = 0; originalRow < batch->rows.size(); ++originalRow)
        {
            auto &row = batch->rows[originalRow];

            // The join keeps the first report, so a later FailGpu cannot change it.
            row.gpuResults = std::move(validatedRows[firstRow + originalRow]);
            row.join.OnGpuSearchComplete(completion.status);
        }

        batch->gpuDone = true;

        // Every row's join changed: settle the batch in full.
        MarkBatchChanged(*batch);

        firstRow += batch->rows.size();
    }
}

// Settles one FINAL completion: shape checks, late route and late notices, row validation,
// recency, results, stage counters, then the group retires.
void Service::Impl::SettleFinal(GpuResidentCompletion &completion)
{
    ValidateGpuQCNearSelections(completion);
    const std::shared_ptr<ServiceBatchGroup> group = FindSubmittedGroup(completion.token);
    const int k = group->batches.front()->settings.k;
    if (completion.count != group->submission->queries->count || completion.k != k ||
        completion.results.size() != Multiply(group->submission->queries->count, k) ||
        completion.decisions.size() != std::size_t(group->submission->queries->count))
        throw std::runtime_error("GPU final completion shape mismatch");

    // A route not yet polled rides on the final; deliver it before any late lookup.
    if (completion.lateRoute)
    {
        ++deviceRouteLate;
        DeliverRoute(*group, completion.lateRoute);
    }

    if (!group->routeDelivered)
        throw std::runtime_error("Routed GPU group completed without its route packet");

    // Rebuild a missed early notice from the final mirror; this only starts the misses' CPU work.
    std::vector<std::pair<std::shared_ptr<ServiceBatch>, GpuResidentNotice>> lateNotices;
    int firstRow = 0;
    for (const auto &batch : group->batches)
    {
        if (!batch->lookupDone)
            lateNotices.emplace_back(batch, SliceNotice(batch, firstRow, completion));
        firstRow += batch->queries->count;
    }

    // All late notices were validated by SliceNotice before the first CPU child.
    for (const auto &lateNotice : lateNotices)
        Lookup(lateNotice.first, &lateNotice.second);

    // Validate every row before any row is completed.
    std::vector<std::vector<BasicResult>> validatedRows;
    validatedRows.reserve(group->submission->queries->count);
    ValidateFinalRows(group, completion, k, validatedRows);

    // CPU failure or cancellation after submission does not undo successful GPU use.
    RecordGpuRecency(*group, completion);
    StoreFinalResults(group, completion, validatedRows);

    // Fold the group's stage counters into the service statistics.
    const GpuStageMetrics &stages = completion.stages;
    gpuH2dBytes.fetch_add(stages.h2dBytes, std::memory_order_relaxed);
    gpuD2hBytes.fetch_add(stages.d2hBytes, std::memory_order_relaxed);
    if (stages.residentThreads == 32)
        ++gpuBlock32Groups;

    // Event timing exists only for groups captured with stage timing.
    if (stages.captured)
    {
        ++gpuTimingGroups;
        gpuLookupNs.fetch_add(stages.lookupNs, std::memory_order_relaxed);
        gpuPostingNs.fetch_add(stages.postingNs, std::memory_order_relaxed);
        gpuTimelineNs.fetch_add(stages.gpuTimelineNs, std::memory_order_relaxed);
    }

    // Retire the group: releases its epoch pin, scratch and query buffers (the backend already
    // released its GPU slot).
    gpuGroupHostNs.fetch_add(QueryCacheSteadyNowNs() - group->submittedNs, std::memory_order_relaxed);
    gpuGroups.erase(std::find(gpuGroups.begin(), gpuGroups.end(), group));
    activeGpuSlots.store(gpuGroups.size());
}

// PollGpu step 3: drains and settles every available FINAL completion.
void Service::Impl::DrainFinals(std::string &error)
{
    for (;;)
    {
        GpuResidentCompletion completion;
        const GpuPollStatus status = gpu->Poll(completion, error);
        if (status == GpuPollStatus::RuntimeFailure)
            throw std::runtime_error("GPU final polling failed: " + error);
        if (status != GpuPollStatus::Ready)
            break;

        SettleFinal(completion);
    }
}

// Dispatcher: drains GPU output in order: early notices, route packets, final completions.
void Service::Impl::PollGpu()
{
    if (gpuFailed)
        return;
    
    std::string error;
    
    DrainNotices(error);
    DrainRoutePackets(error);
    DrainFinals(error);
}

// Section: device head routing (the only routing of the service).

// Dispatcher: attaches one group's route packet to its member batches' rows.
void Service::Impl::DeliverRoute(ServiceBatchGroup &group,
                                           const std::shared_ptr<const GpuRoutePacket> &packet)
{
    if (group.routeDelivered)
        throw std::runtime_error("GPU route packet for an already routed group");
    
    const int count = group.submission->queries->count;
    if (packet->count != count || packet->capacity != group.submission->routeHeads ||
        packet->routed.size() != std::size_t(count) || packet->heads.size() != Multiply(count, packet->capacity))
        throw std::runtime_error("GPU route packet shape mismatch");
    
    group.routeDelivered = true;

    // Row r of a batch is group row firstRow + r.
    int firstRow = 0;
    for (const auto &batch : group.batches)
    {
        DeliverRouteToRows(batch, firstRow, packet);
        firstRow += batch->queries->count;
    }

    // Route timing of this group (stage timing only).
    if (packet->routeNs)
    {
        ++gpuRouteTimingGroups;
        gpuRouteNs.fetch_add(packet->routeNs, std::memory_order_relaxed);
        gpuRouteAfterComputeNs.fetch_add(packet->routeAfterComputeNs, std::memory_order_relaxed);

        // Router, PQ selection and miss scoring parts of routeNs.
        gpuRouteRouterNs.fetch_add(packet->routeRouterNs, std::memory_order_relaxed);
        gpuRoutePqSelectNs.fetch_add(packet->routePqSelectNs, std::memory_order_relaxed);
        gpuRouteMissScoreNs.fetch_add(packet->routeMissScoreNs, std::memory_order_relaxed);
    }
}

// Attaches a group route packet or a batch route to one batch (row r = packet row firstRow + r).
// Waiting rows start their CPU phase now; an unrouted row falls back to RouteOneRow.
void Service::Impl::DeliverRouteToRows(const std::shared_ptr<ServiceBatch> &batch, int firstRow,
                                       const std::shared_ptr<const GpuRoutePacket> &packet)
{
    const bool success = packet->status == ErrorCode::Success;
    batch->deviceRouteDelivered = true;

    for (std::size_t index = 0; index < batch->rows.size(); ++index)
    {
        auto &row = batch->rows[index];
        const int packetRow = firstRow + static_cast<int>(index);
        const bool routed = success && packet->routed[packetRow] != 0;
        if (routed)
        {
            row.deviceRoutePacket = packet;
            row.deviceRouteIndex = packetRow;
            ++deviceRouteRows;
        }

        // A waiting miss continues with the packet heads, or else with RouteOneRow.
        if (row.awaitingDeviceRoute)
        {
            row.awaitingDeviceRoute = false;
            if (!routed)
                ++deviceRouteFallback;
            EnqueueCpu(batch, static_cast<int>(index));
        }
    }
}

// EnqueueCpu for a classified miss, unless its route packet has not arrived yet; then
// DeliverRouteToRows queues it later.
void Service::Impl::QueueCpuAfterRoute(const std::shared_ptr<ServiceBatch> &batch, int rowIndex)
{
    auto &row = batch->rows[rowIndex];

    // The CPU phase (which builds the route first) was never queued.
    const bool needsOwnRoute = row.cpuStage == RowCpuStage::NotStarted;
    if (!batch->deviceRouteDelivered && !row.deviceRoutePacket && needsOwnRoute)
    {
        row.awaitingDeviceRoute = true;
        ++deviceRouteWaits;
        return;
    }

    // Delivered packet without heads for this row: fall back to RouteOneRow.
    if (!row.deviceRoutePacket && needsOwnRoute)
        ++deviceRouteFallback;
    EnqueueCpu(batch, rowIndex);
}

// Section: GPU failure.

// Fatal GPU failure: closes admission, drains the device (gpuProof) and fails every batch whose
// GPU stage has not finished. Running CPU work continues, but the public result is an error.
void Service::Impl::FailGpu(const std::string &reason)
{
    gpuFailed = true;
    CloseAdmission();
    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "QueryCache dispatcher GPU failure: %s\n", reason.c_str());

    // An unproven drain makes the backend keep its pinned buffers.
    std::string drainError;
    gpuProof = gpu->Drain(drainError);
    
    // Batches stay in `active` until their CPU and public joins retire.
    gpuGroups.clear();
    activeGpuSlots.store(0);

    // Fail every batch still waiting for the GPU.
    for (const auto &batch : active)
    {
        if (batch->gpuDone)
            continue;

        batch->gpuDone = true;
        for (auto &row : batch->rows)
        {
            // A row waiting for its route will never get it.
            const bool waitedForRoute = row.awaitingDeviceRoute;
            row.awaitingDeviceRoute = false;

            // A row without a lookup still gets a claimable failure.
            if (!batch->lookupDone)
                row.join.OnLookupComplete(false, ErrorCode::Fail);

            row.join.OnGpuSearchComplete(ErrorCode::Fail);

            // A miss waits only for its CPU branch, so fail that too or it never settles. The
            // join keeps the first report of each event.
            if (waitedForRoute)
                row.join.OnCpuComplete(ErrorCode::Fail);

            // Only Parked needs finishing here; InFlight completes through PollCpu.
            if (row.cpuStage == RowCpuStage::Parked)
                FinishCpu(batch, static_cast<int>(&row - batch->rows.data()));
        }

        batch->lookupDone = true;

        // Every row's join failed: settle the batch in full.
        MarkBatchChanged(*batch);
    }
}

} // namespace RVECTOR
} // namespace SPTAG
