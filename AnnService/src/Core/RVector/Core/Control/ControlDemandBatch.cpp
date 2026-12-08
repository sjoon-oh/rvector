// Control: Demand Push batches: space check, ready-batch construction and validation.
#include "src/Core/RVector/Core/Control/ControlImpl.h"

#include "inc/Core/RVector/Gpu/PostingTypes.h"

namespace SPTAG
{
namespace RVECTOR
{

// Checks whether the posting arena can hold the `wanted` postings that are neither resident nor
// prepared. If not, records a wait and, when allowed and nothing is pending, starts a
// DemandEviction (at least minVictims rows, more until the deficit is covered, at most
// config.publishRows) and returns false.
bool Control::Impl::DemandHasSpace(const std::shared_ptr<DemandRecord> &record,
                                             const std::vector<PostingRowRange> &wanted,
                                             const std::vector<HostPosting> *preparedBatch,
                                             bool allowEviction, std::size_t minVictims)
{
    // Phase 1: estimate the segment bytes still needed, including VID plane and alignment.
    std::uint64_t required = 0;
    const std::vector<HostPosting> &preparedPostings = preparedBatch ? *preparedBatch : record->postings;

    for (const auto &range : wanted)
    {
        if (manager->HasPosting(range.postingID, range.effectiveRows))
            continue;

        const auto prepared =
            std::find_if(preparedPostings.begin(), preparedPostings.end(),
                         [&](const auto &posting) { return posting.postingID == range.postingID; });
        if (prepared != preparedPostings.end() && prepared->readyToken)
            continue;

        if (prepared != preparedPostings.end() && !prepared->segments.empty())
        {
            for (const auto &segment : prepared->segments)
                required = Add(required, segment.data ? segment.data->size() : 0);
        }
        else
        {
            // Not prepared yet: estimate vectors plus VID plane and segment padding.
            const ResidencyConfig &residency = config.residency;
            const std::uint64_t vectorBytes =
                std::uint64_t(GpuVectorBytes(residency.valueType, residency.dimension));
            const std::uint64_t rowBytes = Add(vectorBytes, sizeof(SizeType));

            // Rows per segment; a segment has no header, only padding before its aligned VID plane.
            const std::uint64_t segmentRows = (std::max)(
                std::uint64_t(1), config.residency.maxSegmentBytes > 256
                                      ? (config.residency.maxSegmentBytes - 256) / rowBytes
                                      : 1);
            const std::uint64_t fullSegments = range.effectiveRows / segmentRows;
            const std::uint64_t tailRows = range.effectiveRows % segmentRows;

            // Bytes of one segment of `rows` rows (the SegmentLayout arithmetic).
            const auto segmentBytesOf = [&](std::uint64_t rows) {
                const std::uint64_t matrix = Multiply(rows, vectorBytes);
                const auto aligned = Add(matrix, alignof(SizeType) - 1) & ~(std::uint64_t(alignof(SizeType)) - 1);
                return Add(aligned, Multiply(rows, sizeof(SizeType)));
            };

            required = Add(required, Add(Multiply(fullSegments, segmentBytesOf(segmentRows)),
                                         tailRows ? segmentBytesOf(tailRows) : 0));
        }
    }

    // Phase 2: compare with the free arena bytes (segment accounting only).
    const ResidencyStats usage = manager->Usage();
    const std::uint64_t arena = PostingArenaBytes(config.residency);
    const std::uint64_t free = usage.liveSegmentBytes < arena ? arena - usage.liveSegmentBytes : 0;
    if (required <= free)
    {
        record->spaceWait.Clear();
        record->needsSpace = false;
        return true;
    }

    // Removed rows free bytes only after their last readers: wait before choosing more victims,
    // or a busy GPU would make successive polls evict every useful row.
    if (record->spaceWait.Waiting([&] { return usage.liveSegmentBytes; }))
        return false;

    // Phase 3: not enough space: back off 5 ms and, when permitted, evict victims.
    record->needsSpace = true;
    ++demandPushSpaceWaits;
    record->retryAfter = std::chrono::steady_clock::now() + std::chrono::milliseconds(5);

    if (!allowEviction || pendingTransaction)
        return false;

    // Every resident row may be a victim: a new row protects no existing row.
    std::uint64_t predictedReclaimBytes = 0;
    const auto victims = manager->SelectSpaceVictims(required - free, {}, config.publishRows,
                                                     &predictedReclaimBytes, minVictims);
    if (victims.empty())
        return false;

    // Publish removals; their bytes stay live until old GPU tickets and READY owners let go.
    const ResidencyResult result = manager->BeginEvictBatch(victims);
    if (manager->HasPending())
    {
        GpuTransaction pending;
        pending.kind = GpuTransaction::Kind::DemandEviction;
        pending.demand = record;
        pending.demandVictims = victims.size();

        // Wait only if the victims free bytes; a shared-only batch would never release any.
        record->spaceWait.Start(predictedReclaimBytes != 0, usage.liveSegmentBytes);
        record->BeginPublishing();
        StartPending(std::move(pending));
    }
    else if (result.status == ResidencyStatus::BackendFailure)
        SettleDemand(record, true);

    return false;
}

// Retries arena-space eviction for records that were waiting for space.
void Control::Impl::RetryDemandSpaceEvictions()
{
    // Preparation may need eviction before READY; keep it in the same publication arbiter.
    for (const auto &record : demandRecords)
    {
        if (record->stage != DemandStage::Queued || !record->needsSpace)
            continue;
        if (!PlanDemand(*record))
        {
            SettleDemand(record, true);
            continue;
        }

        // The record adds one new row.
        DemandHasSpace(record, DemandWanted(*record), nullptr, true, 1);
        if (pendingTransaction)
            return;
    }
}

namespace
{
// Longest wait for a placement eviction's bytes, so a slow old-epoch reader cannot block.
constexpr std::chrono::milliseconds kPlacementRetirementWaitCap{1000};
} // namespace

// After a replacement batch aborted without publishing: if its upload found no place in the
// arena (postingArenaPlacementFailure despite the logical free-byte check), requests an LRU
// eviction of as many rows as the batch would have added. The caller drops the batch; other
// budget denials get no eviction.
void Control::Impl::RecordPlacementEvictionRequest(
    const std::vector<ResidencyResult> &results)
{
    // Rows the batch would have added: one per input refused by the placement failure.
    std::size_t rows = 0;
    for (const auto &result : results)
        rows += result.postingArenaPlacementFailure ? 1 : 0;
    if (!rows)
        return;

    // Bytes of the previous placement eviction may still be held by old readers: skip until the
    // live segment drops below its start value, or kPlacementRetirementWaitCap passes.
    if (placementWait.Waiting([&] { return manager->Usage().liveSegmentBytes; }))
    {
        ++placementEvictionSkipped;
        return;
    }

    // One request at a time, never larger than one Demand Push batch.
    ++placementEvictionRequests;
    placementEvictionRequestRows =
        (std::min)(config.publishRows, (std::max)(placementEvictionRequestRows, rows));
}

// Starts the requested placement eviction: a DemandEviction of exactly the requested LRU rows,
// without a demand record. True when started; a refusal keeps the request (5 ms after budget).
bool Control::Impl::TryPlacementEviction()
{
    if (!placementEvictionRequestRows || pendingTransaction ||
        (gate.load(std::memory_order_acquire) & closedBit) || failed.load())
        return false;
    const std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now();
    if (now < placementRetryAfter)
        return false;

    std::uint64_t predictedReclaimBytes = 0;

    // No byte deficit: the request is a row count (minVictims), capped at one batch.
    const std::size_t rows = placementEvictionRequestRows;
    const std::vector<std::uint64_t> victims =
        manager->SelectSpaceVictims(0, {}, config.publishRows, &predictedReclaimBytes, rows);
    if (victims.empty())
    {
        placementEvictionRequestRows = 0;
        return false;
    }

    // The live segment before the removal is the reference of the wait below.
    const std::uint64_t liveSegmentBytesBefore = manager->Usage().liveSegmentBytes;
    const ResidencyResult result = manager->BeginEvictBatch(victims);
    if (manager->HasPending())
    {
        GpuTransaction pending;
        pending.kind = GpuTransaction::Kind::DemandEviction;
        pending.placementEviction = true;
        pending.demandVictims = victims.size();

        StartPending(std::move(pending));
        RequestDiagnosticRefresh();
        placementEvictionRequestRows = 0;

        // Removed bytes come free when the last old-epoch reader lets go; until then a placement
        // failure must not evict more. Shared-only victims free nothing to wait for.
        placementWait.Start(predictedReclaimBytes != 0, liveSegmentBytesBefore,
                            now + kPlacementRetirementWaitCap);
        return true;
    }

    if (result.status == ResidencyStatus::BudgetDenied)
        placementRetryAfter = now + std::chrono::milliseconds(5);
    else if (result.status == ResidencyStatus::BackendFailure)
        BackendFailed();

    return false;
}

// Selection step of BeginReadyDemandBatch(): skips records not ready, settles unusable ones,
// collects the member's postings into `selected` (refreshing stale READY tokens) and applies the
// row/observation limits. True when the record joins the batch.
bool Control::Impl::SelectDemandBatchMember(const std::shared_ptr<DemandRecord> &record,
                                            std::size_t rowLimit, std::size_t observationLimit,
                                            const DemandBatch &batch,
                                            std::vector<HostPosting> &selected)
{
    const GpuTransaction &pending = batch.pending;
    const std::vector<PromotionInput> &promotions = batch.promotions;
    const std::map<SizeType, HostPosting> &uniquePostings = batch.uniquePostings;

    if (!record->readyToPublish || record->stage != DemandStage::Queued ||
        std::chrono::steady_clock::now() < record->retryAfter)
        return false;
    if (!DemandShapeValid(*record->rowQuery, *record->searchData))
    {
        SettleDemand(record, true);
        return false;
    }

    // Each member is planned from its own immutable CPU route.
    if (!PlanDemand(*record))
    {
        SettleDemand(record, true);
        return false;
    }

    const std::vector<PostingRowRange> wanted = DemandWanted(*record);
    if (wanted.empty())
    {
        SettleDemand(record);
        return false;
    }

    // Collect the member's postings; missing or conflicting postings keep it unpublished.
    bool compatible = true;
    for (const auto &range : wanted)
    {
        const auto found =
            std::find_if(record->postings.begin(), record->postings.end(), [&](const auto &posting) {
                return posting.postingID == range.postingID && posting.effectiveRows == range.effectiveRows;
            });

        if (found == record->postings.end())
        {
            compatible = false;
            break;
        }

        const auto shared = uniquePostings.find(range.postingID);
        if (shared != uniquePostings.end() && shared->second.effectiveRows != range.effectiveRows)
        {
            compatible = false;
            break;
        }

        // A READY token from planning may name an owner since replaced by a newer upload of the
        // same CID, which Residency rejects for the whole batch: refresh it. A non-resident CID
        // keeps its pinned owner.
        HostPosting chosen = *found;
        if (chosen.readyToken)
            if (auto current = manager->AcquireReadyPosting(chosen.postingID, chosen.effectiveRows))
                chosen.readyToken = std::move(current);

        selected.push_back(std::move(chosen));
    }

    if (!compatible)
    {
        record->readyToPublish = false;
        return false;
    }

    // Row limits (a solo member may always form a batch); every member adds one new row.
    const std::size_t newRows = 1;
    const std::size_t accumulatedRows = promotions.size();
    if (!pending.demandMembers.empty() &&
        (pending.demandMembers.front()->soloBatch || record->soloBatch ||
         pending.demandMembers.size() >= observationLimit || newRows > rowLimit ||
         accumulatedRows > rowLimit - newRows))
        return false;
    return true;
}

// Admission step of BeginReadyDemandBatch(): the member becomes one new representative row
// (a radius failure settles it), and its `selected` postings join the batch's unique postings.
void Control::Impl::AddDemandBatchMember(const std::shared_ptr<DemandRecord> &record,
                                         DemandBatch &batch,
                                         const std::vector<HostPosting> &selected)
{
    GpuTransaction &pending = batch.pending;
    std::vector<PromotionInput> &promotions = batch.promotions;
    std::map<SizeType, HostPosting> &uniquePostings = batch.uniquePostings;
    std::shared_ptr<const void> &source = batch.source;

    // Admit the member into the batch.
    source = record->rowQuery->settings.sourceOwner;
    const std::size_t member = pending.demandMembers.size();

    // New row: the query as representative, with the route's seeds and the prepared postings.
    PromotionInput input;
    input.valueType = record->rowQuery->query->valueType;
    input.dimension = record->rowQuery->query->dimension;
    input.sourceOwner = source;
    input.representative = record->rowQuery->query->values;
    input.radiusSquared = config.fixedRadiusSquared;

    // Non-fixed radius: from the route's head distances (failure settles the record). Cosine and
    // InnerProduct (headSquaredNorm set) convert each distance to the angular lookup scale.
    QueryCacheHeadDistanceToLookup toLookup;
    if (config.radiusPolicy != RadiusPolicy::Fixed && config.headSquaredNorm)
    {
        const double rowSquaredNorm = QueryCacheRowSquaredNorm(
            input.representative.data(), input.valueType, input.dimension);
        const float baseSquare = GpuDotBaseSquare(input.valueType);
        toLookup = [this, rowSquaredNorm, baseSquare](SizeType headID, float distance) {
            return QueryCacheDotLookupDistance(distance, baseSquare, rowSquaredNorm,
                                               config.headSquaredNorm(headID));
        };
    }

    // Radius evidence: heads of the row's postings (RowCoverage; whole route without a row cut).
    if (config.radiusPolicy != RadiusPolicy::Fixed &&
        !QueryCacheHeadMinRadiusSquared(record->searchData->rawHeads,
                                        record->searchData->RowCoverage(),
                                        input.radiusSquared, toLookup))
    {
        SettleDemand(record, true);
        return;
    }

    // Seeds of the same heads as the postings (leading seeds with a row cut, else the route's).
    QueryCacheRowSeeds(*record->searchData, input.seeds, input.seedCoordinates);
    input.postings = selected;
    input.promotionWorkingOwner = record->workingOwners;

    promotions.push_back(std::move(input));

    // A new row publishes for this one record and adds every selected posting.
    pending.demandInputs.push_back({{member}, selected.size()});

    for (const auto &posting : selected)
        uniquePostings.emplace(posting.postingID, posting);
    pending.demandMembers.push_back(record);
}

// Start step of BeginReadyDemandBatch(): begins the batch's residency transaction. On refusal, a
// budget denial or stale row retries members separately, an invalid input splits a multi-member
// batch into solo retries, and other rejections settle the members as failed.
void Control::Impl::StartDemandBatch(DemandBatch &batch)
{
    GpuTransaction &pending = batch.pending;
    std::vector<PromotionInput> &promotions = batch.promotions;

    pending.kind = GpuTransaction::Kind::DemandReplacement;
    const std::vector<ResidencyResult> results = manager->BeginPromoteBatch(std::move(promotions));
    if (manager->HasPending())
    {
        for (const auto &record : pending.demandMembers)
            record->BeginPublishing();

        // Force a mirror refresh at the end of the turn so the pending-byte gauges show it.
        RequestDiagnosticRefresh();
        StartPending(std::move(pending));
        return;
    }

    // Budget failure retries members separately, so a large union cannot livelock.
    const bool budgetDenied = std::any_of(results.begin(), results.end(), [](const auto &result) {
        return result.status == ResidencyStatus::BudgetDenied ||
               result.status == ResidencyStatus::StaleRow;
    });

    // One invalid input rejects the whole batch: split it into solo retries so only that member
    // fails (a solo member rejected again settles as failed).
    const bool invalidInput = std::any_of(results.begin(), results.end(), [](const auto &result) {
        return result.status == ResidencyStatus::InvalidInput;
    });

    const bool split = !budgetDenied && invalidInput && pending.demandMembers.size() > 1;

    if (!budgetDenied)
    {
        demandPushBatchRejected.fetch_add(1, std::memory_order_relaxed);

        // Count a batch rejected because a resident posting changed its extent.
        if (std::any_of(results.begin(), results.end(), IsResidencyExtentConflict))
            residencyExtentConflicts.fetch_add(1, std::memory_order_relaxed);

        SPTAGLIB_LOG(Helper::LogLevel::LL_Info,
                     "QueryCache demand batch rejected: members=%zu status=%d split=%d reason=%s\n",
                     pending.demandMembers.size(),
                     results.empty() ? -1 : int(results.front().status), int(split),
                     results.empty() ? "" : results.front().reason.c_str());
    }

    const bool retry = budgetDenied || split;
    for (const auto &record : pending.demandMembers)
    {
        if (!retry || ++record->retryCount > 64)
            SettleDemand(record, true);
        else
        {
            record->soloBatch = pending.demandMembers.size() > 1;
            record->retryAfter = std::chrono::steady_clock::now() + std::chrono::milliseconds(5);
        }
    }
}

// Combines ready demand records into one Demand batch of new rows (at most targetRows and the
// observation limit) and starts its transaction. No per-batch byte limit; DemandHasSpace and
// Residency check device memory. Does nothing while a transaction is pending.
void Control::Impl::BeginReadyDemandBatch(std::size_t targetRows)
{
    if (pendingTransaction)
        return;

    // Batch under construction.
    DemandBatch batch;

    // Limits: at most targetRows new rows (LRU eviction makes room in the same transaction).
    const std::uint64_t rowLimit = targetRows;
    const auto observationLimit = (std::min)(config.demandPushQueueCapacity, std::size_t(Multiply(targetRows, 2)));

    // Phase 1: scan records; admit each compatible one into the batch.
    for (const auto &record : demandRecords)
    {
        std::vector<HostPosting> selected;
        if (SelectDemandBatchMember(record, rowLimit, observationLimit, batch, selected))
            AddDemandBatchMember(record, batch, selected);
    }

    // Phase 2: one arena-space check over the batch's unique postings.
    if (batch.pending.demandMembers.empty())
        return;

    std::vector<PostingRowRange> wanted;
    std::vector<HostPosting> prepared;
    for (const auto &entry : batch.uniquePostings)
    {
        wanted.push_back({entry.second.postingID, entry.second.effectiveRows});
        prepared.push_back(entry.second);
    }

    // Residency does exact admission; this pass checks the batch once (one row per promotion).
    if (!DemandHasSpace(batch.pending.demandMembers.front(), wanted, &prepared, true,
                        batch.promotions.size()))
        return;

    // Phase 3: begin the residency transaction.
    StartDemandBatch(batch);
}

// Revalidates a READY demand transaction before commit (members unsettled and clean). False when
// it requeued invalid members and aborted the transaction (mixed input) or narrowed it.
bool Control::Impl::ValidateDemandTransaction()
{
    control_detail::GpuTransaction &pending = *pendingTransaction;
    const std::vector<ResidencyResult> results = manager->PendingResults();

    // Phase 1: per-member validity.
    std::vector<bool> valid(pending.demandMembers.size(), true);
    bool needsReplan = false;
    for (std::size_t member = 0; member < pending.demandMembers.size(); ++member)
    {
        const auto &record = pending.demandMembers[member];
        valid[member] = record->stage != DemandStage::Settled && !record->planDirty;
    }

    // Phase 2: an input survives only when all of its members are valid.
    std::vector<std::size_t> survivors;
    bool partialInput = false;
    for (std::size_t position = 0; position < results.size(); ++position)
    {
        if (results[position].status != ResidencyStatus::Published)
            continue;

        std::size_t accepted = 0;
        const auto &members = pending.demandInputs.at(position).members;
        for (const auto member : members)
            accepted += valid.at(member);
        if (accepted == members.size())
            survivors.push_back(position);
        else
        {
            needsReplan = true;
            partialInput = partialInput || accepted != 0;
        }
    }

    if (!needsReplan)
        return true;

    // Phase 3: hand still-needed READY postings back to surviving records (only those, so
    // withdrawn bytes are not kept charged).
    std::vector<HostPosting> exported = manager->ExportReadyPendingPostings();
    for (std::size_t member = 0; member < pending.demandMembers.size(); ++member)
    {
        const auto &record = pending.demandMembers[member];
        if (!valid[member])
        {
            record->readyToPublish = false;
            record->planDirty = true;
            continue;
        }

        const std::vector<PostingRowRange> wanted = DemandWanted(*record);
        for (const auto &posting : exported)
        {
            if (std::none_of(wanted.begin(), wanted.end(), [&](const auto &range) {
                    return range.postingID == posting.postingID && range.effectiveRows == posting.effectiveRows;
                }))
                continue;

            const auto found =
                std::find_if(record->postings.begin(), record->postings.end(),
                             [&](const auto &value) { return value.postingID == posting.postingID; });
            if (found != record->postings.end())
                *found = posting;
            else
                record->postings.push_back(posting);
        }
    }

    exported.clear();
    ++demandPushBatchReplans;

    if (partialInput)
    {
        // An input mixed invalid and surviving members: abort and rebuild from the observations.
        manager->AbortPending();
        ++transactionAborts;

        for (const auto &record : pending.demandMembers)
            if (record->stage != DemandStage::Settled)
                record->retryAfter = std::chrono::steady_clock::now();

        ClearPending();
        return false;
    }

    // Phase 4: narrow to the surviving inputs; if nothing is left, abort and requeue.
    const std::vector<ResidencyResult> narrowed = manager->NarrowPendingPromotions(survivors);
    if (!manager->HasPending())
    {
        ++transactionAborts;

        const bool backendFailure = std::any_of(narrowed.begin(), narrowed.end(), [](const auto &result) {
            return result.status == ResidencyStatus::BackendFailure;
        });

        for (std::size_t member = 0; member < pending.demandMembers.size(); ++member)
        {
            const auto &record = pending.demandMembers[member];
            if (record->stage == DemandStage::Settled)
                continue;

            if (backendFailure)
                SettleDemand(record, true);
            else
            {
                record->soloBatch = true;
                record->retryAfter = std::chrono::steady_clock::now() + std::chrono::milliseconds(1);
            }
        }

        ClearPending();
    }

    return false;
}

} // namespace RVECTOR
} // namespace SPTAG
