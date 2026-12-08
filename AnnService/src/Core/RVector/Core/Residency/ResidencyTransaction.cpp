// Residency publication transaction: BeginPublish, failure handling, Advance() and Commit().
#include "src/Core/RVector/Core/Residency/ResidencyImpl.h"

namespace SPTAG
{
namespace RVECTOR
{

// Starts publishing the proposed rows `next`. Nothing is uploaded here; the transaction goes to
// `pending` and the proposed generation (generation + 1) is returned.
ResidencyResult Residency::Impl::BeginPublish(std::deque<std::shared_ptr<OwnedRow>> next,
                                                                  std::shared_ptr<const void> sourceOwner,
                                                                  std::uint64_t changedRow,
                                                                  std::uint64_t firstNewGeneration)
{
    if (pending)
        throw std::logic_error("A resident publication is already pending");

    Observe(config.observation, &ObservationCollector::publicationAttempts);
    if (generation == (std::numeric_limits<std::uint64_t>::max)())
        return Failure(ResidencyStatus::GenerationOverflow, "Epoch generation overflow");

    auto transaction = std::make_unique<ResidencyTransaction>();

    // Timing off skips the clock reads; traffic counts stay.
    if (config.observation->timingEnabled)
    {
        transaction->started = std::chrono::steady_clock::now();
    }

    transaction->baseGeneration = generation;
    transaction->changedRow = changedRow;
    transaction->firstNewGeneration = firstNewGeneration;

    // Phase 1: epoch descriptor budgets, before any upload or allocation.
    Mutation &mutation = transaction->mutation;
    mutation = PrepareMutation(next);
    if (mutation.totals.seeds > config.maxEpochSeeds || mutation.totals.candidates > config.maxEpochCandidates)
        throw std::length_error("Epoch seed/candidate descriptor budget exhausted");
    if (mutation.totals.segments > config.maxEpochSegments)
        throw std::length_error("Epoch segment descriptor budget exhausted");

    // Phase 2: preflight peak usage of the proposed set plus live old allocations.
    const ResidencyStats usage = Measure(&mutation, true);
    std::uint64_t peakBeforeMetadata = usage.liveSegmentBytes;
    if (!AddBytes(usage.liveMetadataBytes, peakBeforeMetadata) || peakBeforeMetadata >= config.cacheBytes ||
        usage.retiredBytes > config.retiredBytes || usage.liveEpochs >= config.maxLiveEpochs)
    {
        return Failure(ResidencyStatus::BudgetDenied,
                       "Current/old-reader segment and epoch budget is occupied");
    }

    if (usage.liveMetadataBytes >= config.metadataBytes)
        return Failure(ResidencyStatus::BudgetDenied, "Live epoch metadata reservation is occupied");

    // Metadata budget: min(cacheBytes - peak, metadataBytes - live metadata).
    transaction->metadataBudget =
        (std::min)(config.cacheBytes - peakBeforeMetadata, config.metadataBytes - usage.liveMetadataBytes);

    // Phase 3: lifetime storage before DMA; an allocation failure leaves the old epoch intact.
    std::shared_ptr<EpochLifetime> &lifetime = transaction->lifetime;
    lifetime = std::make_shared<EpochLifetime>();
    lifetime->source = std::move(sourceOwner);
    {
        // Owner lists of the new epoch: its rows and every surviving or added posting.
        lifetime->rows = next;
        lifetime->postingOwners.reserve(mutation.activePostings);
        for (const auto &entry : postingDirectory)
        {
            if (!mutation.removedOwners.count(entry.second.get()))
                lifetime->postingOwners.push_back(entry.second);
        }

        for (const auto &owner : mutation.addedOwners)
            lifetime->postingOwners.push_back(owner);

        // One physical owner per CID: check the list size.
        if (lifetime->postingOwners.size() != mutation.activePostings)
            throw std::logic_error("Proposed resident owner-list cardinality mismatch");
        if (!CheckedPostingMultiply(lifetime->postingOwners.capacity(), sizeof(std::shared_ptr<OwnedPosting>),
                                    lifetime->postingOwnerListBytes))
            throw std::overflow_error("Resident host owner-list charge overflow");

        Observe(config.observation, &ObservationCollector::ownerListBuildCount);
    }

    epochs.reserve(epochs.size() + 1);
    transaction->next = std::move(next);

    // Phase 4: one upload entry per new segment; shared and completed owners are skipped.
    for (const auto &owner : mutation.addedOwners)
        for (auto &segment : owner->segments)
            if (!segment.allocation.owner)
                transaction->uploads.push_back(&segment);

    transaction->uploadOperations.resize(transaction->uploads.size());
    transaction->uploadReady.assign(transaction->uploads.size(), false);
    transaction->uploadFailed.assign(transaction->uploads.size(), false);

    pending = std::move(transaction);
    return {ResidencyStatus::Published, changedRow, generation + 1, {}};
}

// Fails all non-stale results; submitted operations are drained first (AbortDrain), otherwise
// the phase is Failed at once.
void Residency::Impl::FailPending(ResidencyStatus status, const std::string &reason,
                                  bool postingArenaPlacementFailure)
{
    ResidencyResult failure = Failure(status, reason);

    // Every failed result carries the cause, so Control can tell a placement failure apart.
    failure.postingArenaPlacementFailure = postingArenaPlacementFailure;

    for (auto &result : pending->results)
    {
        // Excluded original candidates keep their stale outcome after narrowing.
        if (result.status != ResidencyStatus::StaleRow)
        {
            failure.rowGeneration = result.rowGeneration;
            result = failure;
        }
    }

    const bool submittedOperation =
        pending->epochOperation || std::any_of(pending->uploadOperations.begin(), pending->uploadOperations.end(),
                                               [](const auto &operation) { return static_cast<bool>(operation); });

    // Drain submitted copies on later turns instead of blocking Control in destructors.
    pending->phase =
        submittedOperation ? PublicationPhase::AbortDrain : PublicationPhase::Failed;
}

// Counts a failed upload once, attributed to the upload being submitted or awaited.
void Residency::Impl::RecordUploadFailure()
{
    Residency::Impl::ResidencyTransaction &transaction = *pending;
    if ((transaction.phase == PublicationPhase::UploadSubmit ||
         transaction.phase == PublicationPhase::UploadWait) &&
        transaction.activeUploadIndex < transaction.uploadFailed.size() &&
        !transaction.uploadFailed[transaction.activeUploadIndex])
    {
        transaction.uploadFailed[transaction.activeUploadIndex] = true;
        Observe(config.observation, &ObservationCollector::segmentUploadFailed);
    }
}

void Residency::Impl::RecordElapsed(QueryCacheObservationCounter sum, QueryCacheObservationCounter count,
                                              std::chrono::steady_clock::time_point begin) const
{
    // Wall-time samples are opt-in (like StageTimer); progress counters are not.
    if (!config.observation->timingEnabled)
    {
        return;
    }

    Observe(config.observation, sum, ElapsedNs(begin));
    Observe(config.observation, count);
}

// AbortDrain step: polls up to workQuantum uploads (round-robin) and the epoch operation, drops
// completed ones (an uncertain completion counts as failed); Failed and true once none remain.
bool Residency::Impl::AdvanceAbortDrain(ResidencyTransaction &transaction,
                                                  std::size_t workQuantum)
{
    const std::size_t count = transaction.uploadOperations.size();
    for (std::size_t checked = 0; checked < workQuantum && checked < count; ++checked)
    {
        const std::size_t index = transaction.pollCursor++ % count;
        auto &operation = transaction.uploadOperations[index];
        if (!operation)
            continue;

        try
        {
            if (!operation->Poll())
                continue;
            DeviceAllocation allocation = operation->TakeReady();

            Observe(config.observation, &ObservationCollector::segmentUploadCompleted);
            Observe(config.observation, &ObservationCollector::segmentBytesCompleted,
                    allocation.bytes);
        }
        catch (const std::exception &)
        {
            // Uncertain completion: the backend destructor quarantines its source and lease.
            if (!transaction.uploadFailed[index])
            {
                transaction.uploadFailed[index] = true;
                Observe(config.observation, &ObservationCollector::segmentUploadFailed);
            }
        }

        operation.reset();
    }

    if (transaction.epochOperation)
    {
        try
        {
            if (transaction.epochOperation->Poll())
            {
                transaction.epoch = transaction.epochOperation->TakeReady();
                transaction.epochOperation.reset();
            }
        }
        catch (const std::exception &)
        {
            transaction.epochOperation.reset();
        }
    }

    const bool operationsRemain =
        transaction.epochOperation ||
        std::any_of(transaction.uploadOperations.begin(), transaction.uploadOperations.end(),
                    [](const auto &operation) { return static_cast<bool>(operation); });
    if (!operationsRemain)
        transaction.phase = PublicationPhase::Failed;
    return !operationsRemain;
}

// UploadSubmit step: starts up to workQuantum uploads, about submissionBytes per call;
// UploadWait once all are submitted.
void Residency::Impl::SubmitUploads(ResidencyTransaction &transaction,
                                              std::size_t workQuantum,
                                              std::uint64_t submissionBytes)
{
    std::size_t submitted = 0;
    std::uint64_t submittedBytes = 0;

    while (transaction.submitCursor < transaction.uploads.size() && submitted++ < workQuantum)
    {
        const std::size_t index = transaction.submitCursor;
        transaction.activeUploadIndex = index;
        residency_detail::OwnedSegment &segment = *transaction.uploads[index];

        // Bound by count and bytes, but let an oversized first segment through.
        if (submittedBytes && segment.descriptor.segmentBytes >
                                  submissionBytes - (std::min)(submittedBytes, submissionBytes))
            break;

        ++transaction.submitCursor;
        submittedBytes += segment.descriptor.segmentBytes;

        Observe(config.observation, &ObservationCollector::segmentUploadAttempts);
        transaction.uploadOperations[index] =
            config.beginOwnedUpload(config.device, segment.pendingUpload);
        if (!transaction.uploadOperations[index])
            throw std::runtime_error("Segment submission returned no operation");
    }

    // All submitted; wait for completion next.
    if (transaction.submitCursor == transaction.uploads.size())
        transaction.phase = PublicationPhase::UploadWait;
}

// UploadWait step: polls up to workQuantum uploads round-robin; a completed upload installs its
// READY allocation and drops the decoded host source. MetadataSubmit once all are ready.
void Residency::Impl::PollUploads(ResidencyTransaction &transaction,
                                            std::size_t workQuantum)
{
    const std::size_t count = transaction.uploads.size();

    // Round-robin cursor, so one delayed segment cannot starve later ones.
    for (std::size_t checked = 0; checked < workQuantum && checked < count; ++checked)
    {
        const std::size_t index = transaction.pollCursor++ % count;
        if (transaction.uploadReady[index])
            continue;
        auto &operation = transaction.uploadOperations[index];
        transaction.activeUploadIndex = index;
        if (operation && !operation->Poll())
            continue;

        residency_detail::OwnedSegment &segment = *transaction.uploads[index];
        if (operation)
            segment.allocation = operation->TakeReady();
        if (!segment.allocation.data || !segment.allocation.owner ||
            segment.allocation.bytes != segment.descriptor.segmentBytes)
            throw std::runtime_error("Upload returned incomplete READY ownership");

        segment.descriptor.data = segment.allocation.data;
        segment.pendingUpload.reset();
        operation.reset();
        transaction.uploadReady[index] = true;
        ++transaction.readyUploads;

        Observe(config.observation, &ObservationCollector::segmentUploadCompleted);
        Observe(config.observation, &ObservationCollector::segmentBytesCompleted,
                segment.allocation.bytes);
    }

    if (transaction.readyUploads == count)
        transaction.phase = PublicationPhase::MetadataSubmit;
}

// MetadataSubmit step: builds the GPU epoch input and starts config.beginEpochFactory.
void Residency::Impl::SubmitMetadata(ResidencyTransaction &transaction)
{
    GpuEpochInput input = BuildInput(transaction.next, transaction.lifetime, generation + 1, transaction.mutation);
    transaction.expectedRecencyView = input.recencyView;
    transaction.epochOperation = config.beginEpochFactory(
        std::move(input), transaction.metadataBudget, currentEpoch);
    if (!transaction.epochOperation)
        throw std::runtime_error("Metadata submission returned no operation");
    transaction.phase = PublicationPhase::MetadataWait;
}

// MetadataWait step: once the builder is ready, validates its result, rechecks the peak and
// reserves the recency sequence. True when terminal (Ready, or Failed via FailPending);
// exceptions fail the transaction in Advance().
bool Residency::Impl::PollMetadata(ResidencyTransaction &transaction)
{
    if (transaction.epochOperation)
    {
        if (!transaction.epochOperation->Poll())
            return false;
        transaction.epoch = transaction.epochOperation->TakeReady();
        transaction.epochOperation.reset();
    }

    // The result must match this transaction's budget, lifetime, generation and recency rows.
    const std::shared_ptr<const GpuEpoch> &epoch = transaction.epoch;
    const std::shared_ptr<const RecencyView> &expected = transaction.expectedRecencyView;
    if (!epoch || epoch->NewMetadataBytes() > transaction.metadataBudget ||
        epoch->Input().persistentSegmentOwner.get() != transaction.lifetime.get() ||
        epoch->Input().epochGeneration != transaction.baseGeneration + 1 ||
        epoch->Input().recencyView != expected ||
        epoch->Input().rows.size() != expected->rows.size())
        throw std::runtime_error("Epoch factory violated budget/lifetime ownership");

    for (std::size_t index = 0; index < epoch->Input().rows.size(); ++index)
    {
        const auto &descriptor = epoch->Input().rows[index];
        const auto &cell = expected->rows[index];
        if (descriptor.active != static_cast<bool>(cell) ||
            (cell && descriptor.generation != cell->rowGeneration))
            throw std::runtime_error("Epoch factory violated recency row identity");
    }

    transaction.lifetime->metadataBytes = epoch->MetadataBytes();
    transaction.lifetime->epoch = epoch;

    // Readers may have pinned the base meanwhile: recheck the peak with the actual metadata.
    // The candidate is not live yet, so the live totals hold only its shared bytes.
    const std::uint64_t newMetadataBytes = epoch->NewMetadataBytes();
    const ResidencyStats latestUsage = Measure(&transaction.mutation, true);
    std::uint64_t latestPeak = latestUsage.liveSegmentBytes;
    const bool peakValid =
        AddBytes(latestUsage.liveMetadataBytes, latestPeak) && AddBytes(newMetadataBytes, latestPeak);
    if (!peakValid || latestPeak > config.cacheBytes || latestUsage.retiredBytes > config.retiredBytes ||
        latestUsage.liveEpochs >= config.maxLiveEpochs ||
        newMetadataBytes >
            config.metadataBytes - (std::min)(latestUsage.liveMetadataBytes, config.metadataBytes))
    {
        FailPending(ResidencyStatus::BudgetDenied,
                    "Publication peak changed while completion was pending");
        return true;
    }

    if (transaction.firstNewGeneration)
    {
        std::uint64_t insertionSequence = 0;

        // Reserve the only fallible commit resource first; touches only the new rows' cells.
        if (!recencyClock->TryReserve(insertionSequence))
        {
            FailPending(ResidencyStatus::GenerationOverflow, "Recency sequence exhausted");
            return true;
        }

        for (const auto &row : transaction.next)
            if (row->generation >= transaction.firstNewGeneration)
                QueryCacheRecencyTouch(*row->recency, insertionSequence);
    }

    // Drop expired entries from the weak certificate list.
    certificates.erase(
        std::remove_if(certificates.begin(), certificates.end(), [](const auto &weak) { return weak.expired(); }),
        certificates.end());

    transaction.phase = PublicationPhase::Ready;
    return true;
}

// One bounded step (workQuantum operations, about submissionBytes of uploads): UploadSubmit ->
// UploadWait -> MetadataSubmit -> MetadataWait -> Ready, or AbortDrain -> Failed after an error.
// True when terminal; any phase exception fails the transaction here.
bool Residency::Impl::Advance(std::size_t workQuantum, std::uint64_t submissionBytes)
{
    if (!pending)
        throw std::logic_error("No resident publication is pending");
    Residency::Impl::ResidencyTransaction &transaction = *pending;
    if (transaction.phase == PublicationPhase::Ready ||
        transaction.phase == PublicationPhase::Failed)
        return true;

    // Invalid bounds throw before the try block, leaving the transaction unchanged.
    if (!workQuantum)
        throw std::invalid_argument("Publication work quantum must be positive");
    if (!submissionBytes)
        throw std::invalid_argument("Publication submission bytes must be positive");

    try
    {
        if (transaction.phase == PublicationPhase::AbortDrain)
            return AdvanceAbortDrain(transaction, workQuantum);

        if (transaction.phase == PublicationPhase::UploadSubmit)
        {
            SubmitUploads(transaction, workQuantum, submissionBytes);
            return false;
        }

        if (transaction.phase == PublicationPhase::UploadWait)
        {
            PollUploads(transaction, workQuantum);
            return false;
        }

        // Every epoch is built by config.beginEpochFactory (the Runtime installs the CUDA one).
        if (transaction.phase == PublicationPhase::MetadataSubmit)
        {
            SubmitMetadata(transaction);
            return false;
        }

        return PollMetadata(transaction);
    }
    catch (const PostingArenaPlacementError &error)
    {
        // No arena place for an upload: marked separately because evicting rows can fix it,
        // unlike the capacity denials below.
        RecordUploadFailure();
        FailPending(ResidencyStatus::BudgetDenied, error.what(), true);
    }
    catch (const std::length_error &error)
    {
        RecordUploadFailure();
        FailPending(ResidencyStatus::BudgetDenied, error.what());
    }
    catch (const std::exception &error)
    {
        RecordUploadFailure();
        FailPending(ResidencyStatus::BackendFailure, error.what());
    }

    return transaction.phase == PublicationPhase::Failed;
}

void Residency::Impl::Commit()
{
    Residency::Impl::ResidencyTransaction &transaction = *pending;
    if (transaction.phase != PublicationPhase::Ready || transaction.baseGeneration != generation)
        throw std::logic_error("Resident commit lacks READY ownership or frozen base");

    // Replace only the touched CID nodes; prepared node handles need no allocation.
    for (const auto cid : transaction.mutation.touched)
    {
        // Clear the old owner's flag before flagging the new one (possibly the same object).
        const auto previous = postingDirectory.find(cid);
        if (previous != postingDirectory.end())
            previous->second->inDirectory = false;
        postingDirectory.erase(cid);
        reverseRows.erase(cid);

        if (!transaction.mutation.reverseNodes.at(cid).empty())
        {
            const auto inserted = postingDirectory.insert(transaction.mutation.directoryNodes.extract(cid));
            inserted.position->second->inDirectory = true;
            reverseRows.insert(transaction.mutation.reverseNodes.extract(cid));
        }
    }

    // Non-owning generation directory, changed only here from prepared nodes (no allocation).
    for (const auto removed : transaction.mutation.removedGenerations)
        rowDirectory.erase(removed);

    while (!transaction.mutation.rowNodes.empty())
    {
        auto node = transaction.mutation.rowNodes.extract(transaction.mutation.rowNodes.begin());
        rowDirectory.erase(node.key());
        rowDirectory.insert(std::move(node));
    }

    // Vacated cache rows return to the free list; re-occupied ones leave it.
    for (const auto cacheRow : transaction.mutation.changedCacheRows)
    {
        if (transaction.mutation.freeCacheRowNodes.count(cacheRow))
            freeCacheRows.insert(transaction.mutation.freeCacheRowNodes.extract(cacheRow));
        else
            freeCacheRows.erase(cacheRow);
    }

    epochs.erase(std::remove_if(epochs.begin(), epochs.end(), [](const auto &weak) { return weak.expired(); }),
                 epochs.end());
    epochs.push_back(transaction.lifetime);

    // Switch only after all fallible work; reader-held epochs keep the old lifetime alive.
    rows.swap(transaction.next);

    // Seed coordinates were only needed for certification; published rows keep the head IDs.
    if (transaction.firstNewGeneration)
    {
        for (const auto &row : rows)
        {
            if (row->generation >= transaction.firstNewGeneration)
                row->seedCoordinates.reset();
        }
    }

    activeTotals = transaction.mutation.totals;
    activeSegmentBytes = transaction.mutation.segmentBytes;
    currentEpoch = std::move(transaction.epoch);

    for (const auto &posting : transaction.mutation.addedOwners)
        if (const auto certificate = posting->certificate.lock())
            certificate->wasPublished = true;

    currentLifetime = std::move(transaction.lifetime);
    ++generation;

    Observe(config.observation, &ObservationCollector::publicationCompleted);
    SPTAGLIB_LOG(Helper::LogLevel::LL_Debug,
                 "QueryCache immutable epoch published: epoch=%llu row=%llu rows=%zu "
                 "postings=%zu metadataBytes=%llu\n",
                 static_cast<unsigned long long>(generation),
                 static_cast<unsigned long long>(transaction.changedRow), rows.size(), postingDirectory.size(),
                 static_cast<unsigned long long>(currentLifetime->metadataBytes));

    // Row-generation clock.
    nextRowGeneration += transaction.generationAdvance;
    if (transaction.explicitEviction)
        Observe(config.observation, &ObservationCollector::explicitRemovedRows, transaction.removedRows);
    else
        Observe(config.observation, &ObservationCollector::lruRemovedRows, transaction.removedRows);
}

} // namespace RVECTOR
} // namespace SPTAG
