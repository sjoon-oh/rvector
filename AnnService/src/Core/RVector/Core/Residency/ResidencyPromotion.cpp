// Residency promotion: BeginPromoteBatch, prepared-promotion batches and narrowing.
#include "src/Core/RVector/Core/Residency/ResidencyImpl.h"

namespace SPTAG
{
namespace RVECTOR
{

// Wraps each input in an immutable shared owner so a later replan can retry the same inputs.
std::vector<ResidencyResult> Residency::BeginPromoteBatch(
    std::vector<PromotionInput> inputs)
{
    std::vector<std::shared_ptr<const PromotionInput>> owners;
    owners.reserve(inputs.size());
    for (auto &input : inputs)
        owners.push_back(std::make_shared<const PromotionInput>(std::move(input)));
    return BeginPreparedPromotionBatch(owners);
}

// Starts one atomic promotion transaction: validate, retire LRU victims beyond maxRows, stage rows
// and posting owners, assign cache rows, BeginPublish. On failure every input gets the same status
// and nothing stays pending.
std::vector<ResidencyResult> Residency::BeginPreparedPromotionBatch(
    const std::vector<std::shared_ptr<const PromotionInput>> &inputs)
{
    Residency::Impl &state = *m_impl;
    if (state.pending)
        throw std::logic_error("A resident publication is already pending");
    if (inputs.empty())
        return {};

    const auto reject = [&](ResidencyStatus status, const std::string &reason) {
        // Atomic batch: every input gets the same rollback status.
        return std::vector<ResidencyResult>(inputs.size(), state.Failure(status, reason));
    };

    if (inputs.size() > state.config.maxRows)
        return reject(ResidencyStatus::InvalidInput, "Promotion batch exceeds final resident row capacity");
    if (inputs.size() > (std::numeric_limits<std::uint64_t>::max)() - state.nextRowGeneration)
        return reject(ResidencyStatus::GenerationOverflow, "Row generation overflow");

    try
    {
        // Phase 1: validate the whole batch before allocating or choosing victims. The first
        // input's source owner pins the posting source (all inputs of a runtime share it).
        if (std::any_of(inputs.begin(), inputs.end(), [](const auto &owner) { return !owner; }))
            return reject(ResidencyStatus::InvalidInput, "Null prepared promotion owner");

        const std::shared_ptr<const void> sourceOwner = inputs.front()->sourceOwner;
        std::vector<std::shared_ptr<const void>> workingOwners;
        workingOwners.reserve(inputs.size());
        for (const auto &input : inputs)
        {
            // Each input owns its lease and decoded sources until the pending transaction drains.
            workingOwners.push_back(input);
        }

        std::uint64_t inputBytes = 0;
        for (const auto &inputOwner : inputs)
        {
            const PromotionInput &input = *inputOwner;

            // A seed owner must match the cache dtype and dimension; a null owner means no seeds.
            if (input.seeds && !QueryCacheSeedOwnerValid(input.seeds, state.config.valueType, state.config.dimension))
                return reject(ResidencyStatus::InvalidInput, "Invalid shared seed owner");
            const std::vector<SizeType> &seedIDs = QueryCacheSeedIDs(input.seeds);
            if (input.valueType != state.config.valueType || input.dimension != state.config.dimension ||
                !input.sourceOwner ||
                input.representative.size() != GpuVectorBytes(input.valueType, input.dimension) ||
                !std::isfinite(input.radiusSquared) || input.postings.empty() ||
                input.postings.size() > state.config.maxCandidatesPerRow ||
                input.basePostingCount > input.postings.size() ||
                seedIDs.size() > state.config.maxSeedsPerRow)
                return reject(ResidencyStatus::InvalidInput, "Invalid typed promotion input");
            if (!QueryCacheSeedCoordinatesValid(input.seeds, input.seedCoordinates.get(),
                                                input.valueType, input.dimension))
                return reject(ResidencyStatus::InvalidInput, "Incomplete typed seed coordinates");

            const std::uint64_t seedBytes = input.seedCoordinates ? input.seedCoordinates->size() : 0;
            if (!AddBytes(seedBytes, inputBytes))
                return reject(ResidencyStatus::BudgetDenied, "Owned promotion size overflow");
            for (const auto &posting : input.postings)
            {
                for (const auto &segment : posting.segments)
                {
                    // Preflight retained bytes (a missing owner fails at certification).
                    const std::size_t segmentBytes = segment.data ? segment.data->size() : 0;
                    if (!AddBytes(segmentBytes, inputBytes) || inputBytes > state.config.cacheBytes)
                        return reject(ResidencyStatus::BudgetDenied,
                                      "Owned promotion input exceeds bounded segment bytes");
                }
            }
        }

        // Phase 2: start from the current rows; drop LRU victims if the batch exceeds maxRows.
        std::deque<std::shared_ptr<OwnedRow>> next = state.rows;

        // Iterate the free set in place; only this batch's retired cache rows are copied.
        auto freeCacheRow = state.freeCacheRows.begin();
        std::set<std::size_t> retiredCacheRows;

        // Rows beyond maxRows must be removed, oldest last use first.
        const std::size_t requiredRows = next.size() + inputs.size();
        const std::size_t removed = requiredRows > state.config.maxRows ? requiredRows - state.config.maxRows : 0;
        if (removed)
        {
            Observe(state.config.observation, &ObservationCollector::lruVictimSelectionCount);
            Observe(state.config.observation, &ObservationCollector::lruVictimRowsObserved, next.size());

            struct Victim
            {
                std::uint64_t lastUse;
                std::uint64_t generation;
            };

            std::vector<Victim> candidates;
            candidates.reserve(next.size());

            // Read each lastUse once: a concurrent hit cannot rescue a victim or break the sort.
            for (const auto &row : next)
                candidates.push_back(
                    {row->recency->lastUse.load(std::memory_order_relaxed), row->generation});

            // A batch larger than the cache cannot be placed even after removing every row.
            if (candidates.size() < removed)
                return reject(ResidencyStatus::BudgetDenied,
                              "Row capacity exceeded; insufficient LRU candidates");

            // The checked candidate count keeps the middle iterator in range.
            std::partial_sort(candidates.begin(), candidates.begin() + removed, candidates.end(),
                              [](const Victim &left, const Victim &right) {
                                  return left.lastUse < right.lastUse ||
                                         (left.lastUse == right.lastUse && left.generation < right.generation);
                              });

            std::set<std::uint64_t> victims;
            for (std::size_t index = 0; index < removed; ++index)
                victims.insert(candidates[index].generation);

            // Remove victims in place; new rows and survivor order stay unchanged.
            next.erase(std::remove_if(next.begin(), next.end(),
                                      [&](const auto &row) {
                                          if (!victims.count(row->generation))
                                              return false;
                                          retiredCacheRows.insert(row->cacheRow);
                                          return true;
                                      }),
                       next.end());
        }

        // Phase 3: stage each input as an OwnedRow; a CID staged earlier in the batch is shared.
        std::map<SizeType, std::shared_ptr<OwnedPosting>> stagedPostings;
        std::vector<ResidencyResult> results(inputs.size());
        for (std::size_t index = 0; index < inputs.size(); ++index)
        {
            const PromotionInput &input = *inputs[index];
            OwnedRow row;

            // A replan reuses the originally proposed generations; otherwise they are consecutive.
            row.generation = state.plannedRowGenerations.empty() ? state.nextRowGeneration + index
                                                                 : state.plannedRowGenerations.at(index);
            row.recency = std::make_shared<RecencyCell>(row.generation);

            // The representative is copied; posting owners stay shared.
            row.representative = input.representative;
            row.seeds = input.seeds;
            row.seedCoordinates = input.seedCoordinates;
            if (!row.seeds)
            {
                // A row without seeds gets an empty seed owner (one owner type for every row).
                auto seeds = std::make_shared<SeedData>();
                seeds->valueType = input.valueType;
                seeds->dimension = input.dimension;
                row.seeds = std::move(seeds);
            }

            row.radiusSquared = input.radiusSquared;

            // Certify the seeds into a local lease; a throw releases those certified so far.
            auto seedLease = std::make_shared<CanonicalVidLease>(state.canonicalTable);
            seedLease->Reserve(row.seeds->seedIDs.size());

            // Seed coordinates are packed, one vector (dimension x element size) each.
            const std::size_t vectorBytes = GpuVectorBytes(state.config.valueType, state.config.dimension);
            for (std::size_t seed = 0; seed < row.seeds->seedIDs.size(); ++seed)
                state.CertifyVector(*seedLease, row.seeds->seedIDs[seed],
                                    row.seedCoordinates->data() + seed * vectorBytes);
            row.canonicalSeeds = std::move(seedLease);

            std::set<SizeType> seen;
            for (const auto &posting : input.postings)
            {
                if (!seen.insert(posting.postingID).second)
                    throw std::invalid_argument("Duplicate Posting candidate within one row");
                std::shared_ptr<OwnedPosting> owner = state.PreparePosting(posting, &stagedPostings);
                stagedPostings.emplace(posting.postingID, owner);
                row.postings.push_back(std::move(owner));
            }

            // Cache row: the smaller of the lowest retired and the lowest free cache row.
            const bool takeRetired =
                !retiredCacheRows.empty() && (freeCacheRow == state.freeCacheRows.end() ||
                                              *retiredCacheRows.begin() < *freeCacheRow);
            if (takeRetired)
            {
                row.cacheRow = *retiredCacheRows.begin();
                retiredCacheRows.erase(retiredCacheRows.begin());
            }
            else
            {
                if (freeCacheRow == state.freeCacheRows.end())
                    throw std::logic_error("Resident free cache row directory exhausted");
                row.cacheRow = *freeCacheRow++;
            }

            // New route rows are all base; a restored snapshot row keeps its saved split.
            row.basePostingCount =
                input.basePostingCount ? input.basePostingCount : row.postings.size();
            row.totals.seeds = row.seeds->seedIDs.size();
            row.totals.candidates = row.postings.size();
            for (const auto &posting : row.postings)
                Impl::ChangeTotal(row.totals.segments, posting->segments.size(), true);

            results[index].rowGeneration = row.generation;
            next.push_back(std::make_shared<OwnedRow>(std::move(row)));
        }

        // Publish: one segment union, old-reader peak check, READY wait, one directory commit.
        const ResidencyResult publication =
            state.BeginPublish(std::move(next), sourceOwner, state.nextRowGeneration, state.nextRowGeneration);
        if (publication.status != ResidencyStatus::Published)
            return std::vector<ResidencyResult>(inputs.size(), publication);

        for (auto &result : results)
        {
            result.status = ResidencyStatus::Published;
            result.epochGeneration = publication.epochGeneration;
        }

        // Keep input owners, results and new rows pending, so a later narrowing can restore them.
        state.pending->workingOwners = std::move(workingOwners);
        state.pending->results = results;
        state.pending->generationAdvance = inputs.size();
        state.pending->removedRows = removed;
        for (const auto &row : state.pending->next)
            if (row->generation >= state.nextRowGeneration)
                state.pending->promotionRows.push_back(row);

        return results;
    }
    catch (const std::invalid_argument &error)
    {
        AbortPending();
        return reject(ResidencyStatus::InvalidInput, error.what());
    }
    catch (const std::length_error &error)
    {
        AbortPending();
        return reject(ResidencyStatus::BudgetDenied, error.what());
    }
    catch (const std::exception &error)
    {
        AbortPending();
        return reject(ResidencyStatus::BackendFailure, error.what());
    }
}

// Replans after Control's revalidation withdrew some candidates: survivors keep READY tokens, the
// proposal is aborted and rebuilt with the original row generations, and withdrawn candidates
// report StaleRow. Results keep the original indices.
std::vector<ResidencyResult> Residency::NarrowPendingPromotions(
    const std::vector<std::size_t> &survivingIndices)
{
    Residency::Impl &state = *m_impl;
    if (!state.pending || state.pending->phase != PublicationPhase::Ready ||
        state.pending->promotionRows.empty())
        throw std::logic_error("Narrowing requires a READY promotion proposal");

    // Drop expired weak tokens so repeated replans do not grow the tracker.
    state.readyTokens.erase(std::remove_if(state.readyTokens.begin(), state.readyTokens.end(),
                                           [](const auto &weak) { return weak.expired(); }),
                            state.readyTokens.end());

    // Copies: the proposal must stay intact until AbortPending() (a survivor check may throw).
    std::vector<std::shared_ptr<OwnedRow>> originalRows = state.pending->promotionRows;
    std::vector<std::shared_ptr<const void>> workingOwners = state.pending->workingOwners;
    std::vector<ResidencyResult> outcomes = state.pending->results;
    const std::size_t generationAdvance = state.pending->generationAdvance;
    const std::shared_ptr<const void> sourceOwner = state.pending->lifetime->source;

    std::set<std::size_t> selected;
    std::vector<PromotionInput> inputs;
    std::vector<std::uint64_t> rowGenerations;
    inputs.reserve(survivingIndices.size());
    rowGenerations.reserve(survivingIndices.size());
    for (const auto index : survivingIndices)
    {
        if (index >= originalRows.size() || !originalRows[index] || !selected.insert(index).second ||
            outcomes[index].status != ResidencyStatus::Published)
            throw std::invalid_argument("Invalid original promotion survivor index");

        const auto &row = *originalRows[index];
        PromotionInput input;
        input.valueType = state.config.valueType;
        input.dimension = state.config.dimension;
        input.sourceOwner = sourceOwner;
        input.promotionWorkingOwner = workingOwners.at(index);
        input.representative = row.representative;
        input.radiusSquared = row.radiusSquared;
        input.seeds = row.seeds;
        input.seedCoordinates = row.seedCoordinates;

        for (const auto &posting : row.postings)
        {
            // READY tokens reuse completed segments: no second upload or decode.
            HostPosting host;
            host.postingID = posting->postingID;
            host.effectiveRows = posting->effectiveRows;
            host.readyToken = Impl::TokenForCertificate(state.CertificateFor(posting, sourceOwner));
            state.readyTokens.push_back(host.readyToken);
            input.postings.push_back(std::move(host));
        }

        rowGenerations.push_back(row.generation);
        inputs.push_back(std::move(input));
    }

    for (std::size_t index = 0; index < outcomes.size(); ++index)
        if (!selected.count(index))
        {
            originalRows[index].reset();
            outcomes[index] = {ResidencyStatus::StaleRow, outcomes[index].rowGeneration, state.generation,
                               "Promotion withdrawn by latest policy validation"};
        }

    // Release prepared metadata before recomputing peak admission; the tokens keep the owners.
    AbortPending();
    Observe(state.config.observation, &ObservationCollector::publicationReplanCount);

    if (inputs.empty())
        return outcomes;

    // The replan reuses the original proposed row generations.
    state.plannedRowGenerations = std::move(rowGenerations);
    std::vector<ResidencyResult> replanned;
    try
    {
        replanned = BeginPromoteBatch(std::move(inputs));
    }
    catch (...)
    {
        state.plannedRowGenerations.clear();
        throw;
    }

    state.plannedRowGenerations.clear();
    for (std::size_t index = 0; index < survivingIndices.size(); ++index)
        outcomes[survivingIndices[index]] = replanned[index];

    if (state.pending)
    {
        // Keep the original reservation owners for the rest of the transaction; Control settles
        // the rejected siblings.
        state.pending->workingOwners = std::move(workingOwners);
        state.pending->results = outcomes;
        state.pending->promotionRows = std::move(originalRows);
        state.pending->generationAdvance = generationAdvance;
    }

    return outcomes;
}

} // namespace RVECTOR
} // namespace SPTAG
