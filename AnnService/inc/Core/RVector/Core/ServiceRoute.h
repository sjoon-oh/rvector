// Batch request, posting search data and CPU result types shared by Service and CpuEvaluator.
#pragma once

#include "inc/Core/RVector/Gpu/PostingTypes.h"
#include "inc/Core/RVector/Gpu/PqRowSelection.h"
#include "inc/Core/RVector/Posting/PostingPlan.h"
#include "inc/Core/RVector/Core/CompletionSignal.h"
#include "inc/Core/RVector/Core/Promotion/PromotionCapture.h"
#include "inc/Core/RVector/Core/Residency.h"
#include "inc/Core/RVector/Core/RouteData.h"
#include "inc/Core/RVector/Core/SearchSettings.h"
#include "inc/Core/RVector/Core/TransitionContract.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <memory>
#include <vector>

namespace SPTAG
{
namespace RVECTOR
{

// One client batch for Service::TrySubmit. Acceptance moves `queries` into the service; a
// rejection leaves the request unchanged.
struct BatchRequest
{
    SearchSettings settings;

    // Query rows (see QueryBlock).
    std::shared_ptr<QueryBlock> queries;

    // Shared across Runtime chunks. Settles the promise; accepted children keep their owners
    // until drain.
    std::shared_ptr<std::atomic<bool>> cancellation;

    // Optional: notified after the promise settles, to wake on whichever request finishes first.
    std::shared_ptr<CompletionSignal> completionSignal;
};

// Builds a row's immutable posting search data, published once as a shared read-only owner.
// `rowCoverage` (null = no cut) is the route's row part, inside the required coverage, and
// `rowSeedCount` counts its leading seeds. Throws std::invalid_argument when a coverage cannot be
// normalized (at most maxRanges ranges) or the seed shape is wrong.
inline std::shared_ptr<const PostingSearchData> MakePostingSearchData(
    std::shared_ptr<const void> sourceOwner, const PostingRowRangeList &requiredCoverage,
    std::vector<BasicResult> rawHeads, std::vector<SizeType> seedIDs,
    std::vector<SizeType> seedHeadIDs, std::vector<unsigned char> seedVectors,
    VectorValueType type, int dimension, std::size_t maxRanges,
    const PostingRowRangeList *rowCoverage = nullptr, std::size_t rowSeedCount = 0)
{
    // Canonical coverage: later subtraction and comparison need no second pass.
    PostingRowRangeList normalized;
    if (NormalizePostingCoverage(requiredCoverage, maxRanges, normalized) !=
        TransitionContractError::Success)
        throw std::invalid_argument("Invalid CPU route coverage");

    // Row part: a subset of the required coverage (row minus required is empty), seeds a prefix.
    PostingRowRangeList normalizedRow;
    if (rowCoverage)
    {
        PostingRowRangeList outside;
        if (NormalizePostingCoverage(*rowCoverage, maxRanges, normalizedRow) !=
                TransitionContractError::Success ||
            SubtractPostingCoverage(normalizedRow, normalized, maxRanges, outside) !=
                TransitionContractError::Success ||
            !outside.ranges.empty() || rowSeedCount > seedIDs.size())
            throw std::invalid_argument("Invalid CPU route row part");
    }

    const std::size_t seedCount = seedIDs.size();

    // Seeds get their own owner: a resident row keeps only them, not the rest of this data.
    auto seeds = std::make_unique<SeedData>();
    seeds->valueType = type;
    seeds->dimension = dimension;
    seeds->seedIDs = std::move(seedIDs);
    seeds->seedHeadIDs = std::move(seedHeadIDs);
    std::shared_ptr<const SeedData> sharedSeeds(std::move(seeds));

    const auto coordinates = std::make_shared<const SeedCoordinates>(std::move(seedVectors));
    if (!QueryCacheSeedOwnerValid(sharedSeeds, type, dimension) ||
        !QueryCacheSeedCoordinatesValid(sharedSeeds, coordinates.get(), type, dimension))
        throw std::invalid_argument("Invalid CPU route seed shape");

    // Publish once; no mutable alias escapes, so consumers can share it across threads.
    auto data = std::make_unique<PostingSearchData>();
    data->sourceOwner = std::move(sourceOwner);
    data->requiredCoverage = std::move(normalized);
    data->rawHeads = std::move(rawHeads);
    data->seeds = std::move(sharedSeeds);
    data->seedCoordinates = coordinates;

    // Without a cut, RowCoverage() is the required coverage and every seed belongs to the row.
    data->rowCut = rowCoverage != nullptr;
    data->rowCoverage = std::move(normalizedRow);
    data->rowSeedCount = rowCoverage ? rowSeedCount : seedCount;

    return std::shared_ptr<const PostingSearchData>(std::move(data));
}

// Seeds and coordinates of a new cached row: the first rowSeedCount seeds. Without a cut, or when
// it keeps every seed, the route's owners are shared. Called once per new row, not per query.
inline void QueryCacheRowSeeds(const PostingSearchData &data,
                               std::shared_ptr<const SeedData> &seeds,
                               std::shared_ptr<const SeedCoordinates> &coordinates)
{
    const std::size_t total = QueryCacheSeedIDs(data.seeds).size();
    if (!data.rowCut || data.rowSeedCount >= total)
    {
        seeds = data.seeds;
        coordinates = data.seedCoordinates;
        return;
    }

    // Copy the leading seed IDs and head IDs into a new owner.
    const std::size_t count = data.rowSeedCount;
    auto rowSeeds = std::make_shared<SeedData>();
    rowSeeds->valueType = data.seeds->valueType;
    rowSeeds->dimension = data.seeds->dimension;
    rowSeeds->seedIDs.assign(data.seeds->seedIDs.begin(), data.seeds->seedIDs.begin() + count);
    rowSeeds->seedHeadIDs.assign(data.seeds->seedHeadIDs.begin(),
                                 data.seeds->seedHeadIDs.begin() + count);

    // Leading coordinates; a missing block stays missing and promotion rejects it.
    std::shared_ptr<const SeedCoordinates> rowCoordinates;
    if (data.seedCoordinates)
    {
        const std::size_t width = GpuVectorBytes(rowSeeds->valueType, rowSeeds->dimension);
        const std::size_t bytes = (std::min)(count * width, data.seedCoordinates->size());
        rowCoordinates = std::make_shared<const SeedCoordinates>(
            data.seedCoordinates->begin(), data.seedCoordinates->begin() + bytes);
    }

    seeds = std::move(rowSeeds);
    coordinates = std::move(rowCoordinates);
}

// One native CPU evaluation of a row: canonical top-K plus its I/O volume.
struct CpuSearchResult
{
    // Sorted unique-before-K canonical branch; invalid padding is also accepted.
    std::vector<BasicResult> topK;

    // Postings covered by the GPU selection record were skipped (the GPU scored them), so topK
    // must be merged with the GPU results before it is complete.
    bool gpuMissCoverage = false;

    std::uint64_t scoredRows = 0;
    std::uint64_t readPipelineOperations = 0;
    std::uint64_t logicalReadBytes = 0;

    // Native Demand preserves original ordering/padding.
    bool nativeOrderedResult = false;
};

} // namespace RVECTOR
} // namespace SPTAG
