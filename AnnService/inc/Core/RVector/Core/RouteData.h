// Immutable route data of one query (seeds, coverage, head results) and its validators.
#pragma once

#include "inc/Core/RVector/Gpu/PostingTypes.h"
#include "inc/Core/RVector/Posting/PostingPlan.h"
#include "inc/Core/RVector/Core/TransitionContract.h"

#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace SPTAG::RVECTOR
{

// Seeds have their own lifetime: a resident row keeps none of the native route after preparation.
// Each seed has a vector ID (as in results) and a head ID (its place in the GPU head router).
struct SeedData
{
    // Value type and dimension of the source index.
    VectorValueType valueType = VectorValueType::Undefined;
    int dimension = 0;

    std::vector<SizeType> seedIDs;

    // One per seed, same order.
    std::vector<SizeType> seedHeadIDs;
};

// Host seed vectors, one per seed in order; only row promotion reads them (to certify seed IDs).
using SeedCoordinates = std::vector<unsigned char>;

// Seed IDs of the owner; empty without an owner.
inline const std::vector<SizeType> &QueryCacheSeedIDs(const std::shared_ptr<const SeedData> &owner) noexcept
{
    static const std::vector<SizeType> noSeeds;
    return owner ? owner->seedIDs : noSeeds;
}

// Seed head IDs of the owner; empty without an owner.
inline const std::vector<SizeType> &QueryCacheSeedHeadIDs(const std::shared_ptr<const SeedData> &owner) noexcept
{
    static const std::vector<SizeType> noSeedHeads;
    return owner ? owner->seedHeadIDs : noSeedHeads;
}

// True when type and dimension match and the GPU serves them, every seed has a head, and no ID is
// negative or padding.
inline bool QueryCacheSeedOwnerValid(const std::shared_ptr<const SeedData> &owner, VectorValueType type,
                                     int dimension) noexcept
{
    if (!owner || owner->valueType != type || owner->dimension != dimension ||
        !MakeGpuNumericContract(type, dimension).supported)
        return false;
    if (owner->seedHeadIDs.size() != owner->seedIDs.size())
        return false;

    for (const std::vector<SizeType> *ids : {&owner->seedIDs, &owner->seedHeadIDs})
    {
        for (const auto id : *ids)
            if (id < 0 || id == MaxSize)
                return false;
    }

    return true;
}

// True when `coordinates` (null: none) hold one vector per seed of `owner` (null: no seeds).
inline bool QueryCacheSeedCoordinatesValid(const std::shared_ptr<const SeedData> &owner,
                                           const SeedCoordinates *coordinates, VectorValueType type,
                                           int dimension) noexcept
{
    const std::size_t width = GpuVectorBytes(type, dimension);
    const std::size_t count = QueryCacheSeedIDs(owner).size();
    if (count > (std::numeric_limits<std::size_t>::max)() / width)
        return false;
    return (coordinates ? coordinates->size() : 0) == count * width;
}

// True when coverage is canonical: at most maxRanges non-empty ranges sorted by
// posting and start row, neither overlapping nor adjacent, with a consistent extent per posting.
inline bool QueryCacheCoverageIsNormalized(const PostingRowRangeList &coverage, std::size_t maxRanges) noexcept
{
    if (!maxRanges || coverage.ranges.size() > maxRanges)
        return false;
    
    const PostingRowRange *previous = nullptr;
    for (const auto &range : coverage.ranges)
    {
        // Checked in place: no empty, overlapping or adjacent ranges.
        if (range.postingID < 0 || range.postingID == MaxSize || range.beginRow >= range.endRow ||
            range.endRow > range.effectiveRows)
            return false;
        if (previous && (range.postingID < previous->postingID ||
                         (range.postingID == previous->postingID &&
                          (range.effectiveRows != previous->effectiveRows || range.beginRow <= previous->endRow))))
            return false;
        previous = &range;
    }

    return true;
}

// What one query's posting search needs: the posting source owner, the required coverage (one
// whole-posting range per posting to read), raw head results and optional seeds.
struct PostingSearchData
{
    std::shared_ptr<const void> sourceOwner;
    PostingRowRangeList requiredCoverage;
    std::vector<BasicResult> rawHeads;
    std::shared_ptr<const SeedData> seeds;

    // Coordinates of `seeds` (null without seeds); a resident row does not keep them.
    std::shared_ptr<const SeedCoordinates> seedCoordinates;

    // Postings of the nearest heads (QueryCacheMaxPostingsPerRow) a cached row keeps; set only
    // when rowCut. The posting search always reads requiredCoverage.
    bool rowCut = false;
    PostingRowRangeList rowCoverage;

    // Seeds of those heads: the first rowSeedCount of `seeds` (all seeds without a cut).
    std::size_t rowSeedCount = 0;

    // Coverage a cached row holds: the row part with a cut, else requiredCoverage (no copy).
    const PostingRowRangeList &RowCoverage() const noexcept
    {
        return rowCut ? rowCoverage : requiredCoverage;
    }
};

} // namespace SPTAG::RVECTOR
