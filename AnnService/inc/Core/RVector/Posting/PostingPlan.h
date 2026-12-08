// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Postings one query must read (PostingTargets), selected from head results without modifying
// them, mirroring the native search exactly.
#ifndef _SPTAG_RVECTOR_POSTINGPLAN_H_
#define _SPTAG_RVECTOR_POSTINGPLAN_H_

#include "inc/Core/SearchResult.h"

#include <cstdint>
#include <utility>
#include <vector>

namespace SPTAG
{
namespace RVECTOR
{

// Captured before selecting postings; workers must not reread live index options after routing.
struct PostingTargetParameters
{
    // Valid head IDs are [0, headCount).
    SizeType headCount = 0;
    int searchInternalResultNum = 0;
    SizeType translateCount = 0;
    float maxDistRatio = 0.0f;
};

// Postings one query reads and its translated seeds.
struct PostingTargets
{
    PostingTargetParameters parameters;

    // Head IDs whose postings exist, in head-result order.
    std::vector<SizeType> postingIDs;

    // Every result position, including padding and repeated seeds.
    std::vector<BasicResult> seedResults;
};

// Reproduces SearchDiskIndex's two loops without modifying the input: the first chooses
// Posting IDs, both translate seeds, so a ratio break keeps the remaining translated seeds.
template <typename PostingPredicate, typename HeadTranslator>
ErrorCode SelectPostingsFromHeads(const BasicResult *heads, int resultCapacity,
                                  const PostingTargetParameters &parameters,
                                  PostingPredicate hasPosting, HeadTranslator translateHead,
                                  PostingTargets &output)
{
    // Validate arguments before touching the output.
    if (heads == nullptr || resultCapacity <= 0 || parameters.searchInternalResultNum < 0 ||
        parameters.searchInternalResultNum > resultCapacity || parameters.headCount < 0 ||
        parameters.translateCount < 0)
    {
        return ErrorCode::LackOfInputs;
    }

    // Build privately so a failure leaves the caller's prior plan intact.
    PostingTargets plan;
    plan.parameters = parameters;
    plan.seedResults.assign(heads, heads + resultCapacity);
    plan.postingIDs.reserve(parameters.searchInternalResultNum);

    // A head ID must lie inside the head index and the translation table, if any.
    auto validateHead = [&](SizeType headID) {
        return headID >= 0 && headID < parameters.headCount &&
               (parameters.translateCount == 0 || headID < parameters.translateCount);
    };

    auto translateSeed = [&](BasicResult &seed) {
        // Without a translation map, invalidate the seed rather than emit a head ID as VID.
        if (parameters.translateCount != 0)
        {
            seed.VID = static_cast<SizeType>(translateHead(seed.VID));
        }
        else
        {
            seed.VID = -1;
            seed.Dist = MaxDist;
        }

        if (seed.VID == MaxSize)
        {
            seed.VID = -1;
            seed.Dist = MaxDist;
        }
    };

    // Loop 1: select postings and translate seeds. Keep the float product and double literal
    // compare. A nearest head at distance 0 gives limitDist 0, which disables ratio pruning.
    const float limitDist = heads[0].Dist * parameters.maxDistRatio;
    int position = 0;
    for (; position < parameters.searchInternalResultNum; ++position)
    {
        BasicResult &seed = plan.seedResults[position];
        if (seed.VID == -1 || (limitDist > 0.1 && seed.Dist > limitDist))
        {
            break;
        }

        if (!validateHead(seed.VID))
        {
            return ErrorCode::Key_OverFlow;
        }

        // Record the posting (head) ID before translating the seed into a vector ID.
        if (hasPosting(seed.VID))
        {
            plan.postingIDs.push_back(seed.VID);
        }

        translateSeed(seed);
    }

    // Loop 2: translate the remaining seeds as the native second loop does.
    for (; position < resultCapacity; ++position)
    {
        BasicResult &seed = plan.seedResults[position];
        if (seed.VID == -1)
        {
            break;
        }

        if (!validateHead(seed.VID))
        {
            return ErrorCode::Key_OverFlow;
        }

        translateSeed(seed);
    }

    output = std::move(plan);
    return ErrorCode::Success;
}

} // namespace RVECTOR
} // namespace SPTAG

#endif // _SPTAG_RVECTOR_POSTINGPLAN_H_
