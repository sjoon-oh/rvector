// Policy for the squared radius recorded with a promoted query-cache row, plus parsing helpers.
#pragma once

#include "inc/Core/SearchResult.h"
#include "inc/Core/RVector/Core/TransitionContract.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace SPTAG::RVECTOR
{

// Fixed: the configured radius. HeadMin: smallest head distance among the promoted postings.
enum class RadiusPolicy
{
    Fixed,
    HeadMin
};

inline bool IsValidQueryCacheRadiusPolicy(RadiusPolicy policy)
{
    return policy == RadiusPolicy::Fixed || policy == RadiusPolicy::HeadMin;
}

// Parses "fixed" or "head_min"; throws std::invalid_argument for anything else.
inline RadiusPolicy ParseQueryCacheRadiusPolicy(const std::string &value)
{
    if (value == "fixed")
        return RadiusPolicy::Fixed;
    if (value == "head_min")
        return RadiusPolicy::HeadMin;
    throw std::invalid_argument("QueryCacheRadiusPolicy must be fixed or head_min");
}

// Name accepted by ParseQueryCacheRadiusPolicy.
inline const char *QueryCacheRadiusPolicyName(RadiusPolicy policy)
{
    return policy == RadiusPolicy::HeadMin ? "head_min" : "fixed";
}

// Squared length of one UInt8, Int8 or Float row, summed in double.
inline double QueryCacheRowSquaredNorm(const void *row, VectorValueType valueType, int dimension)
{
    double sum = 0.0;
    for (int column = 0; column < dimension; ++column)
    {
        double value = 0.0;
        if (valueType == VectorValueType::Float)
            value = static_cast<const float *>(row)[column];
        else if (valueType == VectorValueType::Int8)
            value = static_cast<const std::int8_t *>(row)[column];
        else
            value = static_cast<const std::uint8_t *>(row)[column];
        sum += value * value;
    }

    return sum;
}

// Dot family (Cosine, InnerProduct): maps a head distance base^2 - r.h to the lookup's angular
// scale base^2 * (1 - cos(r, h)), clamped at 0. NaN when the row or head has length 0.
inline float QueryCacheDotLookupDistance(float distance, float baseSquare, double rowSquaredNorm,
                                         double headSquaredNorm)
{
    const double lengths = std::sqrt(rowSquaredNorm * headSquaredNorm);
    if (!(lengths > 0.0))
        return std::numeric_limits<float>::quiet_NaN();
    const double cosine = (double(baseSquare) - double(distance)) / lengths;
    return float((std::max)(double(baseSquare) * (1.0 - cosine), 0.0));
}

// Maps (head ID, native head distance) to the lookup's scale; empty for L2 (already that scale).
using QueryCacheHeadDistanceToLookup = std::function<float(SizeType headID, float distance)>;

// Smallest valid head distance, in the lookup's scale, among heads that are postings of
// `coverage`; seeds and padding are not evidence. False when there is none.
inline bool QueryCacheHeadMinRadiusSquared(const std::vector<BasicResult> &heads,
                                           const PostingRowRangeList &coverage,
                                           float &radiusSquared,
                                           const QueryCacheHeadDistanceToLookup &toLookup = {})
{
    // True when coverage holds a range for the head's posting.
    const auto covered = [&](SizeType headID) {
        return std::any_of(coverage.ranges.begin(), coverage.ranges.end(),
                           [headID](const PostingRowRange &range) {
                               return range.postingID == headID;
                           });
    };

    float minimum = MaxDist;
    for (const auto &head : heads)
    {
        if (head.VID < 0 || head.VID == MaxSize || !std::isfinite(head.Dist) ||
            head.Dist >= MaxDist || !covered(head.VID))
            continue;

        // Convert to the lookup's scale; a head without a direction (NaN) is no evidence.
        const float distance = toLookup ? toLookup(head.VID, head.Dist) : head.Dist;
        if (!std::isfinite(distance))
            continue;
        minimum = (std::min)(minimum, distance);
    }

    if (minimum == MaxDist)
        return false;
    radiusSquared = minimum;
    return true;
}

} // namespace SPTAG::RVECTOR
