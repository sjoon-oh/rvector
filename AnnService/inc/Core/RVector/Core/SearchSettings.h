// SearchSettings: the search conditions shared by every query row of one request. With the
// request's QueryBlock (the query vectors) it describes a request completely.
#pragma once

#include "inc/Core/RVector/Core/TransitionContract.h"

#include <memory>

namespace SPTAG
{
namespace RVECTOR
{

struct SearchSettings
{
    // Lifetime pin only: keeps head index, posting source and translation alive while in flight.
    std::shared_ptr<const void> sourceOwner;

    // Results returned per query row.
    int k = 0;

    // Heads routed per query row (SearchInternalResultNum).
    int headCapacity = 0;

    // Same result and route shapes, owner ignored; equal batches may share one GPU group.
    bool operator==(const SearchSettings &other) const noexcept
    {
        return k == other.k && headCapacity == other.headCapacity;
    }
    
    bool operator!=(const SearchSettings &other) const noexcept
    {
        return !(*this == other);
    }
};

} // namespace RVECTOR
} // namespace SPTAG
