// Control view records: the immutable published view and the prepared view.
#pragma once

#include "inc/Core/RVector/Core/Control.h"
#include "inc/Core/RVector/Core/Service.h"

#include <cstdint>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace SPTAG
{
namespace RVECTOR
{
namespace control_detail
{

// Immutable view for serving threads. PrepareView() builds it, Control installs it with an
// atomic store into Impl::published; readers load it with acquire and never mutate it.
struct PublishedView
{
    // Device epoch that readers search.
    std::shared_ptr<const GpuEpoch> epoch;

    // Publication revision (+1 per view); ValidateView() detects a newer view with it.
    std::uint64_t revision = 0;

    // At least one active row; a view without rows sends its batches to the CPU bypass.
    bool hasRows = false;
};

// Parts of the next view that can fail or allocate, built before the residency commit.
struct PreparedView
{
    // PublishedView under construction.
    std::shared_ptr<PublishedView> view;

    // Generations active in the new epoch.
    std::unordered_set<std::uint64_t> liveGenerations;
};

} // namespace control_detail
} // namespace RVECTOR
} // namespace SPTAG
