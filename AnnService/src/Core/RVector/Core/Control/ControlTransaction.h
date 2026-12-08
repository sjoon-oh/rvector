// The Control worker's in-flight GPU transaction and its PublishKind mapping.
#pragma once

#include "inc/Core/RVector/Core/Control.h"
#include "src/Core/RVector/Core/Control/ControlDemandRecord.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace SPTAG
{
namespace RVECTOR
{
namespace control_detail
{

// The one in-flight GPU transaction (pendingTransaction); owns its demand records until it
// commits or aborts.
struct GpuTransaction
{
    // One residency input (new row) of a Demand content batch, in batch and result order.
    struct DemandInput
    {
        // Positions in demandMembers of the records this input publishes for.
        std::vector<std::size_t> members;

        // Postings the input adds (demand_push_committed_edges on commit).
        std::size_t edges = 0;
    };

    // Add new rows, evict for arena space, or publish one snapshot restore group.
    enum class Kind
    {
        DemandReplacement,
        DemandEviction,
        SnapshotRestore
    };

    // Always set by the starting site.
    Kind kind = Kind::DemandReplacement;

    // Eviction uses `demand`; content batches keep all observations (demandMembers) and the
    // per-input publish lists (demandInputs, one per content row).
    std::shared_ptr<DemandRecord> demand;
    std::vector<std::shared_ptr<DemandRecord>> demandMembers;
    std::vector<DemandInput> demandInputs;

    // Rows evicted (on commit added to demandPushEvictedRows or placementEvictedRows).
    std::size_t demandVictims = 0;

    // Eviction from TryPlacementEviction after a placement failure (no demand record).
    bool placementEviction = false;

    // Population gauges must be recomputed after the transaction (set when a view is installed).
    bool populationDirty = true;
};

// Evictions are removals; push batches and restore groups add rows (replacements).
// Its PublishKindSlot indexes transactionStarts and transactionKindCommits.
inline PublishKind PublishKindOf(GpuTransaction::Kind kind) noexcept
{
    switch (kind)
    {
    case GpuTransaction::Kind::DemandReplacement:
    case GpuTransaction::Kind::SnapshotRestore:
        return PublishKind::Replacement;
    default:
        // DemandEviction.
        return PublishKind::Removal;
    }
}

} // namespace control_detail
} // namespace RVECTOR
} // namespace SPTAG
