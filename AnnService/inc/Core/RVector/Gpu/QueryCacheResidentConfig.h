// GpuResidentConfig of the GPU-resident query cache backend and its slot scratch planning
// (PlanGpuQCPartitions). Usually included through QueryCacheResident.h.
#pragma once

#include "inc/Core/RVector/Core/Observation/ObservationCounters.h"

#include "inc/Core/RVector/Gpu/PostingTypes.h"
#include "inc/Core/RVector/Gpu/QueryCacheLaunch.h"
#include "inc/Core/RVector/Gpu/PqRowSelection.h"
#include "inc/Core/RVector/Posting/CheckedArithmetic.h"

#include <cstdint>
#include <memory>
#include <stdexcept>

namespace SPTAG
{
namespace RVECTOR
{

// GPU head matrix router (HeadMatrix/HeadMatrixRouter.h).
class IHeadMatrixRouter;

// Device copy of the PQ side data (Gpu/PqArena.h).
class PqArena;

// Capacity and tuning knobs of one resident backend. *Bytes are bytes; maxCacheRows is rows,
// maxBatch queries per batch, maxK results per query.
struct GpuResidentConfig
{
    int device = 0;
    bool captureStageTiming = false;

    // Lookup groups in flight at once (QueryCacheGpuSlots); each slot owns its lookup scratch
    // and one router route scratch.
    int gpuSlots = 2;

    int maxBatch = 32;
    int maxK = 128;
    int maxCacheRows = 1024;
    int lookupTile = 256;
    int maxCandidatesPerRow = 128;
    int maxSegments = 4096;
    int maxSeeds = 4096;
    
    std::uint64_t maxScoredRowsPerQuery = 1048576;
    std::uint64_t deviceBudgetBytes = 256 * 1024 * 1024;
    std::uint64_t pinnedBudgetBytes = 16 * 1024 * 1024;
    
    // Required shared observation collector; the factory and epoch builder reject an empty one.
    std::shared_ptr<ObservationCollector> observation;

    int topM = 1;
    
    // Fixture default 1; public policy supplies its explicit minimum.
    int minSelectedRows = 1;

    std::size_t maxCoverageRanges = 4096;
    
    // Each hit query gets 1, 4, 8, 16 or 32 partition warps, at most maxWarpsPerQuery and at most
    // the partition capacity that fits the slot budget.
    int maxWarpsPerQuery = 32;
    std::uint64_t targetWorkPerWarp = 65536;

    // Mandatory device head router. Each slot gets a route scratch of maxBatch x
    // headRouteMaxCapacity heads, charged to the router's budget. CreateGpuQCResident throws
    // without a router or route scratch: there is no CPU route fallback.
    std::shared_ptr<IHeadMatrixRouter> headRouter;
    int headRouteMaxCapacity = 0;
    
    // Head matrix groups probed per routed query (HeadMatrixProbeCount); set by the Runtime.
    int headRouteProbeCount = 1;

    // Selective read: device PQ side data (kept alive here); residentPostingTable makes every
    // epoch build GpuEpoch::ResidentPostings for the PQ selection and miss scoring kernels.
    std::shared_ptr<const PqArena> pqArena;
    bool residentPostingTable = false;

    // With pqArena set, each routed lookup also runs GPU PQ row selection and miss scoring.
    // pqRules come from the index options; pqScratchBytes is per GPU slot.
    PqRowSelectionRules pqRules;
    std::uint64_t pqScratchBytes = 0;
};

// Per-query work plan, produced on the GPU once the canonical Posting union is known.
struct GpuResidentWorkPlan
{
    std::uint64_t residualRows = 0;
    std::uint64_t estimatedWork = 0;
    int activePartitions = 0;
};

// Device scratch of one GPU slot at a partition capacity (warps per query); no pinned bytes.
struct GpuPartitionReservation
{
    int capacity = 1;
    std::uint64_t deviceBytes = 0;
    std::uint64_t topKBytes = 0;
};

// Largest partition capacity from maxWarpsPerQuery down to 1 (no extra scratch) whose slots fit
// the device and pinned budgets on top of the per-slot base* bytes. Throws std::invalid_argument
// when even 1 does not fit or on overflow.
inline GpuPartitionReservation PlanGpuQCPartitions(const GpuResidentConfig &config,
                                                   std::uint64_t baseDeviceBytesPerGpuSlot,
                                                   std::uint64_t basePinnedBytesPerGpuSlot)
{
    const auto legal = IsGpuQCPartitionCount;
    if (!legal(config.maxWarpsPerQuery) || !config.targetWorkPerWarp || config.gpuSlots <= 0 ||
        config.maxBatch <= 0 || config.maxK <= 0)
    {
        throw std::invalid_argument("Invalid resident query partition configuration");
    }
    
    // Overflow means an invalid configuration, so it throws the same exception type.
    const auto add = [](std::uint64_t left, std::uint64_t right) {
        return CheckedAddOrThrow<std::invalid_argument>(left, right, "Resident partition reservation overflow");
    };
    
    const auto multiply = [](std::uint64_t left, std::uint64_t right) {
        return CheckedMultiplyOrThrow<std::invalid_argument>(left, right, "Resident partition reservation overflow");
    };

    // Search for the largest capacity whose total reservation fits both budgets.
    int capacity = config.maxWarpsPerQuery;
    for (;;)
    {
        GpuPartitionReservation reservation;
        reservation.capacity = capacity;
        if (capacity > 1)
        {
            // Physical strides use maximum K even when a submission asks for fewer results.
            reservation.topKBytes =
                multiply(multiply(config.maxBatch, capacity), multiply(config.maxK, sizeof(GpuPostingResult)));
            reservation.deviceBytes =
                add(reservation.topKBytes, multiply(config.maxBatch, sizeof(GpuResidentWorkPlan)));
        }

        // Total over all GPU slots; the reservation adds device bytes only.
        const std::uint64_t device =
            multiply(config.gpuSlots, add(baseDeviceBytesPerGpuSlot, reservation.deviceBytes));
        const std::uint64_t pinned = multiply(config.gpuSlots, basePinnedBytesPerGpuSlot);
        const bool fits = device <= config.deviceBudgetBytes && pinned <= config.pinnedBudgetBytes;

        if (fits)
        {
            return reservation;
        }

        // Lower the capacity down to a zero-scratch P=1; beyond that the budget is exceeded.
        if (capacity == 1)
        {
            throw std::invalid_argument("Resident partition slot budget exceeded");
        }

        capacity = capacity > 4 ? capacity / 2 : 1;
    }
}

} // namespace RVECTOR
} // namespace SPTAG
