// GPU memory plan of the QueryCache: splits QueryCacheGpuTargetMB among the cache's device users
// and gives the rest to the posting arena. Pure arithmetic (no CUDA), run after the router and PQ
// copy are on the device; the epoch metadata share is an upper bound the cache enforces.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace SPTAG
{
namespace RVECTOR
{

// Largest shape of the epoch metadata, from the options and the index.
struct GpuEpochShape
{
    // Cache rows (QueryCacheSize) and posting candidates per row (gpu.maxCandidatesPerRow).
    std::uint64_t cacheRows = 0;
    std::uint64_t candidatesPerRow = 0;

    // Segments of the largest posting, and head seeds per row (H).
    std::uint64_t segmentsPerCandidate = 0;
    std::uint64_t seedsPerRow = 0;

    // Representative vector dimension (stored as FP32 on the device).
    std::uint64_t dimension = 0;

    // Index postings: a bound on the distinct postings of an epoch.
    std::uint64_t postingCount = 0;

    // Most rows one publication can add, change or remove.
    std::uint64_t changedRows = 0;

    // True when every epoch builds the resident posting table (PQ selective read).
    bool residentPostingTable = false;
};

// Device bytes of the epoch metadata for a shape.
struct GpuEpochBytes
{
    // One full row and one metadata page (256 rows).
    std::uint64_t rowBytes = 0;
    std::uint64_t pageBytes = 0;
    std::uint64_t pageCount = 0;

    // Per-epoch arrays: page directory and, with selective read, the resident posting table.
    std::uint64_t ownBytes = 0;

    // A whole epoch from nothing, and one publication that shares its unchanged parts.
    std::uint64_t fullBytes = 0;
    std::uint64_t changeBytes = 0;
};

// Epoch metadata sizes of `shape`; must mirror Gpu/QueryCacheResidentEpoch.cu. Throws
// std::invalid_argument for a zero shape or an overflow.
GpuEpochBytes ComputeGpuEpochBytes(const GpuEpochShape &shape);

// Plan inputs; every field is in bytes except maxLiveEpochs.
struct GpuMemoryPlanInput
{
    // QueryCacheGpuTargetMB of this device.
    std::uint64_t targetBytes = 0;

    // Device bytes in use at planning time, including other processes on the device.
    std::uint64_t usedBytes = 0;

    // GPU slot buffers, and route scratch plus PQ buffers of all slots (allocated after the plan).
    std::uint64_t slotBytes = 0;
    std::uint64_t scratchBytes = 0;

    // Unallocated headroom for driver and cuBLAS memory (QueryCacheGpuReserveMB).
    std::uint64_t reserveBytes = 0;

    // Epochs alive at once, and the metadata shape they are sized for.
    std::uint64_t maxLiveEpochs = 0;
    GpuEpochShape shape;
};

// The split of the target, in bytes; arenaBytes is rounded down to a whole MiB.
struct GpuMemoryPlan
{
    GpuMemoryPlanInput input;
    GpuEpochBytes epoch;
    std::uint64_t metadataBytes = 0;
    std::uint64_t arenaBytes = 0;
};

// Smallest arena a plan may leave.
inline constexpr std::uint64_t GpuPlanMinArenaBytes = 64ULL * 1024 * 1024;

// Splits input.targetBytes. Throws std::invalid_argument when the target cannot hold the cache
// or leaves less than GpuPlanMinArenaBytes for the arena.
GpuMemoryPlan PlanGpuMemory(const GpuMemoryPlanInput &input);

// One log line of a plan (MiB values, `key=value` tokens), without a trailing newline.
std::string FormatGpuMemoryPlan(const GpuMemoryPlan &plan);

} // namespace RVECTOR
} // namespace SPTAG
