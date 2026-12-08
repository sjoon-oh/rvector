// QueryCache GPU memory plan: epoch metadata size and the split of the GPU target (host only).
#include "inc/Core/RVector/Core/GpuMemoryPlan.h"

#include "inc/Core/RVector/Gpu/QueryCacheResidentTypes.h"
#include "inc/Core/RVector/Posting/CheckedArithmetic.h"

#include <algorithm>
#include <stdexcept>

namespace SPTAG
{
namespace RVECTOR
{
namespace
{

constexpr std::uint64_t kMebibyte = 1024ULL * 1024;

// Overflow-checked arithmetic; throws std::invalid_argument like other config errors.
std::uint64_t Add(std::uint64_t left, std::uint64_t right)
{
    return CheckedAddOrThrow<std::invalid_argument>(left, right, "GPU memory plan overflow");
}

std::uint64_t Multiply(std::uint64_t left, std::uint64_t right)
{
    return CheckedMultiplyOrThrow<std::invalid_argument>(left, right, "GPU memory plan overflow");
}

// Device bytes of an epoch's resident posting table: entries for distinct postings plus buckets.
std::uint64_t PostingTableBytes(std::uint64_t occurrences, std::uint64_t postingCount)
{
    const std::uint64_t entries = (std::min)(occurrences, postingCount);
    const std::uint64_t buckets = ResidentPostingTableBuilder::BucketCountFor(occurrences);
    return Add(Multiply(entries, sizeof(GpuResidentPostingEntry)),
               Multiply(buckets, sizeof(std::int32_t)));
}

std::string Mebibytes(std::uint64_t bytes)
{
    return std::to_string(bytes / kMebibyte);
}

} // namespace

GpuEpochBytes ComputeGpuEpochBytes(const GpuEpochShape &shape)
{
    if (!shape.cacheRows || !shape.candidatesPerRow || !shape.segmentsPerCandidate ||
        !shape.seedsPerRow || !shape.dimension || !shape.postingCount || !shape.changedRows)
        throw std::invalid_argument("GPU memory plan needs a complete epoch shape");

    GpuEpochBytes bytes;

    // Per row: candidates with their segments, and a head arena position + VID per seed.
    const std::uint64_t segments = Multiply(shape.candidatesPerRow, shape.segmentsPerCandidate);
    bytes.rowBytes = Add(Multiply(shape.candidatesPerRow, sizeof(GpuResidentCandidate)),
                         Multiply(segments, sizeof(GpuResidentSegment)));
    bytes.rowBytes = Add(bytes.rowBytes, Multiply(shape.seedsPerRow,
                                                  sizeof(std::uint32_t) + sizeof(SizeType)));

    // One metadata page: an FP32 representative, its norm and a row descriptor per row.
    const std::uint64_t pageRows = std::uint64_t(GpuMetadataPageRows);
    const std::uint64_t pageRowBytes =
        Add(Multiply(shape.dimension, sizeof(float)), sizeof(float) + GpuDeviceRowBytes);
    bytes.pageBytes = Multiply(pageRows, pageRowBytes);
    bytes.pageCount = (shape.cacheRows + pageRows - 1) / pageRows;

    // Arrays every epoch keeps for itself.
    bytes.ownBytes = Multiply(bytes.pageCount, sizeof(void *));
    if (shape.residentPostingTable)
        bytes.ownBytes = Add(bytes.ownBytes,
                             PostingTableBytes(Multiply(shape.cacheRows, shape.candidatesPerRow),
                                               shape.postingCount));

    bytes.fullBytes = Add(Multiply(shape.cacheRows, bytes.rowBytes),
                          Add(Multiply(bytes.pageCount, bytes.pageBytes), bytes.ownBytes));

    // One publication: changed rows, their pages and the new epoch's own arrays.
    const std::uint64_t changedRows = (std::min)(shape.changedRows, shape.cacheRows);
    const std::uint64_t changedPages = (std::min)(changedRows, bytes.pageCount);
    bytes.changeBytes = Add(Multiply(changedRows, bytes.rowBytes),
                            Add(Multiply(changedPages, bytes.pageBytes), bytes.ownBytes));
    return bytes;
}

GpuMemoryPlan PlanGpuMemory(const GpuMemoryPlanInput &input)
{
    if (!input.targetBytes || !input.maxLiveEpochs)
        throw std::invalid_argument("GPU memory plan needs a target and a live epoch limit");

    GpuMemoryPlan plan;
    plan.input = input;
    plan.epoch = ComputeGpuEpochBytes(input.shape);

    // One full epoch plus one publication's change per further live epoch (epochs share the
    // rest). The epoch being built counts as live.
    plan.metadataBytes =
        Add(plan.epoch.fullBytes, Multiply(input.maxLiveEpochs - 1, plan.epoch.changeBytes));

    // The arena gets what is left of the target, rounded down to MiB.
    const std::uint64_t required =
        Add(Add(input.usedBytes, input.slotBytes),
            Add(Add(input.scratchBytes, input.reserveBytes), plan.metadataBytes));
    const std::uint64_t left = input.targetBytes > required ? input.targetBytes - required : 0;
    plan.arenaBytes = left / kMebibyte * kMebibyte;
    if (plan.arenaBytes < GpuPlanMinArenaBytes)
    {
        throw std::invalid_argument(
            "QueryCacheGpuTargetMB is too small for the posting arena: target " +
            Mebibytes(input.targetBytes) + " MiB, in use " + Mebibytes(input.usedBytes) +
            ", GPU slots " + Mebibytes(input.slotBytes) + ", route scratch and PQ buffers " +
            Mebibytes(input.scratchBytes) + ", epoch metadata " + Mebibytes(plan.metadataBytes) +
            ", reserve " + Mebibytes(input.reserveBytes) + ", left for the arena " +
            Mebibytes(left) + " (at least " + Mebibytes(GpuPlanMinArenaBytes) + " is needed)");
    }

    return plan;
}

std::string FormatGpuMemoryPlan(const GpuMemoryPlan &plan)
{
    const GpuMemoryPlanInput &input = plan.input;
    const std::uint64_t planned =
        input.usedBytes + input.slotBytes + input.scratchBytes + input.reserveBytes +
        plan.metadataBytes + plan.arenaBytes;

    return "QueryCache GPU memory plan: target_mb=" + Mebibytes(input.targetBytes) +
           " planned_mb=" + Mebibytes(planned) + " used_mb=" + Mebibytes(input.usedBytes) +
           " slots_mb=" + Mebibytes(input.slotBytes) +
           " scratch_mb=" + Mebibytes(input.scratchBytes) +
           " reserve_mb=" + Mebibytes(input.reserveBytes) +
           " metadata_mb=" + Mebibytes(plan.metadataBytes) +
           " arena_mb=" + Mebibytes(plan.arenaBytes) +
           " cache_rows=" + std::to_string(input.shape.cacheRows) +
           " max_live_epochs=" + std::to_string(input.maxLiveEpochs) +
           " row_bytes=" + std::to_string(plan.epoch.rowBytes) +
           " segments_per_candidate=" + std::to_string(input.shape.segmentsPerCandidate) +
           " changed_rows=" + std::to_string(input.shape.changedRows);
}

} // namespace RVECTOR
} // namespace SPTAG
