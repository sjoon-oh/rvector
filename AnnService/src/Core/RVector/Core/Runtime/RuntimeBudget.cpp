// Runtime budgeting: Impl::Preflight, the device byte budget computed before any allocation.
#include "src/Core/RVector/Core/Runtime/RuntimeImpl.h"

namespace SPTAG
{
namespace RVECTOR
{

// Computes the device budget (slot scratch, pinned mirrors, posting arena, epoch metadata) and
// rejects configurations over the device or pinned caps. There is no host byte budget.
RVectorRuntimeBudget RVectorRuntime::Impl::Preflight() const
{
    RVectorRuntimeBudget result;

    // Control's residency configuration, complete when Initialize calls this.
    const ResidencyConfig &residency = config.control.residency;
    const auto gpuSlots = static_cast<std::uint64_t>(config.gpu.gpuSlots);

    // Slot bytes from the backend's own formulas, so they cannot drift from its ValidateConfig.
    // Overflow throws the backend's std::invalid_argument.
    std::uint64_t gpuSlotDevice = GpuSlotDeviceBytes(config.gpu);
    const std::uint64_t gpuSlotPinned = GpuSlotPinnedBytes(config.gpu);

    // Exact partition reservation; automatic collaboration may lower its cap, forced must fit.
    const auto partitionReservation = PlanGpuQCPartitions(config.gpu, gpuSlotDevice, gpuSlotPinned);
    result.gpuPartitionCapacity = partitionReservation.capacity;
    result.gpuPartitionScratchBytes = Multiply(gpuSlots, partitionReservation.deviceBytes);
    result.gpuPartitionTopKBytes = Multiply(gpuSlots, partitionReservation.topKBytes);

    // Partition scratch is device-only.
    gpuSlotDevice = Add(gpuSlotDevice, partitionReservation.deviceBytes);
    result.gpuSlotManagedBytes = Multiply(gpuSlots, gpuSlotDevice);
    result.gpuPinnedManagedBytes = Multiply(gpuSlots, gpuSlotPinned);

    // Slot allocations must fit the GPU and pinned caps.
    if (result.gpuSlotManagedBytes > config.gpu.deviceBudgetBytes ||
        result.gpuPinnedManagedBytes > config.gpu.pinnedBudgetBytes)
    {
        throw std::invalid_argument("QueryCache slot allocation exceeds GPU/pinned cap");
    }

    // The arena is reserved once in full, even while the cache is empty.
    result.gpuPostingArenaBytes = PostingArenaBytes(residency);
    if (result.gpuPostingArenaBytes == 0 ||
        Add(result.gpuPostingArenaBytes, residency.metadataBytes) > residency.cacheBytes)
        throw std::invalid_argument("QueryCache segment plus metadata exceeds the cache quota");

    // Device bound = slot budget + posting arena + epoch metadata, within the total device budget.
    result.deviceReservedBoundBytes = Add(
        config.gpu.deviceBudgetBytes, Add(result.gpuPostingArenaBytes, residency.metadataBytes));
    if (result.deviceReservedBoundBytes > config.totalDeviceBudgetBytes)
    {
        throw std::invalid_argument(
            "QueryCache slots plus posting arena and epoch metadata exceed total device cap");
    }

    return result;
}

} // namespace RVECTOR
} // namespace SPTAG
