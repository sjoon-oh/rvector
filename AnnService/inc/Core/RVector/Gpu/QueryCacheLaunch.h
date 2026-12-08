// Launch geometry of the resident posting kernels, independent of lookup GEMM tiling.

#pragma once

#include "inc/Core/RVector/Gpu/PostingTypes.h"

#include <cstdint>
#include <stdexcept>

namespace SPTAG::RVECTOR
{
// Supported resident-cache partitions per query: 1, 4, 8, 16 or 32.
inline bool IsGpuQCPartitionCount(int value)
{
    // One warp per partition; a query's partitions may span blocks.
    return value == 1 || value == 4 || value == 8 || value == 16 || value == 32;
}

// CUDA-free device properties; activeBlocksN = active blocks per SM of the compiled kernel.
struct GpuLaunchDevice
{
    int warpSize = 32;
    int multiprocessors = 0;
    int maxThreadsPerBlock = 0;
    int activeBlocks32 = 0;
    int activeBlocks128 = 0;
    int activeBlocks256 = 0;
};

// Threads per block, blocks, and warps per block (threads / 32).
struct GpuLaunchShape
{
    int threads = 32;
    int blocks = 0;
    int warpsPerBlock = 1;
};

// Threads per block (32, 128 or 256; one warp per query) and grid for `batch` queries; larger
// blocks only for large batches (256 only for light rows). Throws std::invalid_argument for an
// unsupported device or shape (dimension <= GpuMaxQueryDimension, k and batch <= 4096).
inline GpuLaunchShape PickGpuKernelShape(const GpuLaunchDevice &device, int dimension, int k,
                                                        int batch)
{
    // Other lookup kernels launch 128 threads, so a smaller device is unsupported.
    if (device.warpSize != 32 || device.multiprocessors <= 0 || device.maxThreadsPerBlock < 128 ||
        device.activeBlocks32 <= 0 || device.activeBlocks128 < 0 || device.activeBlocks256 < 0 || dimension <= 0 ||
        dimension > GpuMaxQueryDimension || k <= 0 || k > 4096 || batch <= 0 || batch > 4096)
        throw std::invalid_argument("Unsupported QueryCache launch device/shape");

    const auto supported = [&](int threads) {
        if (threads > device.maxThreadsPerBlock)
            return false;
        return threads == 32    ? device.activeBlocks32 > 0
               : threads == 128 ? device.activeBlocks128 > 0
                                : device.activeBlocks256 > 0;
    };

    int threads = 32;
    if (batch > 32 && std::int64_t(batch) >= std::int64_t(device.multiprocessors) * 4)
    {
        // Keep at least one block per SM; occupancy is a feasibility hint, not a latency model.
        if (supported(128) && std::int64_t(device.activeBlocks128) * 4 >= device.activeBlocks32)
            threads = 128;
        
        // 256 threads only when per-query vector and top-K work is small.
        const bool lighterRows = dimension <= 128 && k <= 64;
        if (lighterRows && std::int64_t(batch) >= std::int64_t(device.multiprocessors) * 8 && supported(256) &&
            std::int64_t(device.activeBlocks256) * 8 >= std::int64_t(device.activeBlocks128) * 4)
            threads = 256;
    }

    // One warp per query; round the block count up.
    const int warps = threads / 32;
    return {threads, (batch + warps - 1) / warps, warps};
}

// Partition-kernel shape: queryCount * capacity (query, partition) warps; capacity must pass
// IsGpuQCPartitionCount, `device` holds this kernel's occupancy, and 4096 limits queries.
inline GpuLaunchShape PickGpuSplitKernelShape(const GpuLaunchDevice &device, int dimension,
                                                                 int k, int queryCount, int capacity)
{
    if (!IsGpuQCPartitionCount(capacity))
        throw std::invalid_argument("Invalid resident partition launch capacity");

    GpuLaunchShape shape = PickGpuKernelShape(device, dimension, k, queryCount);
    const std::int64_t warpCount = std::int64_t(queryCount) * capacity;
    shape.blocks = int((warpCount + shape.warpsPerBlock - 1) / shape.warpsPerBlock);
    return shape;
}

} // namespace SPTAG::RVECTOR
