// Device memory of one GPU as the CUDA driver reports it (input of Core/GpuMemoryPlan.h).
#pragma once

#include <cstdint>

namespace SPTAG
{
namespace RVECTOR
{

// usedBytes = total - driver-reported free; it covers every process and the CUDA context.
struct GpuDeviceMemory
{
    std::uint64_t totalBytes = 0;
    std::uint64_t usedBytes = 0;
};

// Reads the memory of `device`. Throws std::runtime_error when CUDA cannot report it.
GpuDeviceMemory QueryGpuDeviceMemory(int device);

} // namespace RVECTOR
} // namespace SPTAG
