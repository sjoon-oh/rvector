// Total and used device memory of one GPU.
#include "inc/Core/RVector/Gpu/GpuDeviceMemory.h"

#include "src/Core/RVector/Gpu/CudaCheck.h"

#include <cuda_runtime.h>

#include <cstddef>

namespace SPTAG
{
namespace RVECTOR
{

using gpu_resident_detail::Check;

GpuDeviceMemory QueryGpuDeviceMemory(int device)
{
    Check(cudaSetDevice(device), "cudaSetDevice memory query");
    std::size_t freeBytes = 0;
    std::size_t totalBytes = 0;
    Check(cudaMemGetInfo(&freeBytes, &totalBytes), "cudaMemGetInfo memory query");

    GpuDeviceMemory memory;
    memory.totalBytes = totalBytes;
    memory.usedBytes = totalBytes - freeBytes;
    return memory;
}

} // namespace RVECTOR
} // namespace SPTAG
