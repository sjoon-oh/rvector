// CUDA status checks for the GPU sources (internal header). Check(status) throws the bare
// cudaGetErrorString text; Check(status, operation) throws "<operation>: <text>".
#pragma once

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace SPTAG
{
namespace RVECTOR
{
namespace gpu_resident_detail
{

// Throws std::runtime_error with the CUDA error text on failure.
inline void Check(cudaError_t status)
{
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

// Throws std::runtime_error naming `operation` if the CUDA call failed.
inline void Check(cudaError_t status, const char *operation)
{
    if (status != cudaSuccess)
    {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

} // namespace gpu_resident_detail
} // namespace RVECTOR
} // namespace SPTAG
