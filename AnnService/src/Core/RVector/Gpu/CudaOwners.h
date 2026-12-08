// Internal RAII owners of CUDA resources (device and pinned arrays, streams, cuBLAS handles,
// events) shared by the head matrix router and the resident QueryCache backend.
//
// CudaOwnerConventions selects each user's logged error texts and allocation size checks:
//   Router    "cudaMalloc: <CUDA error text>", "cublasCreate: cuBLAS status <n>"; plain products;
//   Resident  bare CUDA error text, "Resident cuBLAS error <n>"; overflow-checked byte counts
//             (std::invalid_argument). CudaStream always names its calls.
#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include "inc/Core/RVector/Posting/CheckedArithmetic.h"
#include "src/Core/RVector/Gpu/CudaCheck.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace SPTAG
{
namespace RVECTOR
{
namespace gpu_resident_detail
{

// Error texts and size checks of the two users (see above).
enum class CudaOwnerConventions
{
    Router,
    Resident
};

// Resident text: throws std::runtime_error("Resident cuBLAS error <n>") on a cuBLAS failure.
inline void Check(cublasStatus_t status)
{
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("Resident cuBLAS error " + std::to_string(int(status)));
}

// Router text: throws std::runtime_error("<operation>: cuBLAS status <n>") on a cuBLAS failure.
inline void CheckBlas(cublasStatus_t status, const char *operation)
{
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(operation) + ": cuBLAS status " + std::to_string(int(status)));
}

// Checks the CUDA runtime call `call` in the texts of `Use`.
template <CudaOwnerConventions Use> inline void CheckOwnerCall(cudaError_t status, const char *call)
{
    if constexpr (Use == CudaOwnerConventions::Router)
        Check(status, call);
    else
        Check(status);
}

// Checks the cuBLAS call `call` in the texts of `Use`.
template <CudaOwnerConventions Use> inline void CheckOwnerBlas(cublasStatus_t status, const char *call)
{
    if constexpr (Use == CudaOwnerConventions::Router)
        CheckBlas(status, call);
    else
        Check(status);
}

// Bytes of `count` elements of `elementBytes` bytes each, with the size check of `Use`.
template <CudaOwnerConventions Use> inline std::size_t AllocationBytes(std::size_t count, std::size_t elementBytes)
{
    if constexpr (Use == CudaOwnerConventions::Router)
        return count * elementBytes;
    else
        return CheckedMultiplyOrThrow<std::invalid_argument>(count, elementBytes, "Resident resource size overflow");
}

// Owner of one cudaMalloc array of `size` elements of T. Allocate frees a previous allocation;
// Release (also called early by the router) needs the owning device current.
template <typename T, CudaOwnerConventions Use> class CudaDeviceArray
{
  public:
    CudaDeviceArray() = default;
    CudaDeviceArray(const CudaDeviceArray &) = delete;
    CudaDeviceArray &operator=(const CudaDeviceArray &) = delete;

    ~CudaDeviceArray()
    {
        Release();
    }

    void Allocate(std::size_t count)
    {
        Release();

        // A zero count allocates nothing and leaves data null.
        if (count)
            CheckOwnerCall<Use>(cudaMalloc(reinterpret_cast<void **>(&data), AllocationBytes<Use>(count, sizeof(T))),
                                "cudaMalloc");
        size = count;
    }

    void Release()
    {
        if (data)
            cudaFree(data);
        data = nullptr;
        size = 0;
    }

    std::uint64_t Bytes() const
    {
        return std::uint64_t(size) * sizeof(T);
    }

    T *data = nullptr;
    std::size_t size = 0;
};

// Owner of page-locked host memory for async copies. Allocate frees a previous allocation; a zero
// count allocates nothing.
template <typename T, CudaOwnerConventions Use> class CudaPinnedArray
{
  public:
    CudaPinnedArray() = default;
    CudaPinnedArray(const CudaPinnedArray &) = delete;
    CudaPinnedArray &operator=(const CudaPinnedArray &) = delete;

    ~CudaPinnedArray()
    {
        if (data)
            cudaFreeHost(data);
    }

    void Allocate(std::size_t count)
    {
        if (data)
            cudaFreeHost(data);
        data = nullptr;

        if (count)
            CheckOwnerCall<Use>(cudaHostAlloc(reinterpret_cast<void **>(&data), AllocationBytes<Use>(count, sizeof(T)),
                                              cudaHostAllocDefault),
                                "cudaHostAlloc");
        size = count;
    }

    T *data = nullptr;
    std::size_t size = 0;
};

// Owner of a non-blocking stream (no implicit sync with the legacy default stream). Lower
// `priority` numbers run first; 0 is the default.
class CudaStream
{
  public:
    explicit CudaStream(int priority = 0)
    {
        Check(cudaStreamCreateWithPriority(&value, cudaStreamNonBlocking, priority), "cudaStreamCreateWithPriority");
    }

    ~CudaStream()
    {
        if (value != nullptr)
            cudaStreamDestroy(value);
    }

    CudaStream(const CudaStream &) = delete;
    CudaStream &operator=(const CudaStream &) = delete;

    cudaStream_t value = nullptr;
};

// Stream priority range of the current device: serving work at `highest`, background work
// (router head changes, epoch metadata builds) at `lowest`.
struct StreamPriorities
{
    int lowest = 0;
    int highest = 0;
};

inline StreamPriorities QueryStreamPriorities()
{
    StreamPriorities priorities;
    Check(cudaDeviceGetStreamPriorityRange(&priorities.lowest, &priorities.highest),
          "cudaDeviceGetStreamPriorityRange");
    return priorities;
}

// Owner of a cuBLAS handle bound to one stream. Pedantic math avoids reduced-precision FP32
// shortcuts (radius decisions depend on it); no atomics keeps GEMMs deterministic. The handle is
// stored before configuration, so it is destroyed even when configuration fails.
template <CudaOwnerConventions Use> class CudaBlasHandle
{
  public:
    CudaBlasHandle() = default;
    explicit CudaBlasHandle(cudaStream_t stream)
    {
        Initialize(stream);
    }

    ~CudaBlasHandle()
    {
        if (value)
            cublasDestroy(value);
    }

    CudaBlasHandle(const CudaBlasHandle &) = delete;
    CudaBlasHandle &operator=(const CudaBlasHandle &) = delete;

    void Initialize(cudaStream_t stream)
    {
        CheckOwnerBlas<Use>(cublasCreate(&value), "cublasCreate");
        CheckOwnerBlas<Use>(cublasSetStream(value, stream), "cublasSetStream");
        CheckOwnerBlas<Use>(cublasSetMathMode(value, CUBLAS_PEDANTIC_MATH), "cublasSetMathMode");
        CheckOwnerBlas<Use>(cublasSetAtomicsMode(value, CUBLAS_ATOMICS_NOT_ALLOWED), "cublasSetAtomicsMode");
    }

    cublasHandle_t value = nullptr;
};

// Owner of a CUDA event; timing only when requested. Ready() is a non-blocking query.
template <CudaOwnerConventions Use> class CudaEvent
{
  public:
    CudaEvent() = default;
    CudaEvent(const CudaEvent &) = delete;
    CudaEvent &operator=(const CudaEvent &) = delete;

    ~CudaEvent()
    {
        if (value)
            cudaEventDestroy(value);
    }

    void Initialize(bool timing = false)
    {
        CheckOwnerCall<Use>(cudaEventCreateWithFlags(&value, timing ? cudaEventDefault : cudaEventDisableTiming),
                            "cudaEventCreate");
    }

    bool Ready() const
    {
        const cudaError_t status = cudaEventQuery(value);
        if (status == cudaErrorNotReady)
            return false;
        CheckOwnerCall<Use>(status, "cudaEventQuery");
        return true;
    }

    cudaEvent_t value = nullptr;
};

} // namespace gpu_resident_detail
} // namespace RVECTOR
} // namespace SPTAG
