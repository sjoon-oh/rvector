// Creation and release of the device copy of the PQ side data.
#include "inc/Core/RVector/Gpu/PqArena.h"
#include "inc/Core/RVector/Gpu/PostingTypes.h"

#include "inc/Core/RVector/Posting/CheckedArithmetic.h"
#include "inc/Core/RVector/PqSide/PqSideIndex.h"
#include "src/Core/RVector/Gpu/CudaCheck.h"
#include "src/Core/RVector/Gpu/CudaOwners.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <vector>

namespace SPTAG
{
namespace RVECTOR
{
namespace
{

using gpu_resident_detail::Check;

// Centroids per subspace of the side files (8-bit codes).
constexpr std::uint64_t kCentroids = 256;

// Pageable host arrays stage through the driver anyway; 64 MiB pieces keep each call short.
constexpr std::uint64_t kCopyChunkBytes = 64ULL << 20;

// Overflow-checked size arithmetic: absurd header counts are rejected, not wrapped.
std::uint64_t Add(std::uint64_t left, std::uint64_t right)
{
    return CheckedAddOrThrow<std::invalid_argument>(left, right, "PQ arena size overflow");
}

std::uint64_t Multiply(std::uint64_t left, std::uint64_t right)
{
    return CheckedMultiplyOrThrow<std::invalid_argument>(left, right, "PQ arena size overflow");
}

// Byte sizes of the four arrays, in allocation order.
struct ArenaSizes
{
    std::uint64_t codes = 0;
    std::uint64_t offsets = 0;
    std::uint64_t vids = 0;
    std::uint64_t codebook = 0;

    std::uint64_t Total() const
    {
        return Add(Add(codes, offsets), Add(vids, codebook));
    }
};

// Sizes from the header facts (not the vectors), so ValidateSideIndex can compare the two.
ArenaSizes SizesOf(const PqSide::PqSideIndex &pq)
{
    ArenaSizes sizes;
    sizes.codes = Multiply(pq.VectorCount(), pq.Subspaces());
    sizes.offsets = Multiply(Add(pq.PostingCount(), 1), sizeof(std::uint64_t));
    sizes.vids = Multiply(pq.TotalRows(), sizeof(std::int32_t));
    sizes.codebook = Multiply(Multiply(Multiply(pq.Subspaces(), pq.SubDimension()), kCentroids), sizeof(float));
    return sizes;
}

// Rejects unserved types or dimensions, empty tables and arrays that disagree with the header.
void ValidateSideIndex(const PqSide::PqSideIndex &pq, const ArenaSizes &sizes)
{
    if (!MakeGpuNumericContract(pq.ValueType(), int(pq.Dimension())).supported)
        throw std::invalid_argument("PQ arena: value type or dimension not served by the GPU");
    if (pq.Subspaces() == 0 || pq.SubDimension() == 0 || pq.VectorCount() == 0 || pq.PostingCount() == 0)
        throw std::invalid_argument("PQ arena needs a loaded, non-empty side index");

    const std::vector<std::uint64_t> &offsets = pq.ListOffsets();
    const bool consistent = pq.CodeTable().size() == sizes.codes &&
                            offsets.size() * sizeof(std::uint64_t) == sizes.offsets &&
                            pq.ListVids().size() * sizeof(std::int32_t) == sizes.vids &&
                            pq.CodebookByCoordinate().size() * sizeof(float) == sizes.codebook &&
                            offsets.front() == 0 && offsets.back() == pq.TotalRows();
    if (!consistent)
        throw std::invalid_argument("PQ arena: side index arrays disagree with their header");
}

// Synchronous chunked host-to-device copy; the host array may be released on return.
void CopyToDevice(void *device, const void *host, std::uint64_t bytes)
{
    auto *target = static_cast<unsigned char *>(device);
    const auto *source = static_cast<const unsigned char *>(host);

    for (std::uint64_t done = 0; done < bytes;)
    {
        const std::uint64_t piece = (std::min)(kCopyChunkBytes, bytes - done);
        Check(cudaMemcpy(target + done, source + done, piece, cudaMemcpyHostToDevice),
              "cudaMemcpy PQ arena");
        done += piece;
    }
}

// Owner of one device array (router error conventions); byte counts were checked by SizesOf.
template <typename T>
using DeviceArray =
    gpu_resident_detail::CudaDeviceArray<T, gpu_resident_detail::CudaOwnerConventions::Router>;

// Allocates and synchronously fills `array` on the current device; null for an empty vector.
template <typename T> const T *Upload(DeviceArray<T> &array, const std::vector<T> &host)
{
    array.Allocate(host.size());
    CopyToDevice(array.data, host.data(), array.Bytes());
    return array.data;
}

} // namespace

// The four device arrays of an arena; each owner frees its allocation.
struct PqArena::Arrays
{
    DeviceArray<std::uint8_t> codes;        // [vectorCount][subspaces] PQ codes in VID order
    DeviceArray<std::uint64_t> listOffsets; // [postingCount + 1] list starts in listVids
    DeviceArray<std::int32_t> listVids;     // [TotalRows()] member VIDs in on-SSD row order
    DeviceArray<float> codebook;            // [subspaces][subDimension][256] centroids
};

PqArena::PqArena() = default;

std::shared_ptr<const PqArena> PqArena::Create(int device, const PqSide::PqSideIndex &pq)
{
    // Phase 1: sizes and consistency, before any allocation.
    const ArenaSizes sizes = SizesOf(pq);
    ValidateSideIndex(pq, sizes);
    const std::uint64_t total = sizes.Total();

    const std::chrono::steady_clock::time_point begin = std::chrono::steady_clock::now();
    Check(cudaSetDevice(device), "cudaSetDevice PQ arena");

    std::size_t freeBytes = 0;
    std::size_t totalBytes = 0;
    Check(cudaMemGetInfo(&freeBytes, &totalBytes), "cudaMemGetInfo");
    if (total > freeBytes)
        throw std::runtime_error("PQ arena exceeds free device memory");

    // Phase 2: allocate and copy. The owner exists before the first cudaMalloc, so a failure
    // frees earlier allocations. Copies are synchronous: no kernel sees a partly copied array.
    std::shared_ptr<PqArena> arena(new PqArena());
    arena->m_device = device;
    arena->m_arrays = std::make_unique<Arrays>();

    Arrays &arrays = *arena->m_arrays;
    PqDeviceView &view = arena->m_view;

    view.codes = Upload(arrays.codes, pq.CodeTable());
    view.listOffsets = Upload(arrays.listOffsets, pq.ListOffsets());
    view.listVids = Upload(arrays.listVids, pq.ListVids());
    view.codebook = Upload(arrays.codebook, pq.CodebookByCoordinate());

    // Phase 3: scalar facts of the view and the creation cost.
    view.vectorCount = pq.VectorCount();
    view.postingCount = pq.PostingCount();
    view.subspaces = pq.Subspaces();
    view.subDimension = pq.SubDimension();
    view.dimension = pq.Dimension();

    arena->m_deviceBytes = total;
    arena->m_uploadNs =
        static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                       std::chrono::steady_clock::now() - begin)
                                       .count());
    return arena;
}

PqArena::~PqArena()
{
    // The backend drained its streams before releasing the arena, so no kernel reads it now.
    // Make its device current for the cudaFree calls of m_arrays after this body.
    cudaSetDevice(m_device);
}

} // namespace RVECTOR
} // namespace SPTAG
