// HeadMatrix router: GPU head search over the SPANN heads, replacing the CPU BKT head search.
// Stage 1 picks the probeCount nearest group centroids (GEMM), Stage 2 scores their heads exactly,
// Stage 3 returns the `capacity` nearest heads. CUDA-free header (HeadMatrixRouter.cu).
#pragma once

#include "inc/Core/Common.h"
#include "inc/Core/RVector/HeadMatrix/HeadMatrixLayout.h"
#include "inc/Core/SearchResult.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>

// Opaque CUDA stream handle (cudaStream_t is CUstream_st *), global like in the CUDA headers.
struct CUstream_st;

namespace SPTAG
{
namespace RVECTOR
{

// Largest supported dimension: Stage 2 stages one query row in shared memory as 4-byte values.
constexpr int HeadMatrixMaxDimension = 12288;

// Static settings of one router and of the device k-means that builds its layout.
struct HeadMatrixRouterConfig
{
    int device = 0;

    // Head and query element type (UInt8, Int8 or Float) and dimension.
    VectorValueType valueType = VectorValueType::Undefined;
    int dimension = 0;

    DistCalcMethod distCalcMethod = DistCalcMethod::L2;

    int maxCapacity = 1024;
    int maxProbeCount = 512;

    // Concurrent RouteBatch callers (more wait); each owns a stream, cuBLAS handle and scratch.
    int syncRouteSlots = 4;

    // Most query rows per device pass; scratch bytes per route slot (rows per pass shrink to fit).
    int maxRowsPerPass = 1024;
    std::uint64_t scratchBytesPerRouteSlot = std::uint64_t(256) << 20;
};

// Read-only access to the head vectors of the head index (head IDs 0..count-1).
struct HeadVectorSource
{
    std::uint64_t count = 0;
    HeadRowAccessor row;                     // raw bytes of a head (dimension * element size)
    std::function<bool(std::uint64_t)> live; // false for deleted heads
};

// Settings of the device k-means that builds a layout.
struct HeadMatrixKMeansOptions
{
    std::uint32_t groupCount = 0;  // requested groups; 0 = AutoHeadMatrixGroupCount(live heads)
    std::uint32_t iterations = 10; // Lloyd iterations after initialization
    std::uint64_t seed = 0;        // selects the initial centroids
    std::uint64_t identityStride = HeadMatrixDefaultIdentityStride;
};

// What a layout build or router creation did; reported in logs and diagnostics.
struct HeadMatrixBuildReport
{
    std::uint64_t liveHeads = 0;
    std::uint64_t headsAfterLayout = 0; 
    std::uint32_t emptyGroupsDropped = 0;
    double milliseconds = 0; 
};

// One routed head from EnqueueHeadRoute2: head ID (-1 = padding) and index-metric distance.
struct HeadMatrixRouteEntry
{
    std::int32_t headID;
    float distance;
};

// Device scratch of one stream-ordered routing caller (one per GPU slot). One enqueued route at
// a time; the caller orders reuse with CUDA events. Destroy it before the router.
class HeadMatrixRouteScratch
{
  public:
    virtual ~HeadMatrixRouteScratch() = default;

    virtual const HeadMatrixRouteEntry *DeviceResults() const = 0;

    virtual std::uint64_t DeviceBytes() const = 0;
};

// Stream-ordered request; every pointer is caller-owned device memory, unchanged until done.
struct HeadMatrixDeviceRouteRequest
{
    const void *typedQueries = nullptr;
    const float *queryMatrix = nullptr;
    const std::uint8_t *rowMask = nullptr;

    int rows = 0;
    int capacity = 0;   // heads per row (1..the route scratch's maxCapacity)
    int probeCount = 0; // groups per row (clamped to the router's maximum)
};

// Router over the heads live at creation, fixed while it lives. Thread-safe: RouteBatch may be
// called concurrently (callers beyond `syncRouteSlots` wait).
class IHeadMatrixRouter
{
  public:
    virtual ~IHeadMatrixRouter() = default;

    // Writes count * capacity results row-major: the `capacity` nearest heads per query in
    // ascending (distance, head ID) order, padded with VID = -1 and Dist = MaxDist. Throws
    // std::invalid_argument for bad arguments and std::runtime_error for device failures.
    virtual void RouteBatch(const void *queries, std::size_t count, std::size_t strideElements,
                            int capacity, int probeCount, BasicResult *output) = 0;

    // Returns null and sets `error` when free device memory cannot hold the scratch; throws
    // std::invalid_argument for invalid sizes.
    virtual std::unique_ptr<HeadMatrixRouteScratch> CreateRouteScratch(int maxRows, int maxCapacity,
                                                                       std::string &error) = 0;

    // Device bytes CreateRouteScratch would allocate, without allocating.
    virtual std::uint64_t RouteScratchBytes(int maxRows, int maxCapacity) const = 0;

    // Enqueues Stages 1-3 on `stream` without host sync; results match RouteBatch. The router's
    // device must be current; the caller records its own completion event. Throws
    // std::invalid_argument for a request the scratch cannot hold or without queryMatrix.
    virtual void EnqueueHeadRoute2(const HeadMatrixDeviceRouteRequest &request,
                                   HeadMatrixRouteScratch &scratch, ::CUstream_st *stream) = 0;

    virtual int Device() const = 0;
    virtual VectorValueType ValueType() const = 0;
    virtual int Dimension() const = 0;
    virtual DistCalcMethod Metric() const = 0;

    // Space-separated head_matrix_* key=value counters.
    virtual std::string Diagnostics() const = 0;

    // Device bytes allocated by the router.
    virtual std::uint64_t DeviceBytes() const = 0;

    // Groups and heads placed in the arena.
    virtual std::uint32_t GroupCount() const = 0;
    virtual std::uint64_t RoutedHeadCount() const = 0;

    // Device head vectors [RoutedHeadCount(), Dimension()], one row per arena position. Read-only
    // after creation, so any stream may read it while the caller holds the router.
    virtual const void *DeviceHeadArena() const = 0;

    virtual void HeadArenaPositions(const SizeType *headIDs, std::size_t count,
                                    std::uint32_t *positions) const = 0;
};

bool HeadMatrixRouterSupports(VectorValueType valueType, int dimension);

HeadMatrixLayout BuildHeadMatrixLayoutOnDevice(const HeadMatrixRouterConfig &config,
                                               const HeadVectorSource &heads,
                                               const HeadMatrixKMeansOptions &options,
                                               HeadMatrixBuildReport &report);

std::shared_ptr<IHeadMatrixRouter> CreateHeadMatrixRouter(const HeadMatrixRouterConfig &config,
                                                          const HeadMatrixLayout &layout,
                                                          const HeadVectorSource &heads,
                                                          HeadMatrixBuildReport &report);

} // namespace RVECTOR
} // namespace SPTAG
