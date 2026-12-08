// CUDA implementation of the GPU head matrix router. Its .cuh fragments are included into this
// translation unit (no relocatable device code).
//
// Device data (written once at creation):
//   centroids      [groups, dimension] float   k-means group means
//   centroidNorms  [groups] float              |centroid|^2 for Stage 1
//   groupEntry     [groups] uint64             (start << 32 | length) of every group
//   headArena      [heads, dimension] T        live heads contiguous per group, no free positions
//   positionHeadID [heads] int32               head ID of every arena position
//
// One pass of up to `rowsPerPass` queries: convert to FP32 (device routes bring their own FP32
// rows); Stage 1 GEMM picks the probeCount groups with the smallest |c|^2 - 2 q.c; Stage 2 scores
// every head of each probed group; Stage 3 selects and sorts the `capacity` smallest keys.
// Distances are exact for UInt8/Int8 (int32 accumulation) and fp32 for Float.
//
// Group keep: each Stage 2 block keeps only its group's `capacity` smallest keys, which still
// contain the row's global top-capacity; Stage 3 selects from that compact buffer.
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <thrust/execution_policy.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>

#include <type_traits>

#include "inc/Core/RVector/HeadMatrix/HeadMatrixRouter.h"
#include "inc/Core/RVector/ValueTypeDispatch.h"
#include "src/Core/RVector/Gpu/BlockBitonicSort.cuh"
#include "src/Core/RVector/Gpu/CudaCheck.h"
#include "src/Core/RVector/Gpu/CudaOwners.h"

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace SPTAG
{
namespace RVECTOR
{
namespace
{

using gpu_resident_detail::Check;
using gpu_resident_detail::CheckBlas;

// ---------------------------------------------------------------------------------------------
// Host helpers: error checks and RAII owners of CUDA resources
// ---------------------------------------------------------------------------------------------

// RAII owners shared with the resident backend, with the router's error-text conventions.
// The owning router frees device arrays with its device current.
using gpu_resident_detail::CudaOwnerConventions;
template <typename T>
using DeviceArray = gpu_resident_detail::CudaDeviceArray<T, CudaOwnerConventions::Router>;
template <typename T>
using PinnedArray = gpu_resident_detail::CudaPinnedArray<T, CudaOwnerConventions::Router>;
using Stream = gpu_resident_detail::CudaStream;
using BlasHandle = gpu_resident_detail::CudaBlasHandle<CudaOwnerConventions::Router>;

// Stream priority range of the device: route slots run at `highest`.
using gpu_resident_detail::QueryStreamPriorities;
using gpu_resident_detail::StreamPriorities;

// Makes `device` current for the guard's lifetime and restores the caller's device after.
class ScopedDevice
{
  public:
    explicit ScopedDevice(int device)
    {
        Check(cudaGetDevice(&previous_), "cudaGetDevice");
        if (previous_ != device)
            Check(cudaSetDevice(device), "cudaSetDevice");
    }

    ~ScopedDevice()
    {
        int current = -1;
        if (cudaGetDevice(&current) == cudaSuccess && current != previous_)
            cudaSetDevice(previous_);
    }

    ScopedDevice(const ScopedDevice &) = delete;
    ScopedDevice &operator=(const ScopedDevice &) = delete;

  private:
    int previous_ = 0;
};

// dots = centroids[groups, dim] * matrix[rows, dim]^T, column-major: row r's scores are contiguous
// at dots + r * groups (row-major [n, dim] is column-major [dim, n], hence op(A) = A^T).
void GemmCentroidDots(cublasHandle_t blas, const float *centroids, int groups, const float *matrix,
                      int rows, int dimension, float *dots)
{
    const float alpha = 1.0f;
    const float beta = 0.0f;
    CheckBlas(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, groups, rows, dimension, &alpha,
                           centroids, CUDA_R_32F, dimension, matrix, CUDA_R_32F, dimension, &beta,
                           dots, CUDA_R_32F, groups, CUBLAS_COMPUTE_32F_PEDANTIC,
                           CUBLAS_GEMM_DEFAULT),
              "cublasGemmEx");
}

// Device helpers (ordered keys, block select and sort) and distance policies.
#include "HeadMatrixSelect.cuh"

// Route kernels (stages 1-3) and the k-means statistics kernels.
#include "HeadMatrixRouteKernels.cuh"

// Head staging, nearest-centroid assignment and the device k-means.
#include "HeadMatrixKMeans.cuh"

// ---------------------------------------------------------------------------------------------
// Router
// ---------------------------------------------------------------------------------------------

// Device scratch of Stages 1-3 plus the route results (sized by Router::PassScratchBytes). Every
// array but `results` holds one pass and is reused by the next (the stream orders the reuse);
// `results` is [rowsPerPass, maxCapacity] in a sync route slot, [maxRows, maxCapacity] in a route
// scratch.
struct PassScratch
{
    DeviceArray<float> dots;                    // [rowsPerPass, groups] Stage 1 GEMM output
    DeviceArray<unsigned int> probeStart;       // [rowsPerPass, maxProbe] chosen group starts
    DeviceArray<unsigned int> probeLength;      // [rowsPerPass, maxProbe]
    DeviceArray<unsigned int> probeOffsets;     // [rowsPerPass, maxProbe]
    DeviceArray<unsigned int> rowCandidates;    // [rowsPerPass]
    DeviceArray<unsigned long long> candidates; // candidateCapacity keys (rows * stride per pass)
    DeviceArray<RouteEntry> results;            // route results

    // Group keep: compact layout and keys.
    DeviceArray<unsigned int> probeKeptOffsets;  // [rowsPerPass, maxProbe]
    DeviceArray<unsigned int> rowKept;           // [rowsPerPass]
    DeviceArray<unsigned long long> compactKeys; // compactCapacity keys

    // The caller makes the owning device current.
    void Release()
    {
        dots.Release();
        probeStart.Release();
        probeLength.Release();
        probeOffsets.Release();
        rowCandidates.Release();
        candidates.Release();
        results.Release();
        probeKeptOffsets.Release();
        rowKept.Release();
        compactKeys.Release();
    }
};

// Scratch, streams and pinned staging of one sync route slot (one concurrent RouteBatch caller).
template <typename T> struct SyncRouteSlot
{
    std::unique_ptr<Stream> stream;
    std::unique_ptr<BlasHandle> blas;
    DeviceArray<T> typedQueries; // [rowsPerPass, dimension]

    // [rowsPerPass, dimension] FP32 copy of typedQueries for the Stage 1 GEMM.
    DeviceArray<float> queryMatrix;
    PassScratch pass; // stage scratch, results [rowsPerPass, maxCapacity]
    PinnedArray<T> hostQueries;
    PinnedArray<RouteEntry> hostResults;
    PinnedArray<unsigned int> hostCandidates;

    // Kept counts copied back for head_matrix_kept_candidates.
    PinnedArray<unsigned int> hostKept; // [rowsPerPass]
};

// Route scratch of one device routing caller: one pass of stage scratch and a whole request's
// results, allocated on `device`.
template <typename T> struct RouteScratch final : public HeadMatrixRouteScratch
{
    int device = 0;
    int maxRows = 0;
    int maxCapacity = 0;
    std::uint64_t bytes = 0;
    std::shared_ptr<std::atomic<std::uint64_t>> charge; // router counter of route scratch bytes

    std::unique_ptr<BlasHandle> blas; // rebound to the caller's stream per enqueue

    // No conversion matrix: the request supplies FP32 rows.
    PassScratch pass;

    ~RouteScratch() override
    {
        // Free with the owning device current, then return the bytes to the router's budget.
        int previous = 0;
        const bool restore = cudaGetDevice(&previous) == cudaSuccess && previous != device;
        if (restore)
            cudaSetDevice(device);

        blas.reset();
        pass.Release();
        if (restore)
            cudaSetDevice(previous);

        if (charge)
            charge->fetch_sub(bytes);
    }

    const HeadMatrixRouteEntry *DeviceResults() const override
    {
        return pass.results.data;
    }

    std::uint64_t DeviceBytes() const override
    {
        return bytes;
    }
};

template <typename T> class Router final : public IHeadMatrixRouter
{
    // Route pass members are defined in HeadMatrixRouterPass.cuh.
  public:
    Router(const HeadMatrixRouterConfig &config, const HeadMatrixLayout &layout,
           const HeadVectorSource &heads, HeadMatrixBuildReport &report)
        : config_(config), dot_(config.distCalcMethod != DistCalcMethod::L2),
          groups_(layout.groupCount)
    {
        const std::chrono::steady_clock::time_point started = std::chrono::steady_clock::now();
        const int dimension = config.dimension;
        ScopedDevice device(config.device);
        Stream setupStream;
        BlasHandle setupBlas(setupStream.value);

        // Stage 2 (small instance, ~6 KiB shared per block) prefers a large L1 for its head-row
        // reads. Only a launch preference; results do not change. The large instance keeps the
        // driver default.
        Check(cudaFuncSetAttribute(dot_ ? ScoreProbeGroups<T, DotDistancePolicy<T>, SmallSelect>
                                        : ScoreProbeGroups<T, DistancePolicy<T>, SmallSelect>,
                                   cudaFuncAttributePreferredSharedMemoryCarveout,
                                   Stage2SharedCarveoutPercent),
              "cudaFuncSetAttribute ScoreProbeGroups carveout");

        // Group of every live head: the layout's group, or later its nearest centroid if uncovered.
        std::vector<std::int32_t> headGroup(heads.count, -1);
        std::vector<std::uint64_t> uncovered;
        
        for (std::uint64_t id = 0; id < heads.count; ++id)
        {
            if (!heads.live(id))
                continue;
            if (id < layout.headCount && layout.headGroup[id] >= 0)
                headGroup[id] = layout.headGroup[id];
            else
                uncovered.push_back(id);
        }

        centroids_.Allocate(layout.centroids.size());
        Check(cudaMemcpy(centroids_.data, layout.centroids.data(), centroids_.Bytes(),
                         cudaMemcpyHostToDevice),
              "cudaMemcpy centroids");

        const std::vector<float> norms = CentroidNorms(layout.centroids, dimension);
        centroidNorms_.Allocate(norms.size());
        Check(cudaMemcpy(centroidNorms_.data, norms.data(), centroidNorms_.Bytes(),
                         cudaMemcpyHostToDevice),
              "cudaMemcpy centroid norms");

        // Uncovered heads join their nearest centroid (computed on the device).
        if (!uncovered.empty())
        {
            DeviceArray<T> typed;
            DeviceArray<std::int32_t> assigned;
            typed.Allocate(uncovered.size() * std::size_t(dimension));
            assigned.Allocate(uncovered.size());

            UploadRows<T>(heads, uncovered, dimension, setupStream.value, typed.data);
            AssignNearest<T>(setupBlas.value, setupStream.value, typed.data, uncovered.size(),
                             dimension, centroids_.data, centroidNorms_.data, int(groups_),
                             assigned.data, std::uint64_t(256) << 20);

            std::vector<std::int32_t> hostAssigned(uncovered.size());
            Check(cudaMemcpy(hostAssigned.data(), assigned.data, assigned.Bytes(),
                             cudaMemcpyDeviceToHost),
                  "cudaMemcpy assigned");
            for (std::size_t index = 0; index < uncovered.size(); ++index)
                headGroup[uncovered[index]] = hostAssigned[index];
        }

        // Inner-product metrics rank groups by the largest q.c: zero the routing norms. The
        // layout and the assignment above stay L2.
        if (dot_)
            Check(cudaMemset(centroidNorms_.data, 0, centroidNorms_.Bytes()),
                  "cudaMemset centroid norms");

        // Counting sort of live heads by group (ascending head ID within a group): group g starts
        // where group g - 1 ends, so the arena holds exactly the live heads.
        std::vector<std::uint64_t> lengths(groups_, 0);
        std::uint64_t live = 0;
        for (std::int32_t group : headGroup)
        {
            if (group >= 0)
            {
                ++lengths[group];
                ++live;
            }
        }

        std::vector<std::uint64_t> starts(groups_, 0);
        std::uint64_t running = 0;
        for (std::uint32_t group = 0; group < groups_; ++group)
        {
            starts[group] = running;
            running += lengths[group];
        }

        arenaPositions_ = running;

        // Arena positions are 32-bit.
        if (arenaPositions_ > std::uint64_t((std::numeric_limits<std::uint32_t>::max)()))
            throw std::invalid_argument("Head matrix router: too many heads");

        routedHeads_ = live;
        maxGroupLength_ = *std::max_element(lengths.begin(), lengths.end());

        // placedHeads[i] is placed at placedPositions[i]; positionHeadID is the inverse.
        std::vector<std::uint64_t> placedHeads;
        placedHeads.reserve(live);
        std::vector<std::uint64_t> placedPositions;
        placedPositions.reserve(live);
        std::vector<std::int32_t> positionHeadID(arenaPositions_, -1);
        std::vector<std::uint64_t> cursor(starts.begin(), starts.end());
        for (std::uint64_t id = 0; id < heads.count; ++id)
        {
            const std::int32_t group = headGroup[id];
            if (group < 0)
                continue;

            const std::uint64_t position = cursor[group]++;
            placedHeads.push_back(id);
            placedPositions.push_back(position);
            positionHeadID[position] = std::int32_t(id);
        }

        headPosition_.assign(std::size_t(heads.count), NoArenaPosition);
        for (std::size_t placed = 0; placed < placedHeads.size(); ++placed)
            headPosition_[placedHeads[placed]] = std::uint32_t(placedPositions[placed]);

        // candidateBound_[p] = sum of the p largest groups: the candidate bound for p probes.
        std::vector<std::uint64_t> sorted(lengths);
        std::sort(sorted.begin(), sorted.end(), std::greater<std::uint64_t>());
        candidateBound_.assign(std::size_t(groups_) + 1, 0);
        for (std::uint32_t group = 0; group < groups_; ++group)
            candidateBound_[group + 1] = candidateBound_[group] + sorted[group];

        // Stage 1 scores and candidate keys each get half of a slot's scratch; one row of the
        // largest probe bound always fits.
        maxProbe_ = (std::min)(config.maxProbeCount, int(groups_));
        const std::uint64_t half = config.scratchBytesPerRouteSlot / 2;
        rowsPerPass_ = int(
            (std::min<std::uint64_t>)(config.maxRowsPerPass,
                                      (std::max<std::uint64_t>)(1, half / (std::uint64_t(groups_) *
                                                                           sizeof(float)))));
        candidateCapacity_ =
            (std::max<std::uint64_t>)(half / sizeof(unsigned long long),
                                      candidateBound_[maxProbe_]);

        // Compact buffer: a quarter of the candidate keys, at least one full row at max capacity.
        compactCapacity_ =
            (std::max<std::uint64_t>)(candidateCapacity_ / 4,
                                      MaxProbes() * std::uint64_t(config.maxCapacity));

        // Planned device bytes: arena, position head IDs, centroids, group table and sync slots.
        const std::uint64_t rowBytes = sizeof(T) * std::uint64_t(dimension);
        std::uint64_t planned = arenaPositions_ * rowBytes +
                                arenaPositions_ * sizeof(std::int32_t) + centroids_.Bytes() +
                                centroidNorms_.Bytes() +
                                std::uint64_t(groups_) * sizeof(unsigned long long);
        planned += std::uint64_t(config.syncRouteSlots) * SyncRouteSlotDeviceBytes(rowBytes);

        std::size_t freeBytes = 0;
        std::size_t totalBytes = 0;
        Check(cudaMemGetInfo(&freeBytes, &totalBytes), "cudaMemGetInfo");
        if (planned > freeBytes)
            throw std::runtime_error("Head matrix router exceeds free device memory");

        std::vector<unsigned long long> entries(groups_);
        for (std::uint32_t group = 0; group < groups_; ++group)
            entries[group] = PackEntry(starts[group], lengths[group]);

        groupEntry_.Allocate(entries.size());
        Check(cudaMemcpy(groupEntry_.data, entries.data(), groupEntry_.Bytes(),
                         cudaMemcpyHostToDevice),
              "cudaMemcpy group entries");

        // Heads are staged in head-ID order and scattered to their positions.
        headArena_.Allocate(arenaPositions_ * std::size_t(dimension));
        UploadRowsToPositions<T>(heads, placedHeads, placedPositions, dimension, setupStream.value,
                                 headArena_.data);

        sourceHeadID_.Allocate(arenaPositions_);
        Check(cudaMemcpy(sourceHeadID_.data, positionHeadID.data(), sourceHeadID_.Bytes(),
                         cudaMemcpyHostToDevice),
              "cudaMemcpy position head IDs");

        // Route slots run on the highest-priority streams.
        streamPriorities_ = QueryStreamPriorities();

        syncRouteSlots_.resize(config.syncRouteSlots);
        for (int index = 0; index < config.syncRouteSlots; ++index)
        {
            syncRouteSlots_[index] = std::make_unique<SyncRouteSlot<T>>();
            AllocateSyncRouteSlot(*syncRouteSlots_[index]);
            freeSyncRouteSlots_.push_back(index);
        }

        // Callers' route streams are non-blocking and not ordered after the legacy-stream copies
        // above, so synchronize the device once before handing out the router.
        Check(cudaDeviceSynchronize(), "cudaDeviceSynchronize router creation");

        report.liveHeads = live;
        report.headsAfterLayout = uncovered.size();
        report.emptyGroupsDropped = 0;
        report.milliseconds =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started)
                .count();

        headsAfterLayout_ = uncovered.size();
        buildMilliseconds_ = report.milliseconds;
        deviceBytes_ = planned;
    }

    ~Router() override
    {
        // Free with the router's device current.
        int previous = 0;
        const bool restore = cudaGetDevice(&previous) == cudaSuccess && previous != config_.device;
        if (restore)
            cudaSetDevice(config_.device);

        syncRouteSlots_.clear();
        headArena_.Release();
        sourceHeadID_.Release();
        groupEntry_.Release();
        centroids_.Release();
        centroidNorms_.Release();

        if (restore)
            cudaSetDevice(previous);
    }

    void RouteBatch(const void *queries, std::size_t count, std::size_t strideElements,
                    int capacity, int probeCount, BasicResult *output) override;

    std::unique_ptr<HeadMatrixRouteScratch> CreateRouteScratch(int maxRows, int maxCapacity,
                                                               std::string &error) override;

    void EnqueueHeadRoute2(const HeadMatrixDeviceRouteRequest &request,
                           HeadMatrixRouteScratch &scratch, ::CUstream_st *stream) override;

    int Device() const override
    {
        return config_.device;
    }

    VectorValueType ValueType() const override
    {
        return config_.valueType;
    }

    int Dimension() const override
    {
        return config_.dimension;
    }

    DistCalcMethod Metric() const override
    {
        return config_.distCalcMethod;
    }

    std::string Diagnostics() const override
    {
        std::ostringstream text;
        text << "head_matrix_groups=" << groups_ << " head_matrix_heads=" << routedHeads_
             << " head_matrix_heads_after_layout=" << headsAfterLayout_
             << " head_matrix_device_bytes=" << deviceBytes_
             << " head_matrix_router_build_ms=" << std::uint64_t(buildMilliseconds_)
             << " head_matrix_route_batches=" << routeBatches_.load(std::memory_order_relaxed)
             << " head_matrix_route_rows=" << routeRows_.load(std::memory_order_relaxed)
             << " head_matrix_route_ns=" << routeNs_.load(std::memory_order_relaxed)
             << " head_matrix_groups_scanned=" << groupsScanned_.load(std::memory_order_relaxed)
             << " head_matrix_heads_scanned=" << headsScanned_.load(std::memory_order_relaxed)
             << " head_matrix_kept_candidates=" << keptCandidates_.load(std::memory_order_relaxed)
             << " head_matrix_device_route_batches="
             << deviceRouteBatches_.load(std::memory_order_relaxed)
             << " head_matrix_device_route_rows="
             << deviceRouteRows_.load(std::memory_order_relaxed)
             << " head_matrix_device_scratch_bytes=" << scratchBytes_->load()
             << " head_matrix_max_group_length=" << maxGroupLength_;
        return text.str();
    }

    std::uint64_t DeviceBytes() const override
    {
        return deviceBytes_;
    }

    std::uint32_t GroupCount() const override
    {
        return groups_;
    }

    std::uint64_t RoutedHeadCount() const override
    {
        return routedHeads_;
    }

    std::uint64_t RouteScratchBytes(int maxRows, int maxCapacity) const override
    {
        // One pass of stage scratch plus the results of a whole request.
        return PassScratchBytes(std::uint64_t(maxRows) * std::uint64_t(maxCapacity));
    }

    const void *DeviceHeadArena() const override
    {
        return headArena_.data;
    }

    void HeadArenaPositions(const SizeType *headIDs, std::size_t count,
                            std::uint32_t *positions) const override
    {
        for (std::size_t index = 0; index < count; ++index)
        {
            const SizeType head = headIDs[index];
            if (head < 0 || std::size_t(head) >= headPosition_.size() ||
                headPosition_[head] == NoArenaPosition)
                throw std::invalid_argument("Head matrix router: head has no arena row");
            positions[index] = headPosition_[head];
        }
    }

  private:
    // Query inputs of one pass: a device route sets inputMatrix; RouteBatch sets convertedMatrix.
    struct PassInputs
    {
        const T *typedQueries = nullptr;       // [rows, dimension] rows of the value type
        const float *inputMatrix = nullptr;    // device route: the caller's FP32 rows
        float *convertedMatrix = nullptr;      // RouteBatch: the sync route slot's FP32 matrix
        const std::uint8_t *rowMask = nullptr; // device route: 0/1 per row (null = every row)
    };

    // Enqueues one pass; `results` is the pass's first result row inside scratch.results.
    void EnqueueStages(cublasHandle_t blas, cudaStream_t stream, const PassInputs &inputs,
                       const PassScratch &scratch, RouteEntry *results, std::size_t rows, int probe,
                       std::uint64_t stride, int capacity);

    std::uint64_t PassScratchBytes(std::uint64_t resultEntries) const;

    void AllocatePassScratch(PassScratch &scratch, std::size_t resultEntries);

    std::size_t RowsPerPass(int probe, std::uint64_t stride, int capacity) const;

    // Exclusive use of one sync route slot for a RouteBatch call (blocks until one is free).
    struct SyncRouteSlotLease
    {
        explicit SyncRouteSlotLease(Router &router) : owner(router)
        {
            std::unique_lock<std::mutex> lock(owner.syncRouteSlotMutex_);
            owner.syncRouteSlotFreed_.wait(lock,
                                           [&] { return !owner.freeSyncRouteSlots_.empty(); });
            index = owner.freeSyncRouteSlots_.back();
            owner.freeSyncRouteSlots_.pop_back();
        }

        ~SyncRouteSlotLease()
        {
            {
                std::lock_guard<std::mutex> lock(owner.syncRouteSlotMutex_);
                owner.freeSyncRouteSlots_.push_back(index);
            }

            owner.syncRouteSlotFreed_.notify_one();
        }

        Router &owner;
        int index = 0;
    };

    std::uint64_t SyncRouteSlotDeviceBytes(std::uint64_t rowBytes) const;

    void AllocateSyncRouteSlot(SyncRouteSlot<T> &slot);

    std::size_t MaxProbes() const;

    static unsigned long long PackEntry(std::uint64_t start, std::uint64_t length)
    {
        return (static_cast<unsigned long long>(start) << 32) | (length & 0xffffffffull);
    }

    std::uint64_t RouteStride(int probe) const;

    HeadMatrixRouterConfig config_;

    // Inner-product distance instead of L2 in Stages 1 and 2.
    bool dot_ = false;

    std::uint32_t groups_ = 0;
    std::uint64_t routedHeads_ = 0; // live heads placed at creation
    std::uint64_t headsAfterLayout_ = 0;
    std::uint64_t deviceBytes_ = 0;
    double buildMilliseconds_ = 0;

    int maxProbe_ = 1;
    int rowsPerPass_ = 1;
    std::uint64_t candidateCapacity_ = 0;
    std::uint64_t compactCapacity_ = 0; // group keep compact keys per route slot
    std::vector<std::uint64_t> candidateBound_;
    std::uint64_t maxGroupLength_ = 0;
    StreamPriorities streamPriorities_;

    // Device data.
    DeviceArray<float> centroids_;
    DeviceArray<float> centroidNorms_;
    DeviceArray<unsigned long long> groupEntry_;
    DeviceArray<T> headArena_;
    DeviceArray<std::int32_t> sourceHeadID_;
    std::uint64_t arenaPositions_ = 0;

    // Arena position per head ID; NoArenaPosition for a head without a row.
    static constexpr std::uint32_t NoArenaPosition = (std::numeric_limits<std::uint32_t>::max)();
    std::vector<std::uint32_t> headPosition_;

    // Sync route slot pool.
    std::vector<std::unique_ptr<SyncRouteSlot<T>>> syncRouteSlots_;
    std::vector<int> freeSyncRouteSlots_;
    std::mutex syncRouteSlotMutex_;
    std::condition_variable syncRouteSlotFreed_;

    // Counters.
    std::atomic<std::uint64_t> routeBatches_{0};
    std::atomic<std::uint64_t> routeRows_{0};
    std::atomic<std::uint64_t> routeNs_{0};
    std::atomic<std::uint64_t> groupsScanned_{0};
    std::atomic<std::uint64_t> headsScanned_{0};
    std::atomic<std::uint64_t> keptCandidates_{0}; // keys Stage 3 selected from (RouteBatch)
    std::atomic<std::uint64_t> deviceRouteBatches_{0};
    std::atomic<std::uint64_t> deviceRouteRows_{0};

    // Live route scratch bytes; shared so a scratch released after the router is still counted.
    std::shared_ptr<std::atomic<std::uint64_t>> scratchBytes_ =
        std::make_shared<std::atomic<std::uint64_t>>(0);
};

// Router<T> route pass member definitions.
#include "HeadMatrixRouterPass.cuh"

} // namespace

HeadMatrixLayout BuildHeadMatrixLayoutOnDevice(const HeadMatrixRouterConfig &config,
                                               const HeadVectorSource &heads,
                                               const HeadMatrixKMeansOptions &options,
                                               HeadMatrixBuildReport &report)
{
    ValidateConfig(config);

    HeadMatrixLayout layout;
    const auto buildTyped = [&](auto tag) {
        using T = decltype(tag);
        layout = BuildLayoutTyped<T>(config, heads, options, report);
    };

    DispatchValueType<std::uint8_t, std::int8_t, float>(config.valueType, "Head matrix router",
                                                        buildTyped);
    return layout;
}

std::shared_ptr<IHeadMatrixRouter> CreateHeadMatrixRouter(const HeadMatrixRouterConfig &config,
                                                          const HeadMatrixLayout &layout,
                                                          const HeadVectorSource &heads,
                                                          HeadMatrixBuildReport &report)
{
    ValidateConfig(config);
    if (layout.valueType != config.valueType || layout.dimension != config.dimension ||
        layout.groupCount == 0 ||
        layout.centroids.size() != std::size_t(layout.groupCount) * std::size_t(layout.dimension) ||
        layout.headGroup.size() != layout.headCount || layout.headCount > heads.count)
        throw std::invalid_argument(
            "Head matrix router: layout does not match the configuration or heads");

    std::shared_ptr<IHeadMatrixRouter> router;
    const auto createTyped = [&](auto tag) {
        using T = decltype(tag);
        router = std::make_shared<Router<T>>(config, layout, heads, report);
    };

    DispatchValueType<std::uint8_t, std::int8_t, float>(config.valueType, "Head matrix router",
                                                        createTyped);
    return router;
}

} // namespace RVECTOR
} // namespace SPTAG
