// Resident GPU backend of the QueryCache: lookup/gate/posting kernels and the slot-based
// asynchronous submit/poll pipeline. Epoch metadata is built in QueryCacheResidentEpoch.cu; kernels
// and slot state are .cuh fragments included into this file's anonymous namespace.

// The internal header comes first (CUDA, shared Core/GPU and standard headers).
#include "QueryCacheResidentInternal.h"
#include "inc/Core/RVector/HeadMatrix/HeadMatrixRouter.h"

// Device sort shared with HeadMatrixRouter.cu; PqRowSelectKernel.cuh needs it at file scope.
#include "BlockBitonicSort.cuh"

namespace SPTAG
{
namespace RVECTOR
{
namespace
{
// Host helpers shared with QueryCacheResidentEpoch.cu.
using gpu_resident_detail::Check;
using gpu_resident_detail::Add;
using gpu_resident_detail::Multiply;
using gpu_resident_detail::GpuSlotPoolDeviceBytes;
using gpu_resident_detail::GpuSlotPoolPinnedBytes;
using gpu_resident_detail::PlanGpuSlotPartitions;
using gpu_resident_detail::ValidateConfig;
using gpu_resident_detail::RunResidentWithValueType;
using gpu_resident_detail::DeviceArray;
using gpu_resident_detail::PinnedArray;
using gpu_resident_detail::Event;
using gpu_resident_detail::MetadataPageRows;

// Used by PqMissScoreKernel.cuh.
using gpu_resident_detail::DeviceRow;
using gpu_resident_detail::DeviceRowTable;
using gpu_resident_detail::PriorityStream;
using gpu_resident_detail::Epoch;

// cuBLAS handle owner of a GPU slot.
using gpu_resident_detail::BlasHandle;

// Lookup kernels (query conversion, route mask, nearest representatives, gate).
#include "LookupKernels.cuh"

// Posting scoring parts shared with the posting kernel test (InsertUnique, Distance,
// ChooseWorkPartitions, segment-list kernels, partition merge).
#include "PostingScoreKernels.cuh"

// GPU PQ row selection kernel (no relocatable device code).
#include "PqRowSelectKernel.cuh"

// GPU scoring of the misses' covered postings (segment CSR, segment-list kernels).
#include "PqMissScoreKernel.cuh"

// Hit scoring kernels.
#include "HitScoreKernels.cuh"

// Calls fn(T{}, Policy{}) for `valueType` with ResidentDotPolicy<T> (`dot`) or
// ResidentDistancePolicy<T> (L2); the one pairing used by every typed scoring launch.
template <typename Fn> void RunResidentKernel(VectorValueType valueType, bool dot, Fn &&fn)
{
    RunResidentWithValueType(valueType, [&](auto tag) {
        using T = decltype(tag);
        if (dot)
            fn(tag, ResidentDotPolicy<T>{});
        else
            fn(tag, ResidentDistancePolicy<T>{});
    });
}

// Slot (one in-flight batch) and BackendState.
#include "QueryCacheResidentSlot.cuh"

// IGpuResident implementation. Submit enqueues the whole asynchronous pipeline on a free slot;
// the Poll* functions only query events and never block.
class Backend final : public IGpuResident
{
  public:
    explicit Backend(std::unique_ptr<BackendState> state) : state_(std::move(state))
    {
    }

    ~Backend() override
    {
        if (state_ && !state_->Drain())
        {
            // No drain proof: leak the state into the quarantine so buffers outlive GPU work.
            RetainPostingOwner(state_->reservation, state_.get());
            SPTAGLIB_LOG(Helper::LogLevel::LL_Error,
                         "GPU QueryCache backend drain failed; owners retained for restart\n");
            state_.release();
        }
    }

    GpuResidentMemory Memory() const override
    {
        return state_->memory;
    }

    // Submit: QueryCacheResidentSubmit.cuh; polls and Drain: QueryCacheResidentPoll.cuh.
    GpuSubmitStatus Submit(std::shared_ptr<const GpuSubmission> submission,
                            std::string &error) override;
    GpuPollStatus PollNotice(GpuResidentNotice &output, std::string &error) override;
    GpuPollStatus PollRoute(GpuRoutePacket &output, std::string &error) override;
    GpuPollStatus Poll(GpuResidentCompletion &output, std::string &error) override;
    bool Drain(std::string &error) noexcept override;

  private:
    // Enqueue and poll helpers (same two files).
    void EnqueueMissScoring(Slot &slot, cudaStream_t stream);
    static std::uint64_t EventNs(const Event &first, const Event &last);
    void ObservePqSelection(const GpuRoutePacket &packet) const;
    void BuildRoutePacket(const Slot &slot, GpuRoutePacket &packet) const;
    GpuStageMetrics ReadStages(const Slot &slot) const;
    Slot *FreeGpuSlot(std::uint64_t token);
    template <typename Function>
    GpuPollStatus PollInternal(std::string &error, Function &&function);
    template <typename T, typename Policy>
    void EnqueueHitScoring(Slot &slot, DeviceRowTable table, int candidateStride,
                                int unionCapacity);
    void EnqueueHeadRoute(Slot &slot, int blocks);
    void EnqueueGpu(Slot &slot);

    std::unique_ptr<BackendState> state_;
};

// Backend member definitions: submission/enqueue path, then polling/packet path.
#include "QueryCacheResidentSubmit.cuh"
#include "QueryCacheResidentPoll.cuh"


} // namespace

// Checks one selection block's shared memory (dynamic + compiled static + reserved) against the
// device opt-in limit.
void RequirePqSelectionSharedMemory(int device, bool dot, std::uint32_t subspaces,
                                    std::uint32_t routeLimit, std::uint32_t maxRows)
{
    int limit = 0;
    int reserved = 0;
    Check(cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    Check(cudaDeviceGetAttribute(&reserved, cudaDevAttrReservedSharedMemoryPerBlock, device));

    cudaFuncAttributes attributes{};
    Check(cudaFuncGetAttributes(&attributes, dot ? pq_select_detail::PqSelectRows<true>
                                                 : pq_select_detail::PqSelectRows<false>));

    const std::size_t dynamicBytes =
        pq_select_detail::SharedBytes(subspaces, routeLimit, maxRows);
    const std::size_t needed = dynamicBytes + attributes.sharedSizeBytes + std::size_t(reserved);
    if (needed > std::size_t(limit))
        throw std::invalid_argument(
            "GPU PQ selection needs " + std::to_string(needed) +
            " bytes of shared memory per block (" + std::to_string(subspaces) +
            " subspaces, route limit " + std::to_string(routeLimit) + ", R " +
            std::to_string(maxRows) + "), the device allows " + std::to_string(limit));
}

// Validates and queues one GPU PQ selection launch. It runs on `stream`, after the route results
// it reads and before the caller's record copy.
void EnqueuePqRowSelection(const PqRowSelectionLaunch &launch, CUstream_st *stream)
{
    // Shape and pointer checks; a malformed launch is a caller programming error.
    const char *reason = nullptr;
    if (launch.count < 0)
        throw std::invalid_argument("PQ selection: negative query count");
    if (launch.count == 0)
        return;

    if (!PqRowSelectionRulesValid(launch.rules, reason))
        throw std::invalid_argument(std::string("PQ selection: ") + reason);
    if (!MakeGpuNumericContract(launch.valueType, launch.dimension).supported)
        throw std::invalid_argument("PQ selection: value type or dimension not served by the GPU");
    
    const PqDeviceView &pq = launch.pq;
    if (launch.dimension <= 0 || pq.dimension != std::uint32_t(launch.dimension) || pq.subspaces == 0 ||
        pq.subspaces * pq.subDimension != pq.dimension)
        throw std::invalid_argument("PQ selection: query dimension does not match the PQ data");
    if (launch.rules.routeLimit > launch.headCapacity)
        throw std::invalid_argument("PQ selection: route limit exceeds the route capacity");

    const PqRowSelectionShape expectedShape = PqRowSelectionShapeFor(launch.rules);
    if (launch.shape.routeLimit != expectedShape.routeLimit || launch.shape.rowCapacity != expectedShape.rowCapacity)
        throw std::invalid_argument("PQ selection: record shape does not match the rules");
    
    const GpuResidentPostingTableView &table = launch.residentPostings;
    if (table.bucketCount != 0 && ((table.bucketCount & (table.bucketCount - 1)) != 0 ||
                                   table.entries == nullptr || table.buckets == nullptr))
        throw std::invalid_argument("PQ selection: malformed resident posting table");

    if (launch.typedQueries == nullptr || launch.heads == nullptr || launch.rowMask == nullptr ||
        pq.codes == nullptr || pq.listOffsets == nullptr || pq.codebook == nullptr ||
        launch.scratch == nullptr || launch.scratchCursor == nullptr || launch.records == nullptr)
        throw std::invalid_argument("PQ selection: missing device array");

    // The index distance picks the kernel (inner-product or L2 ADC table).
    const auto PqSelectKernel =
        launch.dot ? pq_select_detail::PqSelectRows<true> : pq_select_detail::PqSelectRows<false>;

    // Above the 48 KiB default, raise the kernel's opt-in shared memory limit first.
    const std::size_t shared = pq_select_detail::SharedBytes(
        pq.subspaces, launch.shape.routeLimit, launch.rules.maxRows);
    if (shared + pq_select_detail::kStaticSharedAllowance > 48 * 1024)
    {
        Check(cudaFuncSetAttribute(PqSelectKernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   static_cast<int>(shared)),
              "cudaFuncSetAttribute PQ selection shared memory");
    }

    // Each launch reserves scratch from zero; one block per query.
    Check(cudaMemsetAsync(launch.scratchCursor, 0, sizeof(unsigned long long), stream));
    PqSelectKernel<<<launch.count, pq_select_detail::kThreads, shared, stream>>>(launch);
    Check(cudaGetLastError());
}

// Creates the backend: validates config, reserves a quarantine entry, caches occupancy, plans
// partition scratch, accounts memory and preallocates the GPU slots.
std::unique_ptr<IGpuResident> CreateGpuQCResident(const GpuResidentConfig &config)
{
    ValidateConfig(config);

    // Every submission routes on the device (no CPU fallback), so a router is required.
    if (!config.headRouter || config.headRouteMaxCapacity < 1 || config.headRouteProbeCount < 1)
        throw std::invalid_argument("GPU QueryCache backend needs a device head router");

    // Observation is required; the backend counts into it without null checks.
    if (!config.observation)
        throw std::invalid_argument("GPU QueryCache backend: observation collector required");
    
    auto state = std::make_unique<BackendState>();
    state->config = config;

    // PQ record shape, fixed by config.pqRules for the backend's lifetime.
    state->pqShape = PqRowSelectionShapeFor(config.pqRules);

    if (!ReservePostingOwner(config.device, state->reservation))
        throw std::runtime_error("Resident backend quarantine reservation unavailable");
    Check(cudaSetDevice(config.device));

    cudaDeviceProp properties{};
    Check(cudaGetDeviceProperties(&properties, config.device));

    if (properties.warpSize != 32 || properties.maxThreadsPerBlock < 128)
        throw std::runtime_error("Resident kernels require 32-lane warps and 128-thread blocks");

    // Refuse a route that exceeds the selection kernel's shared memory now, not at launch.
    if (config.pqArena)
        RequirePqSelectionSharedMemory(config.device, GpuDotMetric(config.headRouter->Metric()),
                                       config.pqArena->View().subspaces,
                                       std::uint32_t(config.pqRules.routeLimit),
                                       config.pqRules.maxRows);

    // Occupancy is kernel- and dtype-specific; cache it once for per-batch launch selection.
    const auto initializeDevice = [&](auto kernel, GpuLaunchDevice &device) {
        device.warpSize = properties.warpSize;
        device.multiprocessors = properties.multiProcessorCount;
        device.maxThreadsPerBlock = properties.maxThreadsPerBlock;

        Check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&device.activeBlocks32, kernel, 32, 0));
        Check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&device.activeBlocks128, kernel, 128, 0));
        if (properties.maxThreadsPerBlock >= 256)
            Check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&device.activeBlocks256, kernel, 256, 0));

        // Validate the descriptor now rather than at the first Submit.
        (void)PickGpuKernelShape(device, 1, 1, 1);
    };

    // Kernels are instantiated for the router's one element type and distance.
    state->dot = GpuDotMetric(config.headRouter->Metric());
    state->dotBaseSquare = GpuDotBaseSquare(config.headRouter->ValueType());
    
    const auto initializeTyped = [&](auto tag, auto policy) {
        using T = decltype(tag);
        using Policy = decltype(policy);

        // The partition kernel scores hits at every capacity.
        initializeDevice(SearchResidentPartitions<T, Policy>, state->partitionDevice);

        // The segment-list kernel serves only miss scoring (needs a PQ arena).
        if (config.pqArena)
            initializeDevice(SearchPostingSegments<T, Policy>, state->postingDevice);
    };

    RunResidentKernel(config.headRouter->ValueType(), state->dot, initializeTyped);

    // One partition Top-K scratch reservation for all slots; the merge kernel needs occupancy
    // only when partitions can cooperate (capacity > 1).
    state->partitionReservation = PlanGpuSlotPartitions(config);
    const GpuPartitionReservation &partitionReservation = state->partitionReservation;
    if (partitionReservation.capacity > 1)
        initializeDevice(MergeResidentPartitions, state->mergeDevice);

    // Memory reported through Memory(): all GPU slots, including partition scratch.
    state->memory.deviceBytes = GpuSlotPoolDeviceBytes(config, partitionReservation);
    state->memory.pinnedBytes = GpuSlotPoolPinnedBytes(config);
    state->memory.partitionCapacity = partitionReservation.capacity;
    state->memory.partitionScratchBytes =
        Multiply(config.gpuSlots, partitionReservation.deviceBytes);
    state->memory.partitionTopKBytes = Multiply(config.gpuSlots, partitionReservation.topKBytes);

    // Preallocate bounded GPU slots; client or worker count adds no VRAM.
    for (int index = 0; index < config.gpuSlots; ++index)
    {
        state->gpuSlots.push_back(std::make_unique<Slot>());
        state->gpuSlots.back()->Initialize(config, partitionReservation);
    }

    // Every GPU slot needs a route scratch from the router on this device. Any refusal fails the
    // backend; built slots return their scratch when `state` is destroyed.
    {
        std::string reason;

        // The element type was already accepted when the kernels were chosen.
        bool routing = config.headRouter->Device() == config.device;
        if (!routing)
            reason = "router device mismatch";

        for (std::size_t index = 0; routing && index < state->gpuSlots.size(); ++index)
        {
            try
            {
                routing = state->gpuSlots[index]->InitializeRoute(config, partitionReservation,
                                                                  state->pqShape, reason);
            }
            catch (const std::exception &failure)
            {
                routing = false;
                reason = failure.what();
            }
        }

        if (!routing)
            throw std::runtime_error("GPU QueryCache device head routing unavailable: " + reason);

        // Route scratch counts against the router budget; flag buffers and pinned staging are
        // slot memory.
        const GpuSlotRouteBytes routeArrays =
            GpuSlotRouteMemory(config.maxBatch, config.headRouteMaxCapacity);
        std::uint64_t routeDevice = 0;
        for (const auto &slot : state->gpuSlots)
            routeDevice =
                Add(routeDevice, Add(slot->routeScratch->DeviceBytes(), routeArrays.device));

        std::uint64_t pinnedPerGpuSlot = routeArrays.pinned;
        if (config.pqArena)
        {
            // Per-slot PQ selection and miss buffers at the planned partition capacity
            // (the GPU memory plan used the largest).
            const PqGpuSlotBytes pqArrays = PqGpuSlotMemory(
                config.maxBatch, config.maxK, config.pqRules.routeLimit,
                partitionReservation.capacity, config.pqScratchBytes, state->pqShape.RecordBytes());
            routeDevice = Add(routeDevice, Multiply(config.gpuSlots, pqArrays.device));
            pinnedPerGpuSlot = Add(pinnedPerGpuSlot, pqArrays.pinned);
        }

        state->memory.routeDeviceBytes = routeDevice;
        state->memory.routePinnedBytes = Multiply(config.gpuSlots, pinnedPerGpuSlot);
        state->memory.pinnedBytes = Add(state->memory.pinnedBytes, state->memory.routePinnedBytes);
    }

    SPTAGLIB_LOG(Helper::LogLevel::LL_Info,
                 "GPU QueryCache resident initialized: device=%d slots=%d batch=%d K=%d "
                 "lookup=pedantic_gemm timing=%d top_m=%d "
                 "partition_capacity=%d partition_scratch_per_gpu_slot=%llu "
                 "partition_topk_per_gpu_slot=%llu target_work_per_warp=%llu\n",
                 config.device, config.gpuSlots, config.maxBatch, config.maxK,
                 int(config.captureStageTiming), config.topM,
                 partitionReservation.capacity,
                 static_cast<unsigned long long>(partitionReservation.deviceBytes),
                 static_cast<unsigned long long>(partitionReservation.topKBytes),
                 static_cast<unsigned long long>(config.targetWorkPerWarp));

    return std::make_unique<Backend>(std::move(state));
}

} // namespace RVECTOR
} // namespace SPTAG
