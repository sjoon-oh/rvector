// Runtime start-up: Initialize builds the CPU evaluator, Control and the GPU backend;
// StartService hands them to the Service.
#include "src/Core/RVector/Core/Runtime/RuntimeImpl.h"

#include "inc/Core/RVector/Gpu/PostingTypes.h"
#include "inc/Core/RVector/Core/RuntimeConfigBuilder.h"

#include <sstream>

namespace SPTAG
{
namespace RVECTOR
{

// Connects the CPU evaluator, Control and the GPU backend through the Service's role
// interfaces. Search reads immutable epochs; only Control mutates/uploads them.
void RVectorRuntime::Impl::Initialize(std::shared_ptr<VectorIndex> head,
                                         std::shared_ptr<const IPostingSource> source)
{
    if (!head || !source)
    {
        throw std::invalid_argument("QueryCache runtime requires owned head and Posting source");
    }

    // Phase 1: complete the configuration (builder or test-filled struct alike): copy shared
    // settings to their copies (a conflicting copy is rejected), validate against the source,
    // derive runtime values; then the budget preflight (throws on mismatch) and the evaluator.
    sourceSnapshot = source;
    const PostingSourceSnapshot &snapshot = source->Snapshot();
    ResidencyConfig &residency = config.control.residency;

    DistributeQueryCacheSharedSettings(config);
    ValidateQueryCacheRuntimeConfig(config, snapshot);
    DeriveQueryCacheRuntimeValues(config);
    residency.valueType = snapshot.valueType;
    residency.dimension = snapshot.dimension;

    // Shared counters survive old GPU epochs and asynchronous arena releases.
    auto observation = std::make_shared<ObservationCollector>();
    observation->timingEnabled = config.service.captureStageTiming;
    config.service.observation = observation;
    config.gpu.observation = observation;
    residency.observation = observation;
    config.control.observation = observation;

    budget = Preflight();

    // Log the effective settings before any device work. One log call per line keeps captured
    // lines byte-comparable; later configuration changes must reproduce them.
    std::istringstream effectiveConfig(FormatQueryCacheEffectiveConfig(config));
    for (std::string line; std::getline(effectiveConfig, line);)
        SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "%s\n", line.c_str());

    // Every route comes from the GPU head router (no CPU fallback); checked before any CUDA
    // resource is created.
    if (!config.gpu.headRouter)
        throw std::invalid_argument("QueryCache runtime requires the GPU head matrix router");
    if (config.headRouteProbeCount < 1)
        throw std::invalid_argument("QueryCache runtime requires headRouteProbeCount >= 1");

    // Every device head route probes the same number of head matrix groups.
    config.gpu.headRouteProbeCount = config.headRouteProbeCount;

    // Cosine/InnerProduct measure the head_min radius as an angle, which needs head lengths;
    // L2 leaves headSquaredNorm empty.
    if (GpuDotMetric(head->GetDistCalcMethod()))
    {
        const VectorValueType valueType = head->GetVectorValueType();
        const int dimension = head->GetFeatureDim();
        config.control.headSquaredNorm = [head, valueType, dimension](SizeType headID) {
            return QueryCacheRowSquaredNorm(head->GetSample(headID), valueType, dimension);
        };
    }

    // The evaluator routes rows with the GPU head router.
    cpu = std::make_shared<CpuEvaluator>(config.cpu, std::move(head), source,
                                                   config.gpu.headRouter,
                                                   config.headRouteProbeCount);

    // Phase 2: CUDA uploaders for the posting arena and the epoch factory, both installed in
    // config.control.residency (the only residency configuration).
    const GpuResidentConfig gpuOptions = config.gpu;
    residency.beginOwnedUpload =
        CreateQueryCacheCudaUploaders(config.service.device, budget.gpuPostingArenaBytes,
                                      residency.postingArenaLeaseCapacity, residency.observation);

    // The transaction pins its committed base; a submitted or abandoned private epoch must
    // never become the next COW delta source.
    const auto beginEpoch = [gpuOptions](GpuEpochInput input, std::uint64_t metadataBudget,
                                         std::shared_ptr<const GpuEpoch> base) {
        GpuResidentConfig epochOptions = gpuOptions;
        epochOptions.deviceBudgetBytes = metadataBudget;
        return BeginGpuQCResidentEpoch(epochOptions, std::move(input), std::move(base));
    };

    residency.beginEpochFactory = beginEpoch;

    // Phase 3: the always-on Demand Push channel shared by Control and the Service dispatcher;
    // it owns only data tickets, never callbacks retaining this Runtime.
    demandChannel = std::make_shared<DemandPreparationChannel>(config.control.demandPushQueueCapacity);
    config.control.demandChannel = demandChannel;

    // Phase 4: Control, the only mutator/uploader of resident epochs (needs both hooks above).
    control = std::make_shared<Control>(config.control);

    // Phase 5: the GPU backend; `budget` then takes the actually allocated sizes.
    std::unique_ptr<IGpuResident> backend = CreateGpuQCResident(config.gpu);
    if (!backend)
    {
        throw std::runtime_error("QueryCache GPU execution backend is unavailable");
    }

    const GpuResidentMemory residentMemory = backend->Memory();

    // CreateGpuQCResident throws unless every GPU slot holds a route scratch (no CPU route
    // fallback); the Service needs the route shape.
    config.service.deviceRouteMinHeads = config.cpu.searchInternalResultNum;

    SPTAGLIB_LOG(Helper::LogLevel::LL_Info,
                 "QueryCache device head routing: on probe=%d min_heads=%d route_device_bytes=%llu "
                 "route_pinned_bytes=%llu router_device_bytes=%llu\n",
                 config.headRouteProbeCount, config.cpu.searchInternalResultNum,
                 static_cast<unsigned long long>(residentMemory.routeDeviceBytes),
                 static_cast<unsigned long long>(residentMemory.routePinnedBytes),
                 static_cast<unsigned long long>(config.gpu.headRouter->DeviceBytes()));

    if (residentMemory.deviceBytes)
    {
        // Actual allocations for diagnostics; the device quota is still enforced unchanged.
        budget.gpuSlotManagedBytes = residentMemory.deviceBytes;
        budget.gpuPinnedManagedBytes = residentMemory.pinnedBytes;
        budget.gpuPartitionCapacity = residentMemory.partitionCapacity;
        budget.gpuPartitionScratchBytes = residentMemory.partitionScratchBytes;
        budget.gpuPartitionTopKBytes = residentMemory.partitionTopKBytes;
    }

    // Phase 6: StartService() hands the backend to the Service, then the runtime is serving.
    deferredBackend = std::move(backend);
    StartService();

    // Log the effective configuration, budgets and execution options.
    SPTAGLIB_LOG(Helper::LogLevel::LL_Info,
                 "QueryCache runtime initialized: dtype=%d D=%d CPU=%d batch=%d H=%d window=%d "
                 "pending_capacity=%llu unlimited_pending=%d device_bound=%llu "
                 "top_m=%d\n",
                 static_cast<int>(source->Snapshot().valueType), source->Snapshot().dimension,
                 config.cpu.cpuWorkers, config.service.maxBatch, config.cpu.headCapacity,
                 config.batchWindow, static_cast<unsigned long long>(config.service.pendingSlots),
                 config.service.unlimitedPendingQueue ? 1 : 0,
                 static_cast<unsigned long long>(budget.deviceReservedBoundBytes), config.gpu.topM);
    SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "QueryCache execution options: eviction_policy=lru\n");

    // budget_fallback = 1 when the slot budget lowered the partition capacity below the maximum.
    SPTAGLIB_LOG(Helper::LogLevel::LL_Info,
                 "QueryCache Posting collaboration: max_warps_per_query=%d "
                 "effective_partition_capacity=%d target_work_per_warp=%llu "
                 "partition_scratch_bytes=%llu partition_topk_bytes=%llu budget_fallback=%d\n",
                 config.gpu.maxWarpsPerQuery, budget.gpuPartitionCapacity,
                 static_cast<unsigned long long>(config.gpu.targetWorkPerWarp),
                 static_cast<unsigned long long>(budget.gpuPartitionScratchBytes),
                 static_cast<unsigned long long>(budget.gpuPartitionTopKBytes),
                 budget.gpuPartitionCapacity < config.gpu.maxWarpsPerQuery ? 1 : 0);
}

// Creates the Service with the evaluator and Control; it takes over the GPU backend.
// Called once, by Initialize() (phase 6).
void RVectorRuntime::Impl::StartService()
{
    // The Service shares the evaluator and Control and holds no reference to the Runtime.
    ServiceLinks links;
    links.cpu = cpu;
    links.control = control;

    // Demand Push channel from phase 3.
    links.demandChannel = demandChannel;

    service = std::make_unique<Service>(config.service, std::move(deferredBackend),
                                                  std::move(links));
}

} // namespace RVECTOR
} // namespace SPTAG
