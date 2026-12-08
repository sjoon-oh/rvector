// QueryCache configuration builder: option checks (run before any device work), the three
// build stages, shared-setting distribution, and the runtime's checks and derived values.
#include "inc/Core/RVector/Core/RuntimeConfigBuilder.h"

#include "inc/Core/RVector/HeadMatrix/HeadMatrixRouter.h"
#include "inc/Core/RVector/Gpu/PqRowSelection.h"
#include "inc/Core/RVector/Gpu/QueryCacheLaunch.h"
#include "inc/Core/RVector/Posting/PostingSegment.h"
#include "inc/Core/RVector/Core/Policy/RadiusPolicy.h"
#include "src/Core/RVector/Core/Runtime/RuntimeImpl.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace SPTAG
{
namespace RVECTOR
{
namespace
{

// A MiB option in bytes; values outside 1..1048576 MiB are refused.
std::uint64_t MebibytesToBytes(int value)
{
    if (value < 1 || value > 1048576)
        throw std::invalid_argument("Invalid QueryCache byte budget");
    return std::uint64_t(value) * 1048576;
}

// Copies one shared setting from its owner. A copy holding neither its default nor the owner's
// value was written by the caller instead of the owner, which is an error.
template <typename Copy, typename Owner>
void ShareSetting(Copy &copy, const Copy &copyDefault, const Owner &owner, const char *copyName)
{
    const auto value = static_cast<Copy>(owner);
    if (!(copy == copyDefault) && !(copy == value))
        throw std::invalid_argument(std::string("QueryCache shared setting ") + copyName +
                                    " was set to a value other than its owner's");
    copy = value;
}

// Rows of one cache snapshot restore group. The GPU memory plan reserves epoch metadata and
// arena leases for max(publishRows, this) changed rows.
constexpr std::size_t kSnapshotRestoreGroupRows = 1024;

// GPU PQ row selection rules: the CPU route rule (distance ratio, route limit =
// SearchInternalResultNum) plus the four read options. Throws std::invalid_argument naming the
// option; lowers R_min above R_max.
PqRowSelectionRules PqRulesFromOptions(const RVectorOptions &options,
                                       const RuntimeBuildInputs &inputs)
{
    return PqRowSelectionRulesFromOptions(inputs.maxDistRatio, inputs.searchInternalResultNum,
                                          options.pqReadRows, options.pqReadRowsMin,
                                          options.pqSkipColdShare, options.pqNearPercent);
}

// Segments the largest posting needs (rounded up). Throws std::invalid_argument when source
// facts are missing or the vector shape is unsupported.
std::uint64_t SegmentsPerPosting(const RuntimeBuildInputs &inputs, std::uint64_t segmentBytes)
{
    std::uint64_t segmentRows = 0;
    if (!inputs.maxPostingRows || !inputs.postingCount ||
        SegmentRowCapacity(inputs.valueType, inputs.dimension, segmentBytes, segmentRows) !=
            ErrorCode::Success)
        throw std::invalid_argument("QueryCache build inputs need the largest posting and a "
                                    "supported vector shape");
    return (inputs.maxPostingRows + segmentRows - 1) / segmentRows;
}

// Demand Push supplement entries added to the whole route when QueryCacheMaxPostingsPerRow = 0.
constexpr int kAutomaticSupplementPostings = 8;

// Seeds one cached row keeps: rowHeadLimit with a row cut, otherwise H.
std::uint64_t RowSeedLimit(const CpuEvaluatorConfig &cpu)
{
    return std::uint64_t(cpu.rowHeadLimit > 0 ? cpu.rowHeadLimit : cpu.headCapacity);
}

// Options read by stage 1 (BuildQueryCacheServiceConfig), in its order.
void ValidateServiceOptions(const RVectorOptions &options)
{
    // Total GPU target: required; the posting arena is what the plan leaves of it.
    if (options.gpuTargetMB < 1)
        throw std::invalid_argument("QueryCache requires QueryCacheGpuTargetMB, the total device "
                                    "memory in MB it may use");
    MebibytesToBytes(options.gpuTargetMB);

    // Reserve: zero allowed; the plan refuses a reserve above the target.
    if (options.gpuReserveMB < 0 || options.gpuReserveMB > 1048576)
        throw std::invalid_argument("QueryCacheGpuReserveMB must be 0 to 1048576");

    // Live epochs: 0 = automatic (stage 3); otherwise at least two (one is always current).
    if (options.maxLiveEpochs != 0 && (options.maxLiveEpochs < 2 || options.maxLiveEpochs > 64))
        throw std::invalid_argument("QueryCacheMaxLiveEpochs must be 0 (automatic) or 2 to 64");

    if (!IsGpuQCPartitionCount(options.postingMaxWarpsPerQuery) ||
        options.postingTargetWorkPerWarp == 0)
    {
        throw std::invalid_argument("Invalid QueryCache Posting collaboration warp configuration");
    }
}

// Options read by stage 2 (BuildQueryCachePqSelection); only with the PQ selective read.
void ValidatePqSelectionOptions(const RVectorOptions &options,
                                const RuntimeBuildInputs &inputs)
{
    // Throws naming the first violated limit.
    (void)PqRulesFromOptions(options, inputs);
}

// Options read by stage 3 (BuildQueryCacheResidencyAndControlConfig), in its order; the
// resolved promotion limits are checked by stage 3 itself.
void ValidateResidencyAndControlOptions(const RVectorOptions &options)
{
    // Canonical VID host budget and radius policy text.
    MebibytesToBytes(options.canonicalHostBudgetMB);
    ParseQueryCacheRadiusPolicy(options.radiusPolicy);

    // Learning and promotion capacities.
    if (options.promotionQueueCapacity < -1 || options.promotionCaptureConcurrency < 0 ||
        options.promotionPreparedQueueCapacity < 0 || options.promotionSegmentHostMB < 1 ||
        options.promotionPublishRows < 1 || options.promotionBackgroundIOQD < 0 ||
        options.promotionBackgroundBurst < 1)
        throw std::invalid_argument("Invalid QueryCache learning/audit capacities");

    MebibytesToBytes(options.promotionSegmentHostMB);

    // An explicit ticket byte limit must fit the segment budget (a larger ticket could never be
    // granted); 0 = automatic. Read by stage 1 but checked here, after the budget.
    if (options.promotionCaptureMB < 0 ||
        options.promotionCaptureMB > options.promotionSegmentHostMB)
        throw std::invalid_argument("Invalid QueryCachePromotionCaptureMB");
}

} // namespace

std::uint64_t QueryCacheAutoCaptureByteLimit(int headCapacity, int searchPostingPageLimit,
                                             std::uint64_t segmentBytes)
{
    // Floor: the limit for byte-sized rows.
    constexpr std::uint64_t kMinimumBytes = 8ULL * 1048576;

    // Page read size, and the per-posting bookkeeping the preflight charges on top of the rows.
    constexpr std::uint64_t kPageBytes = 4096;
    constexpr std::uint64_t kPostingBookkeepingBytes = 16 * 1024;

    // H postings at their largest read size (the most a ticket asks for).
    const std::uint64_t postingBytes =
        Add(Multiply(std::uint64_t((std::max)(searchPostingPageLimit, 0)), kPageBytes),
            kPostingBookkeepingBytes);
    const std::uint64_t ticketBytes = Multiply(std::uint64_t((std::max)(headCapacity, 0)), postingBytes);

    // Clamp to [floor, segment budget].
    const std::uint64_t lowerBounded = (std::max)(ticketBytes, kMinimumBytes);
    return (std::min)(lowerBounded, (std::max)(segmentBytes, kMinimumBytes));
}

void ValidateQueryCacheOptions(const RVectorOptions &options,
                               const RuntimeBuildInputs &inputs)
{
    // Row selection: between one and top-M selected rows per lookup.
    if (options.minSelectedRows < 1 || options.minSelectedRows > options.topM)
        throw std::invalid_argument(
            "QueryCache requires 1 <= QueryCacheMinSelectedRows <= QueryCacheTopM; "
            "with QueryCacheTopM below the MinSelectedRows default (10), set "
            "QueryCacheMinSelectedRows explicitly");

    // Bounds of rows, TopM, queues, K, CPU workers (4/8/16), GPU slots and batch window.
    if (options.size < 1 || options.size > static_cast<int>(QueryCacheMaxRows) ||
        options.topM < 1 || options.topM > 16 || options.maxPostingsPerRow < 0 ||
        options.maxPostingsPerRow > inputs.searchInternalResultNum + 4096 ||
        options.demandPushQueueCapacity < 0 ||
        options.demandPushQueueCapacity > 1048576 || options.maxK < 1 || options.maxK > 4096 ||
        options.pendingQueueCapacity < 1 || options.pendingQueueCapacity > 1048576 ||
        inputs.searchInternalResultNum < 1 || inputs.searchInternalResultNum > 4096 ||
        options.gpuPostingRouteBatchSize < 1 || options.gpuPostingRouteBatchSize > 2048 ||
        (options.cpuWorkers != 4 && options.cpuWorkers != 8 && options.cpuWorkers != 16) ||

        // GPU slots may match the 16-worker CPU configuration.
        options.gpuSlots < 1 || options.gpuSlots > 16 || options.batchWindow < 1 ||
        options.batchWindow > 64 || inputs.searchPostingPageLimit < 0)
        throw std::invalid_argument("Invalid QueryCache worker/batch/cache/read-policy limits");

    // Coverage ranges of one query: at least one per head of the route (H), at most 65536.
    const int routeHeads = (std::max)(inputs.searchInternalResultNum, options.maxK);
    if (options.maxCoverageRanges < routeHeads || options.maxCoverageRanges > 65536)
        throw std::invalid_argument(
            "QueryCacheMaxCoverageRanges must be at least max(SearchInternalResultNum, "
            "QueryCacheMaxK) = " + std::to_string(routeHeads) + " and at most 65536");

    // The GPU head router is mandatory; 0 probed groups would leave no routes.
    if (options.headMatrixProbeCount < 1)
        throw std::invalid_argument("QueryCache requires HeadMatrixProbeCount >= 1");

    // H must fit the router's default capacity (checked before the layout is built).
    if ((std::max)(inputs.searchInternalResultNum, options.maxK) >
        HeadMatrixRouterConfig{}.maxCapacity)
        throw std::invalid_argument(
            "QueryCache head count max(SearchInternalResultNum, QueryCacheMaxK) "
            "exceeds the head matrix router capacity");

    // The SPFresh write-back LRU cache hides posting content from the asynchronous native
    // search that the QueryCache always uses.
    if (inputs.cacheSizeGB > 0)
        throw std::invalid_argument("QueryCache requires CacheSizeGB=0 (the write-back LRU cache "
                                    "hides posting content from the asynchronous native search)");

    // Per-stage options, in the order the stages read them.
    ValidateServiceOptions(options);
    if (options.pqReadRows > 0)
        ValidatePqSelectionOptions(options, inputs);
    ValidateResidencyAndControlOptions(options);
}

RVectorRuntimeConfig BuildQueryCacheConfig(const RVectorOptions &options,
                                              const RuntimeBuildInputs &inputs,
                                              PqSelectionPlan &pqPlan,
                                              PromotionReport &report)
{
    // Stage 1 writes the CPU, Service and GPU owner fields the later stages read.
    RVectorRuntimeConfig config = BuildQueryCacheServiceConfig(options, inputs);

    // Stage 2 only with the PQ selective read; otherwise the plan stays empty.
    pqPlan = PqSelectionPlan{};
    if (options.pqReadRows > 0)
        pqPlan = BuildQueryCachePqSelection(options, inputs, config);

    // Stage 3 completes the owner fields and distributes shared settings.
    BuildQueryCacheResidencyAndControlConfig(options, config, report);
    return config;
}

RVectorRuntimeConfig BuildQueryCacheServiceConfig(const RVectorOptions &options,
                                                     const RuntimeBuildInputs &inputs)
{
    // Only owner fields are written; copies come from DistributeQueryCacheSharedSettings.
    RVectorRuntimeConfig config;

    // H = max(SearchInternalResultNum, QueryCacheMaxK) from the SPANN index.
    if (inputs.headCapacity < 1)
        throw std::invalid_argument("QueryCache build inputs need a head capacity of at least 1");

    // CPU evaluation: H, native search shape, fixed 64 KiB posting segment, GPU-chosen PQ rows.
    config.cpu.headCapacity = inputs.headCapacity;
    config.cpu.searchInternalResultNum = inputs.searchInternalResultNum;
    config.cpu.maxDistRatio = inputs.maxDistRatio;
    config.cpu.segmentBytes = 65536;

    // PQ selective read: rows are chosen on the GPU after routing and arrive with each miss.
    config.cpu.gpuColdRows = options.pqReadRows > 0;

    // Service: device, workers, batch, K and queues.
    config.service.cpuSearchMaxActive = options.cpuSearchMaxActive;
    config.service.device = options.gpuDevice;
    config.service.cpuWorkers = options.cpuWorkers;
    config.service.maxBatch = options.gpuPostingRouteBatchSize;
    config.batchWindow = options.batchWindow;
    config.service.maxK = options.maxK;

    // Coverage ranges of one query (GPU union, CPU route).
    config.service.maxRanges = static_cast<std::size_t>(options.maxCoverageRanges);

    config.service.pendingSlots = options.pendingQueueCapacity;
    config.service.unlimitedPendingQueue = options.unlimitedPendingQueue;

    // Byte limit of one Demand Push ticket: explicit MiB, or automatic from H and the posting
    // read size so wide rows can still prepare a whole route.
    config.service.promotionCaptureByteLimit =
        options.promotionCaptureMB > 0
            ? std::uint64_t(options.promotionCaptureMB) * 1048576
            : QueryCacheAutoCaptureByteLimit(inputs.headCapacity, inputs.searchPostingPageLimit,
                                             MebibytesToBytes(options.promotionSegmentHostMB));

    // One GPU lookup group per GPU slot.
    config.gpu.gpuSlots = options.gpuSlots;
    config.service.coalesceReadyRequests = options.coalesceReadyRequests;

    // A collaboration warp owns part of one query.
    config.gpu.maxWarpsPerQuery = options.postingMaxWarpsPerQuery;
    config.gpu.targetWorkPerWarp = options.postingTargetWorkPerWarp;

    // Stage timing: owned by the Service.
    config.service.captureStageTiming = options.stageTiming;

    config.gpu.maxCacheRows = options.size;
    config.gpu.topM = options.topM;
    config.gpu.minSelectedRows = options.minSelectedRows;

    // Postings of one cached row (P): route part plus Demand Push supplements in one row stride.
    // Automatic (0): the whole route plus kAutomaticSupplementPostings.
    const int maxPostingsPerRow =
        options.maxPostingsPerRow != 0
            ? options.maxPostingsPerRow
            : inputs.searchInternalResultNum + kAutomaticSupplementPostings;
    config.gpu.maxCandidatesPerRow = maxPostingsPerRow;

    // Row cut: P below SearchInternalResultNum keeps only the P nearest heads' postings and seeds;
    // otherwise the whole route is kept and the rest is supplement room (0 = no cut).
    config.cpu.rowHeadLimit =
        maxPostingsPerRow < inputs.searchInternalResultNum ? maxPostingsPerRow : 0;

    // Epoch caps from the row count: RowSeedLimit seeds and maxCandidatesPerRow largest
    // postings per row.
    const std::uint64_t segmentsPerCandidate = SegmentsPerPosting(inputs, config.cpu.segmentBytes);
    const std::uint64_t rows = std::uint64_t(options.size);
    const std::uint64_t candidates = std::uint64_t(config.gpu.maxCandidatesPerRow);
    const std::uint64_t seeds = Multiply(rows, RowSeedLimit(config.cpu));
    const std::uint64_t segments = Multiply(Multiply(rows, candidates), segmentsPerCandidate);
    if (seeds > QueryCacheMaxEpochEntries || segments > QueryCacheMaxEpochEntries)
        throw std::invalid_argument(
            "QueryCacheSize " + std::to_string(options.size) + " needs " + std::to_string(seeds) +
            " epoch seeds and " + std::to_string(segments) + " segment descriptors, the limit is " +
            std::to_string(QueryCacheMaxEpochEntries));

    config.gpu.maxSeeds = static_cast<int>(seeds);
    config.gpu.maxSegments = static_cast<int>(segments);

    // Groups probed per routed row by the GPU head router.
    config.headRouteProbeCount = options.headMatrixProbeCount;
    return config;
}

PqSelectionPlan BuildQueryCachePqSelection(const RVectorOptions &options,
                                                     const RuntimeBuildInputs &inputs,
                                                     RVectorRuntimeConfig &config)
{
    PqSelectionPlan plan;

    // GPU PQ selection rules (already checked by the option check).
    config.gpu.pqRules = PqRulesFromOptions(options, inputs);
    const PqRowSelectionRules &rules = config.gpu.pqRules;

    // Per-slot selection memory: scratch (from the mean PQ list length) and per-query records.
    // Batch and K come from their owners; the GPU copies are distributed only in stage 3.
    const int maxBatch = config.service.maxBatch;
    const int resultCapacity = config.service.maxK;

    config.gpu.pqScratchBytes = PqRowSelectionScratchBytes(
        std::uint64_t(maxBatch), std::uint32_t(rules.routeLimit), inputs.pqMeanListRows);
    const std::uint64_t queryRecordBytes = PqRowSelectionShapeFor(rules).RecordBytes();
    plan.recordBytes = std::uint64_t(maxBatch) * queryRecordBytes;
    
    // Per-slot PQ buffers at the largest partition capacity: the GPU memory plan needs them
    // before the backend plans its actual capacity.
    plan.slotDeviceBytes =
        PqGpuSlotMemory(maxBatch, resultCapacity, rules.routeLimit, config.gpu.maxWarpsPerQuery,
                        config.gpu.pqScratchBytes, queryRecordBytes)
            .device;

    // Every epoch builds a resident posting table for the selection kernel.
    config.gpu.residentPostingTable = true;
    return plan;
}

void BuildQueryCacheResidencyAndControlConfig(const RVectorOptions &options,
                                              RVectorRuntimeConfig &config,
                                              PromotionReport &report)
{
    // Pinned staging ceiling: max(16 MiB, 4 MiB per slot), capped at 64 MiB. Wide query rows
    // raise it later (DeriveQueryCacheRuntimeValues).
    constexpr std::uint64_t pinnedBudgetCapMB = 64;
    const std::uint64_t gpuSlotPinnedCeilingMB =
        (std::max)(std::uint64_t(16), std::uint64_t(config.gpu.gpuSlots) * 4);
    config.gpu.pinnedBudgetBytes = (std::min)(pinnedBudgetCapMB, gpuSlotPinnedCeilingMB) * 1048576;

    // Residency settings live in Control's config. Arena, metadata and lease count come from
    // ApplyGpuMemoryPlan; device, rows, candidates, seeds and segment size are distributed copies.
    ResidencyConfig &residency = config.control.residency;

    // Automatic live epochs: one per GPU slot, current, building and a dispatcher copy.
    residency.maxLiveEpochs = options.maxLiveEpochs != 0
                                  ? std::size_t(options.maxLiveEpochs)
                                  : std::size_t(config.gpu.gpuSlots) + 3;

    // Live canonical VID cap: host budget / ~24 bytes (16-byte slot at load 0.7); independent of
    // the dimension since only a hash is kept.
    residency.maxCanonicalVectors = MebibytesToBytes(options.canonicalHostBudgetMB) / 24ULL;

    // Control: radius policy (rows leave by LRU).
    config.control.radiusPolicy = ParseQueryCacheRadiusPolicy(options.radiusPolicy);
    config.control.fixedRadiusSquared = options.radiusSquared;

    // Publication batch rows, clamped to the cache rows so tiny caches still load (a batch
    // cannot evict its own new rows). Residency still checks GPU memory per publication.
    const auto cacheRows = static_cast<std::size_t>(config.gpu.maxCacheRows);
    config.control.publishRows = (std::min)(cacheRows, std::size_t(options.promotionPublishRows));

    config.control.snapshotRestoreGroupRows = kSnapshotRestoreGroupRows;

    // Resolve automatic promotion limits once. The window covers capture and READY
    // publication; worker preparation has its own smaller cap.
    PromotionLimitRequest &request = report.request;
    request.cacheRows = cacheRows;
    request.ratio = options.promotionInFlightRatio;
    request.workers = config.service.cpuWorkers;
    request.activePerWorker = config.service.cpuSearchMaxActive;
    request.preparedRows = options.promotionPreparedQueueCapacity;
    request.captureJobs = options.promotionCaptureConcurrency;
    request.backgroundJobs = options.promotionBackgroundIOQD;
    request.candidateRows = options.promotionQueueCapacity;

    // Throws for limits it cannot resolve.
    report.limits = NormalizeQueryCachePromotionLimits(request);
    const PromotionLimits &limits = report.limits;

    config.service.promotionWindowRows = limits.windowRows;
    config.service.promotionPreparedCapacity = limits.windowRows;
    config.service.maxPromotionJobs = limits.captureJobs;
    config.service.promotionQueueCapacity = limits.candidateRows;

    // Probability that a demand miss tries for a candidate slot.
    config.service.candidateAdmitProbability = options.promotionAdmitProbability;

    config.service.promotionBackgroundJobs = limits.backgroundJobs;
    config.service.promotionBackgroundBurst = options.promotionBackgroundBurst;

    // promotionTTLMS keeps its ServiceConfig default (5000).
    config.service.promotionBytes = MebibytesToBytes(options.promotionSegmentHostMB);

    config.control.demandPushQueueCapacity =
        options.demandPushQueueCapacity ? options.demandPushQueueCapacity
                                        : (std::max)(std::size_t{1}, limits.candidateRows);

    // Control's own limits (not copies): ranges per Demand Push record as per Service request;
    // preparation jobs bounded by demand queue + candidates (256 default) + promotion window.
    config.control.maxRouteRanges = config.service.maxRanges;
    config.control.demandPreparedJobLimit = config.control.demandPushQueueCapacity +
                                            config.control.demandPushCandidateCapacity +
                                            config.service.promotionPreparedCapacity;

    // Owners are complete: distribute shared settings.
    DistributeQueryCacheSharedSettings(config);
}

GpuEpochShape MakeGpuEpochShape(const RVectorRuntimeConfig &config,
                                const RuntimeBuildInputs &inputs)
{
    GpuEpochShape shape;
    shape.cacheRows = std::uint64_t(config.gpu.maxCacheRows);
    shape.candidatesPerRow = std::uint64_t(config.gpu.maxCandidatesPerRow);
    shape.segmentsPerCandidate = SegmentsPerPosting(inputs, config.cpu.segmentBytes);

    // Seeds of one row: H, or the nearest P heads with a row cut.
    shape.seedsPerRow = RowSeedLimit(config.cpu);
    shape.dimension = std::uint64_t(inputs.dimension);
    shape.postingCount = inputs.postingCount;

    // Most rows one publication touches: a Demand Push batch or a snapshot restore group.
    shape.changedRows = std::uint64_t((std::max)(config.control.publishRows,
                                                 config.control.snapshotRestoreGroupRows));

    shape.residentPostingTable = config.gpu.residentPostingTable;
    return shape;
}

std::uint64_t GpuSlotPlanBytes(const RVectorRuntimeConfig &config)
{
    // Slots get what they ask for, so plan the reservation without a budget.
    GpuResidentConfig unlimited = config.gpu;
    unlimited.deviceBudgetBytes = (std::numeric_limits<std::uint64_t>::max)();
    unlimited.pinnedBudgetBytes = (std::numeric_limits<std::uint64_t>::max)();

    const std::uint64_t slotBytes = GpuSlotDeviceBytes(unlimited);
    const GpuPartitionReservation reservation =
        PlanGpuQCPartitions(unlimited, slotBytes, GpuSlotPinnedBytes(unlimited));
    return Multiply(std::uint64_t(unlimited.gpuSlots), Add(slotBytes, reservation.deviceBytes));
}

void ApplyGpuMemoryPlan(const GpuMemoryPlan &plan, RVectorRuntimeConfig &config)
{
    ResidencyConfig &residency = config.control.residency;

    // The device cache: the posting arena and the epoch metadata.
    residency.postingArenaBytes = plan.arenaBytes;
    residency.metadataBytes = plan.metadataBytes;
    residency.cacheBytes = Add(plan.arenaBytes, plan.metadataBytes);
    residency.retiredBytes = residency.cacheBytes;

    // Slots get exactly their planned bytes; the total adds the cache.
    config.gpu.deviceBudgetBytes = plan.input.slotBytes;
    config.totalDeviceBudgetBytes = Add(config.gpu.deviceBudgetBytes, residency.cacheBytes);

    // Arena leases, one per live segment: maxSegments for the active epoch plus changed-row
    // segments per further live epoch, at most arena / 256 (minimum lease bytes).
    constexpr std::uint64_t kLeaseBytes = 256;
    const GpuEpochShape &shape = plan.input.shape;
    const std::uint64_t rowSegments = Multiply(shape.candidatesPerRow, shape.segmentsPerCandidate);
    const std::uint64_t changedRows = (std::min)(shape.changedRows, shape.cacheRows);
    const std::uint64_t changedSegments =
        Multiply(Multiply(plan.input.maxLiveEpochs - 1, changedRows), rowSegments);
    const std::uint64_t leases =
        (std::min)(Add(std::uint64_t(config.gpu.maxSegments), changedSegments),
                   plan.arenaBytes / kLeaseBytes);

    residency.postingArenaLeaseCapacity = static_cast<std::size_t>(
        (std::min)(leases, std::uint64_t(QueryCacheMaxPostingArenaLeases)));
}

void DistributeQueryCacheSharedSettings(RVectorRuntimeConfig &config)
{
    // Copy defaults: a copy still holding its default was not set by the caller.
    static const RVectorRuntimeConfig defaults;
    ResidencyConfig &residency = config.control.residency;
    const ResidencyConfig &residencyDefaults = defaults.control.residency;

    // Device ordinal: owned by the Service.
    ShareSetting(config.gpu.device, defaults.gpu.device, config.service.device, "gpu.device");
    ShareSetting(residency.device, residencyDefaults.device, config.service.device,
                 "control.residency.device");

    // CPU workers: owned by the Service.
    ShareSetting(config.cpu.cpuWorkers, defaults.cpu.cpuWorkers, config.service.cpuWorkers,
                 "cpu.cpuWorkers");

    // Batch rows and result count of the GPU backend: the Service batch and K.
    ShareSetting(config.gpu.maxBatch, defaults.gpu.maxBatch, config.service.maxBatch,
                 "gpu.maxBatch");
    ShareSetting(config.gpu.maxK, defaults.gpu.maxK, config.service.maxK, "gpu.maxK");

    // H, head candidates per query: owned by the CPU evaluator.
    ShareSetting(config.service.maxHeadCapacity, defaults.service.maxHeadCapacity,
                 config.cpu.headCapacity, "service.maxHeadCapacity");
    ShareSetting(config.gpu.headRouteMaxCapacity, defaults.gpu.headRouteMaxCapacity,
                 config.cpu.headCapacity, "gpu.headRouteMaxCapacity");

    // Seeds of one cached row: owned by the CPU evaluator (row cut, or H).
    ShareSetting(residency.maxSeedsPerRow, residencyDefaults.maxSeedsPerRow,
                 RowSeedLimit(config.cpu), "control.residency.maxSeedsPerRow");

    // Posting segment size: owned by the CPU evaluator.
    ShareSetting(residency.maxSegmentBytes, residencyDefaults.maxSegmentBytes,
                 config.cpu.segmentBytes, "control.residency.maxSegmentBytes");

    // GPU slots: the Service keeps at most one GPU group per slot.
    ShareSetting(config.service.gpuSlots, defaults.service.gpuSlots, config.gpu.gpuSlots,
                 "service.gpuSlots");

    // Cache rows and candidates per row: owned by the GPU backend.
    ShareSetting(residency.maxRows, residencyDefaults.maxRows, config.gpu.maxCacheRows,
                 "control.residency.maxRows");
    ShareSetting(residency.maxCandidatesPerRow, residencyDefaults.maxCandidatesPerRow,
                 config.gpu.maxCandidatesPerRow, "control.residency.maxCandidatesPerRow");

    // Residency epoch caps: GPU seed/segment caps and rows x candidates (0 if either is invalid).
    ShareSetting(residency.maxEpochSegments, residencyDefaults.maxEpochSegments,
                 config.gpu.maxSegments, "control.residency.maxEpochSegments");
    ShareSetting(residency.maxEpochSeeds, residencyDefaults.maxEpochSeeds, config.gpu.maxSeeds,
                 "control.residency.maxEpochSeeds");

    const std::uint64_t epochCandidates =
        config.gpu.maxCacheRows > 0 && config.gpu.maxCandidatesPerRow > 0
            ? Multiply(std::uint64_t(config.gpu.maxCacheRows),
                       std::uint64_t(config.gpu.maxCandidatesPerRow))
            : 0;
    ShareSetting(residency.maxEpochCandidates, residencyDefaults.maxEpochCandidates,
                 epochCandidates, "control.residency.maxEpochCandidates");

    // Top-M selected rows: owned by the GPU backend.
    ShareSetting(config.service.topM, defaults.service.topM, config.gpu.topM, "service.topM");

    // Stage timing: owned by the Service.
    ShareSetting(config.gpu.captureStageTiming, defaults.gpu.captureStageTiming,
                 config.service.captureStageTiming, "gpu.captureStageTiming");

    // Posting ranges of one request: owned by the Service.
    ShareSetting(config.gpu.maxCoverageRanges, defaults.gpu.maxCoverageRanges,
                 config.service.maxRanges, "gpu.maxCoverageRanges");

    // The CPU evaluator uses the same range count.
    ShareSetting(config.cpu.maxRanges, defaults.cpu.maxRanges, config.service.maxRanges,
                 "cpu.maxRanges");
}

void ValidateQueryCacheRuntimeConfig(const RVectorRuntimeConfig &config,
                                     const PostingSourceSnapshot &snapshot)
{
    const ResidencyConfig &residency = config.control.residency;

    // Candidate admission probability must be in [0, 1].
    const double admitProbability = config.service.candidateAdmitProbability;
    if (!std::isfinite(admitProbability) || admitProbability < 0 || admitProbability > 1)
        throw std::invalid_argument("Invalid QueryCache candidate admission probability");

    // Fixed capacities and shape limits must be positive and bounded.
    if (config.gpu.topM < 1 || config.gpu.topM > 16 || config.gpu.minSelectedRows < 1 ||
        config.gpu.minSelectedRows > config.gpu.topM || config.batchWindow < 1 ||
        config.batchWindow > 64 || config.gpu.gpuSlots <= 0 || config.gpu.maxBatch <= 0 ||
        config.gpu.maxK <= 0 || config.gpu.maxCacheRows <= 0 || config.gpu.lookupTile <= 0 ||
        config.gpu.maxCandidatesPerRow <= 0 || config.gpu.maxSegments <= 0 ||
        config.gpu.maxSeeds <= 0 || config.service.maxBatch <= 0 || config.service.maxK <= 0 ||
        config.cpu.searchInternalResultNum <= 0 || residency.cacheBytes < 2 ||
        residency.metadataBytes == 0 || residency.postingArenaLeaseCapacity == 0 ||
        residency.postingArenaLeaseCapacity > QueryCacheMaxPostingArenaLeases)
    {
        throw std::invalid_argument(
            "QueryCache runtime fixed capacities must be positive and bounded");
    }

    // Source and shape: supported numeric source, 4/8/16 workers, H >= K, row cut below the
    // route length, row seeds within the epoch seed cap. Shared copies already equal their owners.
    if (!MakeGpuNumericContract(snapshot.valueType, snapshot.dimension).supported ||
        (config.cpu.cpuWorkers != 4 && config.cpu.cpuWorkers != 8 && config.cpu.cpuWorkers != 16) ||
        config.cpu.headCapacity < config.service.maxK || config.cpu.rowHeadLimit < 0 ||
        config.cpu.rowHeadLimit >= config.cpu.searchInternalResultNum ||
        RowSeedLimit(config.cpu) > std::uint64_t(config.gpu.maxSeeds))
    {
        throw std::invalid_argument("QueryCache runtime source/shape/worker/capacity mismatch");
    }

    // Demand Push (always on) needs a bounded queue and the shared promotion window.
    if (!config.control.demandPushQueueCapacity ||
        config.control.demandPushQueueCapacity > 1048576 || !config.service.promotionBytes ||
        !config.service.maxPromotionJobs || !config.service.promotionBackgroundJobs)
    {
        throw std::invalid_argument(
            "Invalid Demand Push queue, recipient, or shared preparation capacity");
    }
}

void DeriveQueryCacheRuntimeValues(RVectorRuntimeConfig &config)
{
    // The builder's pinned ceiling fits byte rows; wide query rows raise it to the slots' need.
    if (config.gpu.headRouter)
    {
        const std::uint64_t gpuSlotStaging =
            Multiply(config.gpu.gpuSlots, GpuSlotPinnedBytes(config.gpu));
        config.gpu.pinnedBudgetBytes = (std::max)(config.gpu.pinnedBudgetBytes, gpuSlotStaging);
    }
}

} // namespace RVECTOR
} // namespace SPTAG
