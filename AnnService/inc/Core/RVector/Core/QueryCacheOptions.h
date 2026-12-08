// RVectorOptions (Options::m_queryCache): user-set QueryCache options ([BuildSSDIndex] ini keys),
// from which RVectorRuntimeConfig is computed at runtime start. Ini keys, defaults and docs live in
// SPANN/ParameterDefinitionList.h (m_queryCache.<member>), so members have no initializers.
// Units follow the names: *MB megabytes, *Seconds/*Percent in full, *Capacity entry counts.
#ifndef _SPTAG_RVECTOR_QUERYCACHE_QUERYCACHEOPTIONS_H_
#define _SPTAG_RVECTOR_QUERYCACHE_QUERYCACHEOPTIONS_H_

#include <cstdint>
#include <string>

namespace SPTAG
{
namespace RVECTOR
{

struct RVectorOptions
{
    // QueryCache rows, row selection and Demand Push sizes.
    int size;
    
    // Cache device memory, the part left to the driver, and the live epoch limit (0 = automatic).
    int gpuTargetMB;
    int gpuReserveMB;
    int maxLiveEpochs;
    int topM;
    int minSelectedRows;
    
    // Most postings per cached row, supplements included (0 = automatic).
    int maxPostingsPerRow;
    
    // Most posting ranges of one query's coverage (GPU union, CPU route).
    int maxCoverageRanges;
    int demandPushQueueCapacity;
    
    // PQ-guided selective read of cold postings.
    int pqReadRows;
    int pqReadRowsMin;
    double pqSkipColdShare;
    double pqNearPercent;

    // QueryCache CPU workers and their resumable searches.
    int cpuSearchMaxActive;
    int cpuWorkers;

    // Row radius.
    std::string radiusPolicy;
    float radiusSquared;

    // GPU posting scan: max warps per query and target work per warp.
    int postingMaxWarpsPerQuery;
    std::uint64_t postingTargetWorkPerWarp;

    // Promotion pipeline and publication batches.
    double promotionInFlightRatio;
    int promotionQueueCapacity;

    // Probability that one demand miss tries for a promotion candidate slot.
    double promotionAdmitProbability;
    int promotionCaptureConcurrency;
    int promotionPreparedQueueCapacity;
    int promotionSegmentHostMB;

    // Demand Push preparation ticket limit (0 = automatic, QueryCacheAutoCaptureByteLimit).
    int promotionCaptureMB;
    int promotionPublishRows;

    // Snapshot restore host budget (0 = automatic); read only by the index's snapshot load.
    int snapshotRestoreHostMB;

    // Promotion background I/O.
    int promotionBackgroundIOQD;
    int promotionBackgroundBurst;

    // Request size, GPU slots, batching and stage timing.
    int maxK;
    int gpuSlots;
    int batchWindow;
    bool coalesceReadyRequests;
    bool stageTiming;

    // Pending queue.
    int pendingQueueCapacity;
    bool unlimitedPendingQueue;

    // Memory budget of the canonical VID table (host).
    int canonicalHostBudgetMB;

    // CUDA device of the QueryCache runtime.
    int gpuDevice;

    // GPU posting: switch and shard size of the QueryCache runtime.
    bool enableGpuPosting;
    int gpuPostingRouteBatchSize;

    // Head matrix route probes per query (router build options stay in Options::m_headMatrix*).
    int headMatrixProbeCount;
};

} // namespace RVECTOR
} // namespace SPTAG

#endif // _SPTAG_RVECTOR_QUERYCACHE_QUERYCACHEOPTIONS_H_
