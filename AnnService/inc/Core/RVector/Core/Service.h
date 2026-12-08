// Service: asynchronous front end of the GPU query cache. One dispatcher thread tries the GPU
// resident cache, a bounded CPU pool runs native SPANN for misses, and both join into the result.
// Policy (routing, I/O, promotion) is injected through ServiceLinks (ICpuSide, IControlSide).
#pragma once

#include "inc/Core/RVector/Pipeline/CpuSearchPipeline.h"
#include "inc/Core/RVector/Core/Promotion/DemandPush.h"
#include "inc/Core/RVector/Core/Observation/ObservationCounters.h"
#include "inc/Core/RVector/Core/Promotion/PromotionCapture.h"

#include "inc/Core/RVector/Gpu/QueryCacheResident.h"
#include "inc/Core/RVector/Posting/PostingPlan.h"
#include "inc/Core/RVector/Gpu/PostingQuarantine.h"
#include "inc/Core/RVector/Core/RouteData.h"
#include "inc/Core/RVector/Core/ServiceRowQuery.h"
#include "inc/Core/RVector/Core/Residency.h"
#include "inc/Core/RVector/Core/TransitionContract.h"
#include "inc/Core/RVector/Core/ServiceRoute.h"
#include "inc/Core/RVector/Core/ServiceSides.h"

#include <atomic>
#include <cstdint>
#include <algorithm>
#include <functional>
#include <future>
#include <memory>
#include <string>
#include <vector>

namespace SPTAG
{
namespace RVECTOR
{

// Service limits: cpuWorkers native search workers, gpuSlots concurrent GPU groups.
struct ServiceConfig
{

    // Units: *Bytes bytes, *MS milliseconds; *Capacity, *Jobs, *Rows and max* fields are counts.
    int device = 0;
    bool captureStageTiming = false;
    int cpuWorkers = 4;
    int maxBatch = 32;
    int maxK = 128;
    int maxHeadCapacity = 4096;
    
    // Seats of submitted batches not yet admitted (QueryCachePendingQueueCapacity); Submit takes
    // one, WaitForPendingSlot waits while all are taken.
    std::size_t pendingSlots = 64;

    std::size_t maxRanges = 4096;
    std::size_t maxUniqueCandidates = 1048576;

    // Promotion jobs at once; at least 1.
    std::size_t maxPromotionJobs = 8;

    // Each Demand Push preparation holds one row of this window until its segment is READY.
    std::size_t promotionWindowRows = 16;

    std::uint64_t promotionBytes = 128ULL * 1024 * 1024;
    
    // Waiting candidates; each owns only a query and route.
    std::size_t promotionQueueCapacity = 256;
    
    // Probability that a demand miss tries for a candidate slot. SPANN passes
    // QueryCachePromotionAdmitProbability (default 0.10); standalone default 1.0.
    double candidateAdmitProbability = 1.0;

    std::size_t promotionPreparedCapacity = 16;
    
    // Byte limit of one Demand Push ticket; preflight fails larger tickets. SPANN sets
    // QueryCachePromotionCaptureMB or QueryCacheAutoCaptureByteLimit; standalone default 8 MiB.
    std::uint64_t promotionCaptureByteLimit = 8ULL * 1024 * 1024;

    std::uint64_t promotionTTLMS = 5000;
    
    // Background jobs (Demand Push preparations) at once; at least 1.
    std::size_t promotionBackgroundJobs = 2;
    std::size_t promotionBackgroundBurst = 8;
    
    // Seed of the candidate admission draw.
    std::uint64_t samplingSeed = 20261002;

    bool coalesceReadyRequests = true;

    // Lookup groups in flight on the GPU (QueryCacheGpuSlots), one slot each until its GPU work
    // completes; equals the GPU side's gpuSlots. Compatible requests never wait for a fuller batch.
    std::size_t gpuSlots = 2;

    // pendingSlots limits only queued batches; execution slots stay bounded independently.
    bool unlimitedPendingQueue = false;
    
    // Required shared observation collector; the constructor rejects an empty one.
    std::shared_ptr<ObservationCollector> observation;

    int topM = 1;
    int cpuSearchMaxActive = 32;
    std::shared_ptr<CpuSearchPipelineStats> cpuPipelineStats = std::make_shared<CpuSearchPipelineStats>();

    // Device head routing (the only mode): a missed row gets its heads from the group's GPU route
    // packet, a batch that skipped the GPU lookup from one RouteBatch call, and a row left without
    // heads from RouteOneRow (counted in deviceRouteFallback). A route has
    // max(k, deviceRouteMinHeads) heads; must be at least 1 (set from SearchInternalResultNum).
    int deviceRouteMinHeads = 0;
};

// Everything the Service is connected to. `cpu` and `control` are mandatory.
struct ServiceLinks
{
    std::shared_ptr<ICpuSide> cpu;
    std::shared_ptr<IControlSide> control;

    // Mandatory data-only owner; never points to the Service or Control. Demand Push reads only
    // missing complete Postings and never joins a public GPU response.
    std::shared_ptr<DemandPreparationChannel> demandChannel;

};

// Final per-submission result, with one completion record per response.
struct ServiceResult
{
    ErrorCode status = ErrorCode::Success;

    // [count, K] in caller row order; no intermediate route result escapes.
    std::vector<BasicResult> results;
    std::vector<QueryResponseCompletion> completions;
};

// TrySubmit verdict: Accepted, or why the request was refused.
enum class SubmitStatus
{
    Accepted,
    Stopped,
    RequestLimit,
    InvalidInput,
    InternalError
};

// Handle of an accepted request. `canceled` is the shared cancellation flag (the request's, or a
// fresh one); a release store of true cancels cooperatively while accepted children drain.
struct ServiceHandle
{
    std::future<ServiceResult> future;
    std::shared_ptr<std::atomic<bool>> canceled;
};

// TrySubmit result; `handle` is meaningful only when Accepted.
struct ServiceSubmission
{
    SubmitStatus status = SubmitStatus::InvalidInput;
    ServiceHandle handle;
};

// Service::Stats() snapshot; fields are read relaxed, one by one (no consistent cut). *Ns are
// nanoseconds, *Bytes bytes; Active/Pending/Peak/HighWater names are gauges, the rest counts.
struct ServiceStats
{
    // One zeroed field per entry of Observation/ServiceCounters.def.
#define QUERY_CACHE_SERVICE_COUNTER(field, order, key, unit, summary, description)                \
    std::uint64_t field = 0;
#define QUERY_CACHE_SERVICE_FIELD(field, key, unit, summary, description) std::uint64_t field = 0;
#include "inc/Core/RVector/Core/Observation/ServiceCounters.def"
#undef QUERY_CACHE_SERVICE_FIELD
#undef QUERY_CACHE_SERVICE_COUNTER
};

// One GPU dispatcher plus a bounded CPU pool; ICpuSide calls on pool workers may block on SSD
// futures. The constructor throws unless `links` holds both role objects.
class Service
{
  public:
    Service(ServiceConfig config, std::unique_ptr<IGpuResident> gpu,
                      ServiceLinks links);
    ~Service();
    Service(const Service &) = delete;
    Service &operator=(const Service &) = delete;

    // Rejection leaves the request unchanged; Accepted transfers owned bytes.
    ServiceSubmission TrySubmit(BatchRequest &request);
    
    // Waits for pending capacity without reserving a slot; polls `cancellation` every 10 ms.
    bool WaitForPendingSlot(std::shared_ptr<std::atomic<bool>> cancellation = {});
    
    // Closes admission, waits for in-flight work and returns the report. Throws
    // std::logic_error on a QueryCache worker thread.
    PostingShutdownReport StopAndDrain();

    ServiceStats Stats() const noexcept;
    std::string Diagnostics() const;

    // Snapshot restore: replaces promotionBytes by `bytes` (0 restores the configured limit).
    // Called with the search gate held.
    void SetSnapshotRestoreByteLimit(std::uint64_t bytes) noexcept;

  private:
    class Impl;
    PostingQuarantineReservation quarantine_;
    std::unique_ptr<Impl> impl_;
};

} // namespace RVECTOR
} // namespace SPTAG
