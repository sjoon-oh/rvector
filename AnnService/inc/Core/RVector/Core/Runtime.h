// Public facade of the query-cache runtime: wires service, GPU residency, control, CPU evaluator
// and observation together; exposes batch search, shutdown, stats and diagnostics.
#pragma once

#include "inc/Core/RVector/Core/Control.h"
#include "inc/Core/RVector/Core/CpuEvaluator.h"
#include "inc/Core/RVector/Core/Service.h"

#include <atomic>
#include <memory>
#include <string>
#include <vector>

namespace SPTAG
{
namespace RVECTOR
{

// Effective configuration (built by Core/RuntimeConfigBuilder.h): one sub-config per component
// plus budgets in bytes. Residency settings live only in control.residency. A shared setting has
// one owner field; DistributeQueryCacheSharedSettings copies it into the others.
struct RVectorRuntimeConfig
{
    ServiceConfig service;
    GpuResidentConfig gpu;
    ControlConfig control;
    CpuEvaluatorConfig cpu;
    
    // Device quota split between slots, posting arena and metadata (RuntimeBudget.cpp).
    std::uint64_t totalDeviceBudgetBytes = 64ULL * 1024 * 1024;
    
    // Most unfinished internal chunks per synchronous caller.
    int batchWindow = 4;

    // Groups probed per row by gpu.headRouter; copied to service.deviceRouteProbeCount. The
    // runtime starts only with device routing, which replaces SPANN's CPU BKT head search.
    int headRouteProbeCount = 0;

    RVectorRuntimeConfig()
    {
        // Bounded CPU canonical mirror; keep the default modest.
        control.residency.maxCanonicalVectors = 262144;
        control.residency.maxRows = 32;
        control.residency.cacheBytes = 48ULL * 1024 * 1024;
        control.residency.retiredBytes = 24ULL * 1024 * 1024;
        control.residency.metadataBytes = 24ULL * 1024 * 1024;

        // Default GPU cache: 32 rows within an 8 MiB device budget.
        gpu.maxCacheRows = 32;
        gpu.deviceBudgetBytes = 8ULL * 1024 * 1024;
    }
};

// Device reservations in bytes from the runtime preflight; *BoundBytes are configured limits,
// not live measurements.
struct RVectorRuntimeBudget
{
    std::uint64_t deviceReservedBoundBytes = 0;
    std::uint64_t gpuSlotManagedBytes = 0;
    std::uint64_t gpuPinnedManagedBytes = 0;

    // Slot-private partition buffers, already included in gpuSlotManagedBytes.
    int gpuPartitionCapacity = 1;
    std::uint64_t gpuPartitionScratchBytes = 0;
    std::uint64_t gpuPartitionTopKBytes = 0;
    std::uint64_t gpuPostingArenaBytes = 0;
};

// Snapshot of runtime counters; byte fields are charges derived from shapes, not process RSS.
struct RVectorRuntimeStats
{
    ServiceStats service;
    ControlStats control;

    RVectorRuntimeBudget budget;
    std::uint64_t searchBatchSucceededCount = 0;
    std::uint64_t searchBatchSucceededQueries = 0;
    std::uint64_t managedGpuBytes = 0;

    bool admissionStopped = false;
    bool stopped = false;
};

// Shared by SPANN callers; an Index keeps it alive while a SearchBatch is active. Never re-enters
// public SPANN search.
class RVectorRuntime
{
  public:
    // head: routing head index; source: posting source. config.cpu.liveTranslate and
    // liveTranslateCount are required. A constructed runtime is already serving.
    RVectorRuntime(std::shared_ptr<VectorIndex> head, std::shared_ptr<const IPostingSource> source,
                      RVectorRuntimeConfig config);
    ~RVectorRuntime();
    RVectorRuntime(const RVectorRuntime &) = delete;
    RVectorRuntime &operator=(const RVectorRuntime &) = delete;

    // H is fixed per runtime; K may vary within the configured capacity. Output is replaced only
    // if every chunk completed; a canceled call leaves it unchanged (work may finish in drain).
    ErrorCode SearchBatch(const void *queries, VectorValueType valueType, int dimension, int count, int k,
                          int headCapacity, std::vector<BasicResult> &output,
                          std::shared_ptr<std::atomic<bool>> cancellation = {});

    // Stops admission, waits for the physical drain and returns the report. The runtime is never
    // reopened.
    PostingShutdownReport StopAndDrain() noexcept;

    // Counter snapshot; fields are read independently, not at one instant.
    RVectorRuntimeStats Stats() const noexcept;
    std::string Diagnostics() const;

    ErrorCode ExportQueryCacheSnapshot(std::vector<ControlSnapshotRow> &rows,
                                       std::uint64_t &segmentBytes, double maxWaitSeconds,
                                       std::string &reason);

    ErrorCode ImportQueryCacheSnapshot(const std::vector<ControlSnapshotRow> &rows,
                                       std::uint64_t hostBudgetBytes,
                                       SnapshotImportReport &report);

    // Effective configuration lines logged at start.
    std::string EffectiveConfigText() const;

    // Posting arena bytes given by the GPU memory plan.
    std::uint64_t PostingArenaCapacity() const;

  private:
    class Impl;
    PostingQuarantineReservation quarantine_;
    std::unique_ptr<Impl> m_impl;
};

} // namespace RVECTOR
} // namespace SPTAG
