// QueryCache configuration builder: RVectorOptions plus index facts -> RVectorRuntimeConfig.
// - Each option-derived field has exactly one writer (a build stage below); the SPANN index adds
//   device objects and callbacks, the runtime adds source-derived fields and the collector.
// - A shared setting is written to its owner field and copied only by
//   DistributeQueryCacheSharedSettings, which rejects a copy set to another value.
// - ValidateQueryCacheOptions checks every option the stages read, before any device work; the
//   stages check only the values they compute. Failures throw std::invalid_argument.
#pragma once

#include "inc/Core/RVector/Core/GpuMemoryPlan.h"
#include "inc/Core/RVector/Core/Promotion/PromotionBudget.h"
#include "inc/Core/RVector/Core/QueryCacheOptions.h"
#include "inc/Core/RVector/Core/Runtime.h"

#include <cstdint>
#include <string>

namespace SPTAG
{
namespace RVECTOR
{

// Index facts the builder needs; the SPANN index fills them before the option checks.
struct RuntimeBuildInputs
{
    // SPANN search options (not QueryCache options).
    int searchInternalResultNum = 0;
    int searchPostingPageLimit = 0;
    float maxDistRatio = 0.0f;
    int cacheSizeGB = 0;

    // H = max(SearchInternalResultNum, QueryCacheMaxK): head candidates kept per query.
    int headCapacity = 0;

    // Posting source shape; bounds the epoch metadata and segment descriptors.
    VectorValueType valueType = VectorValueType::Undefined;
    int dimension = 0;
    std::uint64_t postingCount = 0;
    std::uint64_t maxPostingRows = 0;

    // Mean PQ list length of the side index; sizes each GPU slot's selection scratch when
    // QueryCachePqReadRows > 0.
    double pqMeanListRows = 1.0;
};

// Resolved promotion limits for the SPANN index's log line.
struct PromotionReport
{
    PromotionLimitRequest request;
    PromotionLimits limits;
};

// GPU PQ selection memory (BuildQueryCachePqSelection), for the log line and the memory plan.
struct PqSelectionPlan
{
    // Per-query selection records of one GPU slot (bytes).
    std::uint64_t recordBytes = 0;
    
    // Selection and miss scoring buffers of one GPU slot (device bytes, PqGpuSlotMemory).
    std::uint64_t slotDeviceBytes = 0;
};

void ValidateQueryCacheOptions(const RVectorOptions &options,
                               const RuntimeBuildInputs &inputs);

RVectorRuntimeConfig BuildQueryCacheConfig(const RVectorOptions &options,
                                              const RuntimeBuildInputs &inputs,
                                              PqSelectionPlan &pqPlan,
                                              PromotionReport &report);

std::uint64_t QueryCacheAutoCaptureByteLimit(int headCapacity, int searchPostingPageLimit,
                                             std::uint64_t segmentBytes);

// Stage 1: CPU, Service and GPU settings; checks only that inputs.headCapacity >= 1.
RVectorRuntimeConfig BuildQueryCacheServiceConfig(const RVectorOptions &options,
                                                     const RuntimeBuildInputs &inputs);

// Stage 2 (PQ selective read only): GPU PQ selection rules and per-slot buffers.
PqSelectionPlan BuildQueryCachePqSelection(const RVectorOptions &options,
                                                     const RuntimeBuildInputs &inputs,
                                                     RVectorRuntimeConfig &config);

// Stage 3: pinned staging, residency, Control, EWMA and promotion limits, then distribution.
// Device memory byte fields keep their defaults until ApplyGpuMemoryPlan.
void BuildQueryCacheResidencyAndControlConfig(const RVectorOptions &options,
                                              RVectorRuntimeConfig &config,
                                              PromotionReport &report);

GpuEpochShape MakeGpuEpochShape(const RVectorRuntimeConfig &config,
                                const RuntimeBuildInputs &inputs);

std::uint64_t GpuSlotPlanBytes(const RVectorRuntimeConfig &config);

void ApplyGpuMemoryPlan(const GpuMemoryPlan &plan, RVectorRuntimeConfig &config);

void DistributeQueryCacheSharedSettings(RVectorRuntimeConfig &config);

void ValidateQueryCacheRuntimeConfig(const RVectorRuntimeConfig &config,
                                     const PostingSourceSnapshot &snapshot);

void DeriveQueryCacheRuntimeValues(RVectorRuntimeConfig &config);

} // namespace RVECTOR
} // namespace SPTAG
