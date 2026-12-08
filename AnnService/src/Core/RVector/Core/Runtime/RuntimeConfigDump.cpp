// RVectorRuntime: the effective-configuration INFO lines printed at every start.
// One line per section of `<sub>_<field>=<value>` tokens, each starting with `QueryCache
// effective config:`. Lines stay ~1-2 KiB so the logger's 4 KiB buffer never splits them.
// The same options must print the same lines (byte-compared baseline), so pointers, times and
// thread ids are left out and owned objects print as 0/1 presence. Wiring that Initialize fills
// later (hooks, Demand Push channel, device route shape) is left out; residency appears once.
#include "src/Core/RVector/Core/Runtime/RuntimeImpl.h"

#include "inc/Helper/StringConvert.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <type_traits>
#include <vector>

namespace SPTAG
{
namespace RVECTOR
{
namespace
{

// Shortest %g text that reads back as exactly `value` (at most 17 digits), so the text is
// unique per value. Whole numbers below 1e15 print without an exponent.
std::string ExactDouble(double value)
{
    char text[48];
    if (std::isfinite(value) && std::floor(value) == value && std::fabs(value) < 1e15)
    {
        std::snprintf(text, sizeof(text), "%.0f", value);
        return text;
    }

    for (int digits = 1; digits <= 17; ++digits)
    {
        std::snprintf(text, sizeof(text), "%.*g", digits, value);
        if (std::strtod(text, nullptr) == value)
            break;
    }

    return text;
}

// The same rules for a float (at most 9 significant digits).
std::string ExactFloat(float value)
{
    char text[32];
    if (std::isfinite(value) && std::floor(value) == value && std::fabs(value) < 1e15f)
    {
        std::snprintf(text, sizeof(text), "%.0f", static_cast<double>(value));
        return text;
    }

    for (int digits = 1; digits <= 9; ++digits)
    {
        std::snprintf(text, sizeof(text), "%.*g", digits, static_cast<double>(value));
        if (std::strtof(text, nullptr) == value)
            break;
    }

    return text;
}

// Builds the lines token by token. Keys are `<section>_<field>` (underscores keep each key one
// match of the comparison scripts' key regex); values never contain spaces or '='.
class EffectiveConfigLines
{
  public:
    // Starts the next section on a line of its own.
    void Section(const char *name)
    {
        section_ = name;
        lines_.push_back(kPrefix);
    }

    // Integer fields (bool uses Flag).
    template <typename Integer> void Number(const char *field, Integer value)
    {
        static_assert(std::is_integral<Integer>::value && !std::is_same<Integer, bool>::value,
                      "Number() takes integer fields; use Flag() for bool");
        Append(field, std::to_string(value));
    }

    void Flag(const char *field, bool value)
    {
        Append(field, value ? "1" : "0");
    }

    // An owned object or callback: 1 when set, 0 when empty.
    void Present(const char *field, bool present)
    {
        Append(field, present ? "1" : "0");
    }

    void Real(const char *field, double value)
    {
        Append(field, ExactDouble(value));
    }

    void Real(const char *field, float value)
    {
        Append(field, ExactFloat(value));
    }

    void Text(const char *field, const std::string &value)
    {
        Append(field, value);
    }

    // All lines, separated by '\n' (no trailing newline).
    std::string Lines() const
    {
        std::string text;
        for (const auto &line : lines_)
        {
            if (!text.empty())
                text += '\n';
            text += line;
        }

        return text;
    }

  private:
    // Adds one `<section>_<field>=<value>` token to the current section's line.
    void Append(const char *field, const std::string &value)
    {
        auto &line = lines_.back();
        line += ' ';
        line += section_;
        line += '_';
        line += field;
        line += '=';
        line += value;
    }

    static constexpr const char *kPrefix = "QueryCache effective config:";
    std::vector<std::string> lines_;
    std::string section_;
};

} // namespace

std::string FormatQueryCacheEffectiveConfig(const RVectorRuntimeConfig &config)
{
    EffectiveConfigLines out;

    // Runtime-level budget, batch window and device route probing.
    out.Section("runtime");
    out.Number("totalDeviceBudgetBytes", config.totalDeviceBudgetBytes);
    out.Number("batchWindow", config.batchWindow);
    out.Number("headRouteProbeCount", config.headRouteProbeCount);

    // Service. The device route shape is copied in later by Initialize and printed through its
    // sources (cpu_searchInternalResultNum, runtime_headRouteProbeCount).
    const ServiceConfig &service = config.service;
    out.Section("service");
    out.Number("device", service.device);
    out.Flag("captureStageTiming", service.captureStageTiming);
    out.Number("cpuWorkers", service.cpuWorkers);
    out.Number("maxBatch", service.maxBatch);
    out.Number("maxK", service.maxK);
    out.Number("maxHeadCapacity", service.maxHeadCapacity);
    out.Number("pendingSlots", service.pendingSlots);
    out.Number("maxRanges", service.maxRanges);
    out.Number("maxUniqueCandidates", service.maxUniqueCandidates);
    out.Number("maxPromotionJobs", service.maxPromotionJobs);
    out.Number("promotionWindowRows", service.promotionWindowRows);
    out.Number("promotionBytes", service.promotionBytes);
    out.Number("promotionQueueCapacity", service.promotionQueueCapacity);
    out.Real("candidateAdmitProbability", service.candidateAdmitProbability);
    out.Number("promotionPreparedCapacity", service.promotionPreparedCapacity);
    out.Number("promotionCaptureByteLimit", service.promotionCaptureByteLimit);
    out.Number("promotionTTLMS", service.promotionTTLMS);
    out.Number("promotionBackgroundJobs", service.promotionBackgroundJobs);
    out.Number("promotionBackgroundBurst", service.promotionBackgroundBurst);
    out.Number("samplingSeed", service.samplingSeed);
    out.Flag("coalesceReadyRequests", service.coalesceReadyRequests);
    out.Number("gpuSlots", service.gpuSlots);
    out.Flag("unlimitedPendingQueue", service.unlimitedPendingQueue);
    out.Present("observation", service.observation != nullptr);
    out.Number("topM", service.topM);
    out.Number("cpuSearchMaxActive", service.cpuSearchMaxActive);
    out.Present("cpuPipelineStats", service.cpuPipelineStats != nullptr);

    // GPU resident backend: slots, shapes, device budgets, head router and PQ selection.
    const GpuResidentConfig &gpu = config.gpu;
    out.Section("gpu");
    out.Number("device", gpu.device);
    out.Flag("captureStageTiming", gpu.captureStageTiming);
    out.Number("gpuSlots", gpu.gpuSlots);
    out.Number("maxBatch", gpu.maxBatch);
    out.Number("maxK", gpu.maxK);
    out.Number("maxCacheRows", gpu.maxCacheRows);
    out.Number("lookupTile", gpu.lookupTile);
    out.Number("maxCandidatesPerRow", gpu.maxCandidatesPerRow);
    out.Number("maxSegments", gpu.maxSegments);
    out.Number("maxSeeds", gpu.maxSeeds);
    out.Number("maxScoredRowsPerQuery", gpu.maxScoredRowsPerQuery);
    out.Number("deviceBudgetBytes", gpu.deviceBudgetBytes);
    out.Number("pinnedBudgetBytes", gpu.pinnedBudgetBytes);
    out.Present("observation", gpu.observation != nullptr);
    out.Number("topM", gpu.topM);
    out.Number("minSelectedRows", gpu.minSelectedRows);
    out.Number("maxCoverageRanges", gpu.maxCoverageRanges);
    out.Number("maxWarpsPerQuery", gpu.maxWarpsPerQuery);
    out.Number("targetWorkPerWarp", gpu.targetWorkPerWarp);
    out.Present("headRouter", gpu.headRouter != nullptr);
    out.Number("headRouteMaxCapacity", gpu.headRouteMaxCapacity);
    out.Present("pqArena", gpu.pqArena != nullptr);
    out.Flag("residentPostingTable", gpu.residentPostingTable);
    out.Number("pqScratchBytes", gpu.pqScratchBytes);

    // GPU PQ row selection rules.
    const PqRowSelectionRules &rules = gpu.pqRules;
    out.Section("gpu_pqRules");
    out.Real("maxDistRatio", rules.maxDistRatio);
    out.Number("routeLimit", rules.routeLimit);
    out.Number("maxRows", rules.maxRows);
    out.Number("minRows", rules.minRows);
    out.Real("skipColdShare", rules.skipColdShare);
    out.Real("nearPercent", rules.nearPercent);

    // Control: radius, publication and Demand Push (the channel is created later, left out).
    const ControlConfig &control = config.control;
    out.Section("control");
    out.Real("fixedRadiusSquared", control.fixedRadiusSquared);
    out.Number("publishRows", control.publishRows);
    out.Number("snapshotRestoreGroupRows", control.snapshotRestoreGroupRows);
    out.Present("observation", control.observation != nullptr);
    out.Text("radiusPolicy", QueryCacheRadiusPolicyName(control.radiusPolicy));
    out.Number("demandPushQueueCapacity", control.demandPushQueueCapacity);
    out.Number("demandPushCandidateCapacity", control.demandPushCandidateCapacity);
    out.Number("maxRouteRanges", control.maxRouteRanges);
    out.Number("demandPreparedJobLimit", control.demandPreparedJobLimit);

    // Residency (Control's copy); hooks installed later by Initialize are left out.
    const ResidencyConfig &residency = control.residency;
    out.Section("control_residency");
    out.Text("valueType", Helper::Convert::ConvertToString(residency.valueType));
    out.Number("dimension", residency.dimension);
    out.Number("device", residency.device);
    out.Number("maxRows", residency.maxRows);
    out.Number("maxCandidatesPerRow", residency.maxCandidatesPerRow);
    out.Number("maxSeedsPerRow", residency.maxSeedsPerRow);
    out.Number("maxCanonicalVectors", residency.maxCanonicalVectors);
    out.Number("maxLiveEpochs", residency.maxLiveEpochs);
    out.Number("maxEpochSegments", residency.maxEpochSegments);
    out.Number("maxEpochSeeds", residency.maxEpochSeeds);
    out.Number("maxEpochCandidates", residency.maxEpochCandidates);
    out.Number("metadataBytes", residency.metadataBytes);
    out.Number("cacheBytes", residency.cacheBytes);
    out.Number("maxSegmentBytes", residency.maxSegmentBytes);
    out.Number("retiredBytes", residency.retiredBytes);
    out.Number("postingArenaLeaseCapacity", residency.postingArenaLeaseCapacity);
    out.Present("observation", residency.observation != nullptr);
    out.Number("postingArenaBytes", residency.postingArenaBytes);

    // CPU evaluator: worker shape, head selection and the selective read.
    const CpuEvaluatorConfig &cpu = config.cpu;
    out.Section("cpu");
    out.Number("cpuWorkers", cpu.cpuWorkers);
    out.Number("headCapacity", cpu.headCapacity);
    out.Number("searchInternalResultNum", cpu.searchInternalResultNum);

    // Nearest heads a cached row keeps (0 = no cut).
    out.Number("rowHeadLimit", cpu.rowHeadLimit);

    out.Real("maxDistRatio", cpu.maxDistRatio);
    out.Number("segmentBytes", cpu.segmentBytes);
    out.Present("liveTranslate", static_cast<bool>(cpu.liveTranslate));
    out.Present("liveTranslateCount", static_cast<bool>(cpu.liveTranslateCount));
    out.Present("nativeAsyncContinuation", static_cast<bool>(cpu.nativeAsyncContinuation));
    out.Flag("gpuColdRows", cpu.gpuColdRows);

    return out.Lines();
}

} // namespace RVECTOR
} // namespace SPTAG
