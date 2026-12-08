// GPU-resident query cache interface: immutable epochs (query rows, posting segments, seeds),
// per-batch notice/completion packets and the IGpuResident backend driven by one dispatcher
// thread. An epoch is published immutably and lives until its last shared_ptr reader goes.
#pragma once

#include "inc/Core/RVector/Core/RouteData.h"

#include "inc/Core/RVector/Core/Observation/ObservationCounters.h"
#include "inc/Core/RVector/Core/Policy/Recency.h"

#include "inc/Core/RVector/Gpu/PostingTypes.h"
#include "inc/Core/RVector/Gpu/QueryCacheLaunch.h"
#include "inc/Core/RVector/Gpu/PqRowSelection.h"
#include "inc/Core/RVector/Gpu/ResidentPostingTable.h"
#include "inc/Core/RVector/Posting/CheckedArithmetic.h"

#include "inc/Core/RVector/Gpu/QueryCacheResidentConfig.h"
#include "inc/Core/RVector/Gpu/QueryCacheResidentTypes.h"

#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace SPTAG
{
namespace RVECTOR
{

// Optional CUDA-event stage times (GPU timeline, not end-to-end latency), set when captured;
// gpuTimelineNs: query upload to result-copy end. Transfer sizes and block width are always set.
struct GpuStageMetrics
{
    bool captured = false;
    std::uint64_t lookupNs = 0;
    std::uint64_t postingNs = 0;
    std::uint64_t gpuTimelineNs = 0;

    std::uint64_t h2dBytes = 0;
    std::uint64_t d2hBytes = 0;
    int residentThreads = 0;
};

// Physical GPU/pinned memory the backend allocated across all GPU slots.
struct GpuResidentMemory
{
    // Excludes epoch metadata and segments.
    std::uint64_t deviceBytes = 0;
    std::uint64_t pinnedBytes = 0;

    int partitionCapacity = 1;
    std::uint64_t partitionScratchBytes = 0;
    std::uint64_t partitionTopKBytes = 0;

    // Route scratch of all slots: routeDeviceBytes count in the router budget, not deviceBytes;
    // routePinnedBytes are part of pinnedBytes.
    std::uint64_t routeDeviceBytes = 0;
    std::uint64_t routePinnedBytes = 0;
};

// One GPU lookup group; its GPU slot keeps it (epoch and queries too) until the final is consumed.
struct GpuSubmission
{
    // Tags every notice, route packet and completion (nonce of the group's first query).
    std::uint64_t token = 0;

    // Epoch frozen at admission; any active row may serve queries within its radius.
    std::shared_ptr<const GpuEpoch> epoch;

    // Query rows and results per query.
    std::shared_ptr<const QueryBlock> queries;
    int k = 0;
    
    // Heads routed per query (1 .. headRouteMaxCapacity); every non-Hit query is routed.
    int routeHeads = 0;
};

// Head routes of one group: heads is row-major [count, capacity], ascending (distance, head ID),
// VID -1 padded; only rows with routed[row] == 1 count. routeNs: Gate to route copy (timing only).
struct GpuRoutePacket
{
    std::uint64_t token = 0;
    int count = 0;
    int capacity = 0;

    ErrorCode status = ErrorCode::Fail;
    std::vector<std::uint8_t> routed;
    std::vector<BasicResult> heads;
    std::uint64_t routeNs = 0;

    // Stage timing only: routeNs split into router, PQ row selection and miss scoring + copies.
    std::uint64_t routeRouterNs = 0;
    std::uint64_t routePqSelectNs = 0;
    std::uint64_t routeMissScoreNs = 0;
    
    // > 0 when the route copy ended after resident scoring (stage timing only).
    std::uint64_t routeAfterComputeNs = 0;
    
    // `count` PQ selection records, record q at q * pqShape.RecordBytes(); empty without PQ arena.
    PqRowSelectionShape pqShape;
    std::vector<unsigned char> pqRecords;
    
    // GPU scoring of each routed miss's covered postings: missResults row-major [count, missK]
    // (sorted unique VIDs, padded), one PqGpuMissStatus per row. Empty without PQ arena.
    int missK = 0;
    std::vector<GpuPostingResult> missResults;
    std::vector<unsigned char> missStatus;
};

// PQ selection record and GPU miss results of query `routeIndex`, sharing the packet's ownership.
// Empty for a null packet, no records or a bad index; miss results empty if the query has none.
inline PqRowSelectionRef PacketPqSelection(const std::shared_ptr<const GpuRoutePacket> &packet,
                                           int routeIndex)
{
    PqRowSelectionRef selection;
    if (!packet || packet->pqRecords.empty() || routeIndex < 0)
        return selection;

    const std::size_t recordBytes = packet->pqShape.RecordBytes();
    const std::size_t offset = std::size_t(routeIndex) * recordBytes;
    if (offset + recordBytes <= packet->pqRecords.size())
    {
        selection.record =
            std::shared_ptr<const unsigned char>(packet, packet->pqRecords.data() + offset);
        selection.shape = packet->pqShape;
    }

    const std::size_t missOffset = std::size_t(routeIndex) * std::size_t(packet->missK);
    if (selection.record && packet->missK > 0 &&
        std::size_t(routeIndex) < packet->missStatus.size() &&
        missOffset + std::size_t(packet->missK) <= packet->missResults.size())
    {
        selection.missResults = std::shared_ptr<const GpuPostingResult>(
            packet, packet->missResults.data() + missOffset);
        selection.missK = packet->missK;
        selection.missStatus = static_cast<PqGpuMissStatus>(packet->missStatus[routeIndex]);
    }

    return selection;
}

// Final result of one group: results row-major [count, k], sorted unique VIDs padded with invalid
// IDs; `decisions`, `coverage` and `nearSelections` mirror the early notice.
struct GpuResidentCompletion
{
    std::uint64_t token = 0;
    int count = 0;
    int k = 0;

    ErrorCode status = ErrorCode::Fail;
    std::vector<GpuDecision> decisions;
    std::vector<GpuPostingResult> results;
    std::shared_ptr<const GpuCoverage> coverage;

    GpuStageMetrics stages;
    int nearSelectionStride = 0;
    std::vector<GpuNearSelection> nearSelections;

    // Route packet PollRoute had not returned yet; a routed group always has it by now.
    std::shared_ptr<const GpuRoutePacket> lateRoute;
};

// Resident backend, called only by the dispatcher thread. Asynchronous: PollNotice returns the
// early decisions, Poll the final result; lookups never trigger a host posting resubmission.
class IGpuResident
{
  public:
    virtual ~IGpuResident() = default;

    // Single submit entry point; any active epoch row may serve, misses are routed on device.
    virtual GpuSubmitStatus Submit(std::shared_ptr<const GpuSubmission> submission,
                                    std::string &error) = 0;

    // Gate notices start CPU work independently of resident posting execution; no segment owner.
    virtual GpuPollStatus PollNotice(GpuResidentNotice &output, std::string &error) = 0;

    // Route packets of routed groups, each returned once (or carried by the final as lateRoute).
    virtual GpuPollStatus PollRoute(GpuRoutePacket &output, std::string &error) = 0;

    virtual GpuPollStatus Poll(GpuResidentCompletion &output, std::string &error) = 0;
    virtual bool Drain(std::string &error) noexcept = 0;
    virtual GpuResidentMemory Memory() const = 0;
};

// Epoch still being built/uploaded: Poll() reports readiness, TakeReady() hands it out. It owns
// every H2D source, COW base and destination until its completion event; early takes fail.
class IGpuPendingEpoch
{
  public:
    virtual ~IGpuPendingEpoch() = default;
    virtual bool Poll() = 0;
    virtual std::shared_ptr<const GpuEpoch> TakeReady() = 0;
};

// Starts an async epoch build, optionally as a copy-on-write delta of `previous`.
std::unique_ptr<IGpuPendingEpoch> BeginGpuQCResidentEpoch(
    const GpuResidentConfig &config, GpuEpochInput input,
    std::shared_ptr<const GpuEpoch> previous = {});

// Reserves quarantine capacity before asynchronous CUDA ownership.
std::unique_ptr<IGpuResident> CreateGpuQCResident(const GpuResidentConfig &config);

} // namespace RVECTOR
} // namespace SPTAG
