// Row, batch and GPU group records of the QueryCache service.
#pragma once

#include "src/Core/RVector/Core/Service/ServiceHelpers.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <future>
#include <memory>
#include <optional>
#include <vector>

namespace SPTAG
{
namespace RVECTOR
{
namespace service_detail
{

// Where a row's CPU side is: NotStarted -> InFlight -> Parked -> Done. Dispatcher only (no
// atomics); moved by EnqueueCpu, PollCpu and FinishCpu, never by the worker running the job.
enum class RowCpuStage : std::uint8_t
{
    // No CPU phase queued yet; a fast hit stays here.
    NotStarted,

    // Exactly one phase is queued or running; PollCpu moves the row to Parked when it completes.
    InFlight,

    // The phase ended but FinishCpu has not run yet (usually only inside PollCpu).
    Parked,

    // FinishCpu ran (final).
    Done
};

// One query row joined across the GPU notice, GPU final and CPU phase; it holds the credits and
// result owners that prevent duplicate execution or response.
struct ServiceRow
{
    // `join` decides the single public response (dispatcher-owned). `mode` is Pending until the
    // GPU notice, then FastHit/DemandMiss.
    QueryResponseJoinState join;
    QueryRequestMode mode = QueryRequestMode::Pending;

    // The group's route packet and this row's index once GPU heads arrived. awaitingDeviceRoute:
    // a miss row's CPU phase waits for the packet (set by Lookup, cleared by DeliverRoute).
    std::shared_ptr<const GpuRoutePacket> deviceRoutePacket;
    int deviceRouteIndex = -1;
    bool awaitingDeviceRoute = false;

    // Lazily built immutable copy of the row's query; candidateOffered: already offered once.
    std::shared_ptr<const ServiceRowQuery> rowQuery;
    bool candidateOffered = false;

    // The route is built by the first step of the CPU phase, so it needs no stage of its own.
    RowCpuStage cpuStage = RowCpuStage::NotStarted;

    bool CpuDone() const noexcept
    {
        return cpuStage == RowCpuStage::Done;
    }

    // The CPU job completed: searchData is set when cpuStatus is Success.
    bool CpuPhaseEnded() const noexcept
    {
        return cpuStage == RowCpuStage::Parked || cpuStage == RowCpuStage::Done;
    }

    // No phase queued or running and FinishCpu not run yet.
    bool CpuIdle() const noexcept
    {
        return cpuStage == RowCpuStage::NotStarted || cpuStage == RowCpuStage::Parked;
    }

    // Listed in the batch's changedRows (set by MarkRowChanged, cleared by the visiting pass).
    bool changeQueued = false;

    // cpuStatus: CPU phase result; decision/nearSelectedCacheRows: GPU lookup evidence;
    // cpuResult.topK holds the merged list after a GPU miss merge; gpuResults: validated GPU Top-K.
    ErrorCode cpuStatus = ErrorCode::Success;
    GpuDecision decision;
    std::vector<GpuNearSelection> nearSelectedCacheRows;

    // Written by the worker while InFlight; read by the dispatcher after the completion ring.
    std::shared_ptr<const PostingSearchData> searchData;
    CpuSearchResult cpuResult;
    std::vector<BasicResult> gpuResults;
};

// One accepted client batch, created by Submit and shared by the ingress queue, the dispatcher's
// `active` list and CPU jobs.
struct ServiceBatch
{
    // Nonce of row 0; row i uses nonce + i.
    std::uint64_t nonce = 0;
    SearchSettings settings;
    std::shared_ptr<const QueryBlock> queries;

    // Shared cancellation flag and the public result (the GPU epoch is pinned by the group).
    std::shared_ptr<std::atomic<bool>> canceled;
    std::promise<ServiceResult> promise;

    // May be null; notified after `promise` is set.
    std::shared_ptr<CompletionSignal> completionSignal;

    std::vector<ServiceRow> rows;

    // Dispatcher-owned progress flags (independent facts, not one sequence). GPU path order:
    // prepared -> gpuSubmitted -> lookupDone -> gpuDone; a CPU bypass never sets gpuSubmitted.
    // Between dispatcher steps gpuDone implies lookupDone. publicDone (promise settled) may come
    // before gpuDone and even lookupDone; a hit answers only after the GPU final.
    // Retired() needs both publicDone and gpuDone.
    bool prepared = false;
    bool lookupDone = false;
    bool gpuSubmitted = false;
    bool gpuDone = false;
    bool publicDone = false;

    // The route packet (group or batch route) was delivered to the rows; miss rows wait for it.
    bool deviceRouteDelivered = false;

    // Dispatcher events (no atomics): changedRows lists each changed row once; fullScan makes
    // the next visit cover every row; retireCheck: retirement may now hold; the batch is
    // published when respondedRows reaches rows.size().
    std::vector<int> changedRows;
    bool fullScan = true;
    bool retireCheck = true;
    bool cancelSeen = false;
    std::size_t respondedRows = 0;
};

// Compatible batches submitted to the GPU as one concatenated query batch; the submission pins
// its epoch and queries until completion. `submitted` is set once the backend accepted it.
struct ServiceBatchGroup
{
    std::shared_ptr<GpuSubmission> submission;

    // In submission order: batch i starts at group query (rows of batches 0 .. i-1).
    std::vector<std::shared_ptr<ServiceBatch>> batches;

    bool submitted = false;
    bool routeDelivered = false;

    // Steady-clock submit time; the final adds the elapsed time to gpuGroupHostNs.
    std::uint64_t submittedNs = 0;
};

} // namespace service_detail
} // namespace RVECTOR
} // namespace SPTAG
