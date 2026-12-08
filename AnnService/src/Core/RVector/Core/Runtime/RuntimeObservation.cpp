// Runtime observation: public Stats() and Diagnostics().
#include "src/Core/RVector/Core/Runtime/RuntimeImpl.h"
#include "inc/Core/RVector/Gpu/PqArena.h"

namespace SPTAG
{
namespace RVECTOR
{

// Merges Service, Control and budget statistics. managedGpuBytes = slots + posting arena + live
// epoch metadata.
RVectorRuntimeStats RVectorRuntime::Stats() const noexcept
{
    RVectorRuntimeStats result;
    if (m_impl->service)
    {
        result.service = m_impl->service->Stats();
    }

    if (m_impl->control)
    {
        result.control = m_impl->control->Stats();
    }

    result.budget = m_impl->budget;
    result.searchBatchSucceededCount = m_impl->searchBatchSucceededCount.load(std::memory_order_relaxed);
    result.searchBatchSucceededQueries = m_impl->searchBatchSucceededQueries.load(std::memory_order_relaxed);
    result.managedGpuBytes = result.budget.gpuSlotManagedBytes +
                             result.budget.gpuPostingArenaBytes + result.control.liveMetadataBytes;

    result.admissionStopped = !m_impl->accepting.load(std::memory_order_acquire);
    result.stopped = m_impl->stopped.load(std::memory_order_acquire);
    return result;
}

// Counters, stage durations and resource estimates. Overlapping stage durations do not add up
// to end-to-end latency.
std::string RVectorRuntime::Diagnostics() const
{
    const RVectorRuntimeStats statistics = Stats();
    std::ostringstream output;

    // The "runtime:" line (keys in Observation/RuntimeKeys.def); hit, miss and invalidation
    // counters are on the service and control lines.
    output << "runtime: active_requests=" << statistics.service.activeRequests
           << " active_cpu_jobs=" << statistics.service.activeCpuJobs
           << " failed=" << statistics.service.failed
           << " managed_gpu_bytes=" << statistics.managedGpuBytes
           << " device_budget_bound=" << statistics.budget.deviceReservedBoundBytes
           << " search_batch_succeeded_count=" << statistics.searchBatchSucceededCount
           << " search_batch_succeeded_queries=" << statistics.searchBatchSucceededQueries
           << " query_cache_radius_policy="
           << QueryCacheRadiusPolicyName(m_impl->config.control.radiusPolicy)
           << " fixed_radius_active="
           << (m_impl->config.control.radiusPolicy == RadiusPolicy::Fixed)
           << " gpu_posting_arena_bytes=" << statistics.budget.gpuPostingArenaBytes
           << " resident_segment_bytes=" << statistics.control.liveSegmentBytes
           << " epoch_metadata_bytes=" << statistics.control.liveMetadataBytes
           << " retired_bytes=" << statistics.control.retiredBytes;

    // Device copy of the PQ side data; 0 when absent.
    const std::shared_ptr<const PqArena> &pqArena = m_impl->config.gpu.pqArena;
    output << " pq_gpu_select=" << int(pqArena != nullptr)
           << " pq_device_bytes=" << (pqArena ? pqArena->DeviceBytes() : 0)
           << " pq_device_upload_ms=" << (pqArena ? pqArena->UploadNs() / 1000000 : 0);

    // One optional line per component, each starting with its label.
    if (m_impl->cpu)
    {
        // Logical requested Posting bytes are labeled apart from actual submits.
        output << "\nevaluator: " << m_impl->cpu->Diagnostics();
    }

    if (m_impl->service)
    {
        output << "\nservice: " << m_impl->service->Diagnostics();
    }

    if (m_impl->control)
    {
        output << "\ncontrol: " << m_impl->control->Diagnostics();
        output << "\nobservation: " << m_impl->config.control.observation->Diagnostics();
    }

    return output.str();
}

} // namespace RVECTOR
} // namespace SPTAG
