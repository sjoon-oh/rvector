// Posting arena: one pre-allocated CUDA slab leased in 256-byte aligned pieces, filled by async
// uploads on its own stream and polled via events. Leases live while any epoch reader holds them;
// if CUDA completion cannot be proven, the slab is retained in the quarantine, never reused.
#include "inc/Core/RVector/Gpu/PostingQuarantine.h"
#include "inc/Core/RVector/Core/Residency.h"
#include "inc/Helper/Logging.h"
#include "src/Core/RVector/Gpu/CudaCheck.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

namespace SPTAG
{
namespace RVECTOR
{
namespace
{

using gpu_resident_detail::Check;

// Arena lease sizes and offsets are multiples of 256 bytes.
constexpr std::uint64_t kArenaAlignment = 256;

// A byte interval [offset, offset + bytes) of the arena slab.
struct FreeRange
{
    std::uint64_t offset = 0;
    std::uint64_t bytes = 0;
};

// One CUDA allocation with one pre-reserved quarantine owner shared by all leases.
struct PostingArena
{
    PostingQuarantineReservation reservation;
    int device = 0;

    // Base device pointer of the slab.
    unsigned char *pointer = nullptr;

    // Requested slab size (upper bound for leases).
    std::uint64_t capacity = 0;

    // Bytes actually allocated (0 once freed); quarantine accounting.
    std::uint64_t physicalBytes = 0;

    // Non-blocking stream for all lease uploads.
    cudaStream_t stream = nullptr;

    // Host source pinned from before the DMA until READY (or forever after quarantine).
    struct PendingSource
    {
        std::uint64_t offset = 0;
        std::shared_ptr<const std::vector<unsigned char>> owner;
    };

    // Several uploads may be pending; pre-reserved.
    std::vector<PendingSource> pendingSources;

    // Free intervals: sorted, non-overlapping, coalesced; pre-reserved so Release never allocates.
    std::vector<FreeRange> freeRanges;

    // Guards freeRanges, pendingSources, liveLeases, failed, quarantined and uploaderThread.
    std::mutex mutex;

    // The only thread allowed to allocate (the first caller).
    std::thread::id uploaderThread;

    // Live leases, at most leaseCapacity.
    std::size_t liveLeases = 0;
    std::size_t leaseCapacity = 8192;

    std::shared_ptr<ObservationCollector> observation;

    // `failed` is sticky and rejects allocation; once `quarantined`, slab and pending sources
    // belong to the quarantine registry (never recycled or freed).
    bool failed = false;
    bool quarantined = false;

    // Reserves a contiguous slab interval (uploader thread only; GPU search is not blocked).
    // A denial leaves published epochs unchanged.
    FreeRange Allocate(std::uint64_t bytes)
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (failed)
            throw std::runtime_error("READY arena is quarantined; restart required");

        if (uploaderThread == std::thread::id{})
            uploaderThread = std::this_thread::get_id();
        else if (uploaderThread != std::this_thread::get_id())
            throw std::invalid_argument("READY arena upload requires one control worker");
        
        if (bytes > (std::numeric_limits<std::uint64_t>::max)() - (kArenaAlignment - 1))
            throw std::length_error("READY arena lease size overflow");
    
        // Round up to 256 bytes so every lease stays aligned.
        const std::uint64_t aligned = (bytes + kArenaAlignment - 1) & ~(kArenaAlignment - 1);

        // Larger than the slab: eviction cannot help, so not a placement error.
        if (aligned > capacity)
            throw std::length_error("READY arena lease exceeds the slab");

        // Lease limit: a placement failure that Control answers with an eviction.
        if (liveLeases >= leaseCapacity)
        {
            Observe(observation, &ObservationCollector::postingArenaLeasesExhausted);
            RecordLargestFreeRange();
            throw PostingArenaPlacementError("READY arena lease limit reached");
        }
        
        // First fit takes the prefix of a free interval; no live address moves.
        for (std::size_t index = 0; index < freeRanges.size(); ++index)
        {
            auto &range = freeRanges[index];
            if (range.bytes < aligned)
                continue;

            const FreeRange allocated{range.offset, aligned};
            range.offset += aligned;
            range.bytes -= aligned;
            if (!range.bytes)
                freeRanges.erase(freeRanges.begin() + index);
            ++liveLeases;

            // Allocated minus released counters give live leases and bytes.
            Observe(observation, &ObservationCollector::postingArenaAllocatedLeases);
            Observe(observation, &ObservationCollector::postingArenaAllocatedAlignedBytes, aligned);
            return allocated;
        }
        
        // Fragmentation: no single free range fits. Also a placement failure (eviction helps);
        // it must not poison CUDA or the published epoch.
        Observe(observation, &ObservationCollector::postingArenaNoContiguousRange);
        RecordLargestFreeRange();
        throw PostingArenaPlacementError("READY arena has no contiguous free range");
    }

    // Records the largest free range after a placement failure (caller holds the mutex);
    // O(free ranges), never on the success path.
    void RecordLargestFreeRange() noexcept
    {
        std::uint64_t largest = 0;
        for (const auto &range : freeRanges)
            largest = (std::max)(largest, range.bytes);
        ObserveLatest(observation, &ObservationCollector::postingArenaLargestFreeAtFailureBytes,
                      largest);
    }

    // Last-owner release returns the interval to the slab (no cudaFree, no copy back).
    void Release(FreeRange range) noexcept
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (quarantined)
            return; // Never recycle after uncertain CUDA use.
        if (!liveLeases || !range.bytes || range.offset > capacity || range.bytes > capacity - range.offset)
            std::terminate();

        // Insert sorted by offset so neighbours can be coalesced.
        const auto found =
            std::lower_bound(freeRanges.begin(), freeRanges.end(), range.offset,
                             [](const FreeRange &free, std::uint64_t offset) { return free.offset < offset; });
        const auto index = static_cast<std::size_t>(found - freeRanges.begin());

        // Overlap means a double release or corrupt range.
        if ((index && freeRanges[index - 1].offset + freeRanges[index - 1].bytes > range.offset) ||
            (index < freeRanges.size() && range.offset + range.bytes > freeRanges[index].offset) ||
            freeRanges.size() >= freeRanges.capacity())
            std::terminate();

        // Allocation-free: at most liveLeases + 1 intervals plus this insertion fit the reserve.
        freeRanges.insert(freeRanges.begin() + index, range);

        // Merge the left neighbour first, then the right one from the surviving index.
        if (index && freeRanges[index - 1].offset + freeRanges[index - 1].bytes == range.offset)
        {
            freeRanges[index - 1].bytes += freeRanges[index].bytes;
            freeRanges.erase(freeRanges.begin() + index);
        }

        const std::size_t merged =
            index && freeRanges[index - 1].offset + freeRanges[index - 1].bytes >= range.offset + range.bytes
                ? index - 1
                : index;
        if (merged + 1 < freeRanges.size() &&
            freeRanges[merged].offset + freeRanges[merged].bytes == freeRanges[merged + 1].offset)
        {
            freeRanges[merged].bytes += freeRanges[merged + 1].bytes;
            freeRanges.erase(freeRanges.begin() + merged + 1);
        }

        --liveLeases;
        Observe(observation, &ObservationCollector::postingArenaReleasedLeases);
        Observe(observation, &ObservationCollector::postingArenaReleasedAlignedBytes, range.bytes);
    }

    // Marks the arena failed and hands the slab plus pending host sources to the quarantine
    // registry as one owner. Idempotent; terminates if the registry cannot retain it.
    void Quarantine() noexcept
    {
        std::lock_guard<std::mutex> lock(mutex);
        failed = true;
        
        if (quarantined)
            return;
        
        quarantined = true;
        
        // Still-borrowed H2D source bytes, for the log line.
        std::uint64_t pendingBytes = 0;
        for (const auto &source : pendingSources)
        {
            pendingBytes += source.owner->capacity();
        }

        if (!RetainPostingOwner(reservation, this))
            std::terminate();

        SPTAGLIB_LOG(Helper::LogLevel::LL_Error,
                     "QueryCache READY arena retained: device=%d slab_bytes=%llu "
                     "live_leases=%zu pending_copy_bytes=%zu; restart required\n",
                     device, static_cast<unsigned long long>(physicalBytes), liveLeases,
                     static_cast<std::size_t>(pendingBytes));
    }
};

// Arena deleter (after all leases are gone): drain, free the slab, destroy the stream; on
// failure quarantine. A quarantined arena is left to the registry.
void DestroyArena(PostingArena *arena) noexcept
{
    {
        std::lock_guard<std::mutex> lock(arena->mutex);
        if (arena->quarantined)
            return; // The registry retains it for the process lifetime.
    }
    
    // Failed before any CUDA resource existed: no CUDA cleanup.
    if (!arena->pointer && !arena->stream)
    {
        delete arena;
        return;
    }
    
    // A failed drain must retain the allocation.
    bool safe = cudaSetDevice(arena->device) == cudaSuccess;
    if (safe && arena->stream)
        safe = cudaStreamSynchronize(arena->stream) == cudaSuccess;
    
    if (safe && arena->pointer)
    {
        safe = cudaFree(arena->pointer) == cudaSuccess;
        if (safe)
        {
            arena->pointer = nullptr;
            arena->physicalBytes = 0;
        }
    }
    
    if (safe && arena->stream)
    {
        safe = cudaStreamDestroy(arena->stream) == cudaSuccess;
        if (safe)
            arena->stream = nullptr;
    }
    
    if (!safe)
    {
        arena->Quarantine();
        return;
    }

    delete arena;
}

// One leased interval; returned to the free list when its last reader releases it.
struct ArenaLease
{
    std::shared_ptr<PostingArena> arena;
    FreeRange range;

    ~ArenaLease()
    {
        if (range.bytes)
            arena->Release(range);
    }
};

// One upload ticket with its own interval and completion event. The arena pins the source
// separately so a failed event cannot make cleanup unsafe.
class PendingArenaUpload final : public IPendingUpload
{
  public:
    // Allocates a lease, pins the source, enqueues the async copy and records the event. Any
    // failure quarantines the arena and rethrows.
    PendingArenaUpload(std::shared_ptr<PostingArena> arena,
                       std::shared_ptr<const std::vector<unsigned char>> decoded)
        : arena_(std::move(arena)), segmentData_(std::move(decoded))
    {
        lease_ = std::make_shared<ArenaLease>();
        lease_->arena = arena_;
        lease_->range = arena_->Allocate(segmentData_->size());
        arena_->pendingSources.push_back({lease_->range.offset, segmentData_});

        try
        {
            Check(cudaSetDevice(arena_->device), "Set pending arena upload device");
            Check(cudaEventCreateWithFlags(&complete_, cudaEventDisableTiming),
                  "Create pending arena completion event");

            // Never waits for the DMA; writes only the new lease.
            Check(cudaMemcpyAsync(arena_->pointer + lease_->range.offset, segmentData_->data(),
                                  segmentData_->size(), cudaMemcpyHostToDevice, arena_->stream),
                  "Submit pending arena lease");
            Check(cudaEventRecord(complete_, arena_->stream), "Record pending arena completion event");
        }
        catch (...)
        {
            // CUDA may have borrowed the source: quarantine before the lease is destroyed.
            arena_->Quarantine();
            if (complete_)
                cudaEventDestroy(complete_);
            complete_ = nullptr;
            throw;
        }
    }

    ~PendingArenaUpload() override
    {
        // An abandoned ticket drains before releasing its source, or quarantines.
        if (!ready_ && complete_)
        {
            if (cudaSetDevice(arena_->device) == cudaSuccess && cudaEventSynchronize(complete_) == cudaSuccess)
                Finish();
            else
                arena_->Quarantine();
        }

        if (complete_)
            cudaEventDestroy(complete_);
    }

    // Non-blocking: true once the copy finished; on an event error quarantines and throws.
    bool Poll() override
    {
        if (ready_)
            return true;

        Check(cudaSetDevice(arena_->device), "Select pending arena completion device");
        const cudaError_t status = cudaEventQuery(complete_);
        if (status == cudaErrorNotReady)
            return false;
        if (status != cudaSuccess)
        {
            arena_->Quarantine();
            Check(status, "Poll pending arena completion");
        }

        Finish();
        return true;
    }

    // After Poll() returned true, hands out the lease as a READY allocation. Once only.
    DeviceAllocation TakeReady() override
    {
        if (!ready_ || !lease_)
            throw std::logic_error("Pending arena upload is not READY or already taken");
        const std::uint64_t offset = lease_->range.offset;
        return {arena_->pointer + offset, bytes_, std::move(lease_)};
    }


  private:
    // After proven completion: unpins this interval's host source and marks the upload ready.
    void Finish() noexcept
    {
        if (ready_)
            return;

        bytes_ = segmentData_->size();

        // Other pending sources stay pinned.
        const std::uint64_t offset = lease_->range.offset;
        const auto found = std::find_if(arena_->pendingSources.begin(), arena_->pendingSources.end(),
                                        [offset](const auto &source) { return source.offset == offset; });
        if (found != arena_->pendingSources.end())
            arena_->pendingSources.erase(found);
        segmentData_.reset();
        ready_ = true;
    }

    std::shared_ptr<PostingArena> arena_;
    std::shared_ptr<ArenaLease> lease_;
    std::shared_ptr<const std::vector<unsigned char>> segmentData_;
    cudaEvent_t complete_ = nullptr;
    std::uint64_t bytes_ = 0;
    bool ready_ = false;
};

} // namespace

// Creates the arena and returns its upload starter (single control worker). A lease is READY
// only after its H2D copy completed; unproven completion quarantines slab and source.
BeginOwnedUpload CreateQueryCacheCudaUploaders(int device, std::uint64_t arenaBytes,
                                                         std::size_t leaseCapacity,
                                                         std::shared_ptr<ObservationCollector> observation)
{
    if (device < 0 || arenaBytes < kArenaAlignment ||
        arenaBytes > (std::numeric_limits<std::size_t>::max)() || leaseCapacity == 0 ||
        leaseCapacity > QueryCacheMaxPostingArenaLeases)
        throw std::invalid_argument("Invalid READY CUDA arena device/capacity");

    // Required: the arena counts into it without a null check.
    if (!observation)
        throw std::invalid_argument("READY CUDA arena: observation collector required");

    // Phase 1: the arena object (host side only).
    std::shared_ptr<PostingArena> arena =
        std::shared_ptr<PostingArena>(new PostingArena(), DestroyArena);
    arena->device = device;
    arena->capacity = arenaBytes;
    arena->observation = std::move(observation);
    arena->leaseCapacity = leaseCapacity;

    if (!ReservePostingOwner(device, arena->reservation))
        throw std::runtime_error("READY arena quarantine capacity unavailable");

    // Reserve the bounded tables before any CUDA allocation (each lease may split an interval),
    // so a host allocation failure needs no quarantine and Release never allocates.
    arena->freeRanges.reserve(leaseCapacity + 2);
    arena->pendingSources.reserve(leaseCapacity);
    arena->freeRanges.push_back({0, arenaBytes});

    // Phase 2: slab and stream; any failure quarantines the arena.
    try
    {
        Check(cudaSetDevice(device), "Set READY arena device");
        Check(cudaStreamCreateWithFlags(&arena->stream, cudaStreamNonBlocking), "Create READY arena upload stream");
        Check(cudaMalloc(reinterpret_cast<void **>(&arena->pointer), arenaBytes), "Allocate READY arena slab");
        arena->physicalBytes = arenaBytes;
    }
    catch (...)
    {
        arena->Quarantine();
        throw;
    }

    SPTAGLIB_LOG(Helper::LogLevel::LL_Info,
                 "QueryCache READY arena ready: device=%d slab_bytes=%llu lease_capacity=%zu "
                 "quarantine_owners=1\n",
                 device, static_cast<unsigned long long>(arenaBytes), leaseCapacity);

    // Phase 3: the upload starter; Control polls the returned uploads.
    BeginOwnedUpload beginOwned = [arena](int requestedDevice,
                                          std::shared_ptr<const std::vector<unsigned char>> decoded)
        -> std::unique_ptr<IPendingUpload> {
        if (requestedDevice != arena->device || !decoded || decoded->empty())
            throw std::invalid_argument("Pending arena upload device/typed segment mismatch");
        return std::make_unique<PendingArenaUpload>(arena, std::move(decoded));
    };

    return beginOwned;
}

} // namespace RVECTOR
} // namespace SPTAG
