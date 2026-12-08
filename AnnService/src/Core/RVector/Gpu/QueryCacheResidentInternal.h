// Internal host-side building blocks of the resident GPU QueryCache backend (checked sizes,
// config validation, CUDA owners, row/page metadata, Epoch), for QueryCacheResident.cu and
// QueryCacheResidentEpoch.cu only. Kernels and __device__ globals stay in QueryCacheResident.cu
// and its `.cuh` fragments: the build has no relocatable device code.
#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include "inc/Core/RVector/Gpu/QueryCacheResident.h"
#include "inc/Core/RVector/Posting/CheckedArithmetic.h"
#include "src/Core/RVector/Gpu/CudaCheck.h"
#include "inc/Core/RVector/Core/Residency.h"
#include "inc/Core/RVector/Gpu/PostingQuarantine.h"
#include "inc/Core/RVector/ValueTypeDispatch.h"

// CUDA owners shared with the head matrix router.
#include "src/Core/RVector/Gpu/CudaOwners.h"

#include <algorithm>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>

namespace SPTAG
{
namespace RVECTOR
{
namespace gpu_resident_detail
{

// Overflow-checked byte-size arithmetic; throws std::invalid_argument instead of wrapping.
inline std::uint64_t Add(std::uint64_t left, std::uint64_t right)
{
    return CheckedAddOrThrow<std::invalid_argument>(left, right, "Resident resource size overflow");
}

inline std::uint64_t Multiply(std::uint64_t left, std::uint64_t right)
{
    return CheckedMultiplyOrThrow<std::invalid_argument>(left, right,
                                                         "Resident resource size overflow");
}

// Calls fn(T{}) with the element type of `valueType`; the backend's single list of kernel types.
template <typename Fn> inline void RunResidentWithValueType(VectorValueType valueType, Fn &&fn)
{
    DispatchValueType<unsigned char, signed char, float>(valueType, "GPU QueryCache backend", fn);
}

// Partition reservation of the GPU slots, planned against their fixed bytes (GpuSlotDeviceBytes
// and GpuSlotPinnedBytes must mirror Slot::Initialize).
inline GpuPartitionReservation PlanGpuSlotPartitions(const GpuResidentConfig &config)
{
    return PlanGpuQCPartitions(config, GpuSlotDeviceBytes(config), GpuSlotPinnedBytes(config));
}

// Device bytes of all gpuSlots GPU slots, including their partition scratch.
inline std::uint64_t GpuSlotPoolDeviceBytes(const GpuResidentConfig &config,
                                            const GpuPartitionReservation &reservation)
{
    return Multiply(config.gpuSlots, Add(GpuSlotDeviceBytes(config), reservation.deviceBytes));
}

// Pinned bytes of all gpuSlots GPU slots (the partition reservation has no pinned part).
inline std::uint64_t GpuSlotPoolPinnedBytes(const GpuResidentConfig &config)
{
    return Multiply(config.gpuSlots, GpuSlotPinnedBytes(config));
}

// Validates the resident configuration limits. With reserveSlots the device and pinned budgets
// must also cover every GPU slot; without (metadata-only epoch factories) only options are checked.
inline void ValidateConfig(const GpuResidentConfig &config, bool reserveSlots = true)
{
    if (config.topM < 1 || config.topM > 16 || config.minSelectedRows < 1 ||
        config.minSelectedRows > config.topM || !config.maxCoverageRanges ||
        config.maxCandidatesPerRow > (std::numeric_limits<int>::max)() / config.topM ||
        config.device < 0 ||
        std::uint64_t(config.maxCacheRows) * config.maxCandidatesPerRow > INT_MAX ||
        config.gpuSlots <= 0 || config.gpuSlots > 64 || config.maxBatch <= 0 ||
        config.maxBatch > 4096 || config.maxK <= 0 || config.maxK > 4096 ||
        config.maxCacheRows <= 0 || config.lookupTile <= 0 || config.maxCandidatesPerRow <= 0 ||
        config.maxSegments <= 0 || config.maxSeeds < 0 || !config.maxScoredRowsPerQuery ||
        !config.deviceBudgetBytes || !config.pinnedBudgetBytes)
        throw std::invalid_argument("Resident execution requires positive bounded capacities");

    // Epoch factories use deviceBudgetBytes for metadata only.
    if (!reserveSlots)
    {
        // Still reject malformed partition options.
        GpuResidentConfig options = config;
        options.deviceBudgetBytes = (std::numeric_limits<std::uint64_t>::max)();
        options.pinnedBudgetBytes = (std::numeric_limits<std::uint64_t>::max)();
        (void)PlanGpuQCPartitions(options, 0, 0);
        return;
    }

    // Fixed scratch for every slot at the maximum batch.
    const GpuPartitionReservation reservation = PlanGpuSlotPartitions(config);
    if (GpuSlotPoolDeviceBytes(config, reservation) > config.deviceBudgetBytes)
        throw std::invalid_argument("Resident slot device budget exceeded");
    if (GpuSlotPoolPinnedBytes(config) > config.pinnedBudgetBytes)
        throw std::invalid_argument("Resident pinned slot budget exceeded");
}

// CUDA owners with the backend's conventions (bare CUDA error text, checked sizes). Events have
// timing disabled unless Initialize(true); Ready() does not block.
template <typename T> using DeviceArray = CudaDeviceArray<T, CudaOwnerConventions::Resident>;
template <typename T> using PinnedArray = CudaPinnedArray<T, CudaOwnerConventions::Resident>;
using Event = CudaEvent<CudaOwnerConventions::Resident>;
using BlasHandle = CudaBlasHandle<CudaOwnerConventions::Resident>;

// Copy-on-write pages keep GEMM rows dense without rewriting old readers.
constexpr int MetadataPageRows = GpuMetadataPageRows;

// Naming: device... = DeviceArray (host owner of GPU memory); host... = source of an H2D copy;
// DevicePointer = a GPU address by value (never dereference on the host).
template <typename T> using DevicePointer = T *;

// Device view of one cache row: descriptor (firstCandidate/firstSeed = 0) plus non-owning GPU
// addresses of the ResidentRowData arrays. Built in hostRows, copied into a page's deviceRows.
struct DeviceRow
{
    GpuCacheRow descriptor;
    DevicePointer<const GpuResidentCandidate> candidates = nullptr;
    DevicePointer<const GpuResidentSegment> segments = nullptr;
    DevicePointer<const std::uint32_t> seedPositions = nullptr;
    DevicePointer<const SizeType> seedIDs = nullptr;
};

static_assert(sizeof(DeviceRow) == GpuDeviceRowBytes,
              "The memory plan sizes a metadata page from GpuDeviceRowBytes");

// Kernel-side row directory: pages[p] is page p's DeviceRow array (MetadataPageRows rows).
struct DeviceRowTable
{
    DevicePointer<const DevicePointer<const DeviceRow>> pages = nullptr;

    __device__ const DeviceRow &Row(int row) const
    {
        // Page index and dense in-page offset.
        return pages[row / MetadataPageRows][row % MetadataPageRows];
    }

    __device__ const GpuResidentCandidate &Candidate(int encoded, int stride) const
    {
        // Encoded index: row * stride + edge (stride = maxCandidatesPerRow).
        return Row(encoded / stride).candidates[encoded % stride];
    }
};

// Immutable per-row data shared between epochs. floatRepresentative/squaredNorm are the FP32
// page upload source; `bytes` is the device memory charged. Seeds are positions in the router's
// head arena (coordinates are read there) plus vector IDs.
struct ResidentRowData
{
    std::shared_ptr<const GpuCacheRowData> input;
    std::vector<float> floatRepresentative;
    float squaredNorm = 0;
    std::vector<std::uint32_t> seedPositions;

    DeviceArray<GpuResidentCandidate> deviceCandidates;
    DeviceArray<GpuResidentSegment> deviceSegments;
    DeviceArray<std::uint32_t> deviceSeedPositions;
    DeviceArray<SizeType> deviceSeedIDs;

    std::uint64_t bytes = 0;
};

// One metadata page: three GPU buffers of MetadataPageRows rows; representatives form a dense
// [256, dimension] FP32 matrix for the lookup GEMM.
struct MetadataPage
{
    DeviceArray<float> deviceRepresentatives;
    DeviceArray<float> deviceNorms;
    DeviceArray<DeviceRow> deviceRows;
};

// Epoch bookkeeping, created on the control thread; a new epoch allocates only changed metadata.
// GPU readers use its buffers only after `ready` has completed.
struct EpochState;

// A non-blocking QueryCache stream (never synchronizes with the legacy default stream). Serving
// streams run at the highest device priority, epoch metadata builds at the lowest.
class PriorityStream : public CudaStream
{
  public:
    enum class Priority
    {
        Serving,
        Background
    };

    explicit PriorityStream(Priority priority) : CudaStream(PriorityValue(priority))
    {
    }

  private:
    static int PriorityValue(Priority priority)
    {
        const StreamPriorities range = QueryStreamPriorities();
        return priority == Priority::Serving ? range.highest : range.lowest;
    }
};

struct EpochState
{
    PostingQuarantineReservation reservation;
    GpuResidentConfig config;
    GpuEpochInput input;
    std::shared_ptr<const GpuCoverage> coverage;

    // Private stream for every metadata copy of this epoch.
    std::unique_ptr<PriorityStream> stream;

    // Per cache row: row-local arrays (shared with the base epoch when unchanged; not
    // input.rowData) and the DeviceRow upload source. hostPageDirectory[p] = page p's GPU address.
    std::vector<std::shared_ptr<ResidentRowData>> residentRows;
    std::vector<std::shared_ptr<MetadataPage>> pages;
    std::vector<DeviceRow> hostRows;
    std::vector<DevicePointer<const DeviceRow>> hostPageDirectory;

    // GPU copy of hostPageDirectory, referenced by DeviceRowTable.
    DeviceArray<DevicePointer<const DeviceRow>> devicePageDirectory;

    // Resident posting table (only with config.residentPostingTable), rebuilt per epoch. Host
    // vectors are H2D sources and live as long as the epoch.
    std::vector<GpuResidentPostingEntry> postingEntries;
    std::vector<std::int32_t> postingBuckets;
    DeviceArray<GpuResidentPostingEntry> devicePostingEntries;
    DeviceArray<std::int32_t> devicePostingBuckets;

    // Recorded after the last metadata command; serving streams wait on it.
    Event ready;

    // Copy-on-write reads the base's pages until `ready`; kept (also into quarantine) until proven.
    std::shared_ptr<const GpuEpoch> submissionBase;
    bool readyProven = false;

    // Device bytes of one page, and of the arrays only this epoch owns (directory, posting table).
    std::uint64_t pageBytes = 0;
    std::uint64_t ownBytes = 0;

    // Metadata device bytes charged to this epoch, including arrays shared with other epochs.
    std::uint64_t deviceBytes = 0;

    // Bytes this build allocates (ownBytes plus unshared rows and pages); set before the first
    // allocation so the budget check needs no device work.
    std::uint64_t newDeviceBytes = 0;

    // Totals over active rows, including shared arrays.
    std::uint64_t seedCount = 0;
    std::uint64_t segmentCount = 0;
    std::uint64_t candidateCount = 0;

    // Insertion orders of active rows; unique (GPU tie-breaking key).
    std::unordered_set<std::uint64_t> orders;

    // True when no queued metadata command can still touch this epoch's buffers (no wait after
    // READY; otherwise the metadata stream is synchronised).
    bool Drain() noexcept
    {
        if (cudaSetDevice(config.device) != cudaSuccess)
            return false;
        return readyProven || !stream || cudaStreamSynchronize(stream->value) == cudaSuccess;
    }
};

// Owning GpuEpoch handle. If the destructor cannot prove the drain, the state is quarantined
// and leaked rather than freed under possible in-flight DMA.
class Epoch final : public GpuEpoch
{
  public:
    explicit Epoch(std::unique_ptr<EpochState> state) : state_(std::move(state))
    {
    }

    ~Epoch() override
    {
        if (state_ && !state_->Drain())
        {
            RetainPostingOwner(state_->reservation, state_.get());
            SPTAGLIB_LOG(Helper::LogLevel::LL_Error,
                         "GPU QueryCache epoch drain failed; owners retained for restart\n");
            state_.release();
        }
    }

    const GpuEpochInput &Input() const override
    {
        return state_->input;
    }

    std::uint64_t MetadataBytes() const override
    {
        return state_->deviceBytes;
    }

    std::uint64_t NewMetadataBytes() const override
    {
        return state_->newDeviceBytes;
    }

    // Owner identities are object addresses: this epoch, its shared row data and pages.
    void AppendMetadataOwners(std::vector<GpuMetadataOwner> &owners) const override
    {
        owners.reserve(owners.size() + state_->residentRows.size() + state_->pages.size() + 1);
        owners.push_back({this, state_->ownBytes});

        for (const std::shared_ptr<ResidentRowData> &row : state_->residentRows)
        {
            if (row)
                owners.push_back({row.get(), row->bytes});
        }

        for (const std::shared_ptr<MetadataPage> &page : state_->pages)
            owners.push_back({page.get(), state_->pageBytes});
    }

    // Device addresses of the resident posting table (empty when not built).
    GpuResidentPostingTableView ResidentPostings() const override
    {
        GpuResidentPostingTableView view;
        view.entries = state_->devicePostingEntries.data;
        view.buckets = state_->devicePostingBuckets.data;
        view.entryCount = static_cast<std::uint32_t>(state_->postingEntries.size());
        view.bucketCount = static_cast<std::uint32_t>(state_->postingBuckets.size());
        return view;
    }

    const EpochState &State() const
    {
        return *state_;
    }

    // Write access for the epoch builder only; readers use State().
    EpochState &MutableState()
    {
        return *state_;
    }

  private:
    std::unique_ptr<EpochState> state_;
};

} // namespace gpu_resident_detail
} // namespace RVECTOR
} // namespace SPTAG
