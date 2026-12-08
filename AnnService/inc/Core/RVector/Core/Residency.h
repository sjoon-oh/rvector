// Immutable epochs separate row eviction from last-reader segment reclamation.

#pragma once

#include "inc/Core/RVector/Core/Observation/ObservationCounters.h"
#include "inc/Core/RVector/Core/RouteData.h"

#include "inc/Core/RVector/Gpu/QueryCacheResident.h"
#include "inc/Core/RVector/Core/TransitionContract.h"

#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace SPTAG
{
namespace RVECTOR
{

struct DeviceAllocation;
class IPendingUpload;

using BeginOwnedUpload = std::function<std::unique_ptr<IPendingUpload>(
    int device, std::shared_ptr<const std::vector<unsigned char>> decoded)>;
using BeginEpochFactory = std::function<std::unique_ptr<IGpuPendingEpoch>(
    GpuEpochInput input, std::uint64_t metadataByteBudget,
    std::shared_ptr<const GpuEpoch> committedBase)>;

// Opaque lease pinning one READY posting segment so a later promotion can reuse it.
class ReadyPostingToken
{
  private:
    friend class Residency;
    struct State;
    explicit ReadyPostingToken(std::shared_ptr<const State> state);
    std::shared_ptr<const State> state_;
};

// Hard bounds; the configuration builder refuses a cache beyond them. The epoch entry bound
// covers 65536 rows at H = 64 and 16384 rows at H = 1024.
inline constexpr std::size_t QueryCacheMaxRows = 65536;
inline constexpr std::size_t QueryCacheMaxPostingArenaLeases = 16777216;
inline constexpr std::size_t QueryCacheMaxEpochEntries = 16777216;
static_assert(QueryCacheMaxRows * 64 <= QueryCacheMaxEpochEntries,
              "A full row bank at H = 64 must fit the epoch seed and segment bounds");

// Worst case: one lease per posting, up to H = 64 postings per row.
static_assert(QueryCacheMaxRows * 64 <= QueryCacheMaxPostingArenaLeases,
              "A full row bank at H = 64 must fit the arena lease bound");

// Residency capacity and budget; *Bytes are device bytes, cacheBytes the total device quota.
struct ResidencyConfig
{
    VectorValueType valueType = VectorValueType::Undefined;
    int dimension = 0;
    int device = 0;

    std::size_t maxRows = 1024;
    std::size_t maxCandidatesPerRow = 128;
    std::size_t maxSeedsPerRow = 128;
    std::size_t maxCanonicalVectors = 1048576;

    std::size_t maxLiveEpochs = 16;
    std::size_t maxEpochSegments = 4096;
    std::size_t maxEpochSeeds = 4096;
    std::size_t maxEpochCandidates = 131072;

    std::uint64_t metadataBytes = 24ULL * 1024 * 1024;
    std::uint64_t cacheBytes = 256ULL * 1024 * 1024;
    std::uint64_t maxSegmentBytes = 4ULL * 1024 * 1024;
    std::uint64_t retiredBytes = 64ULL * 1024 * 1024;
    
    // Unique live segment leases, retired-epoch readers included (not per-row descriptors).
    std::size_t postingArenaLeaseCapacity = 8192;
    
    // Required, shared by the whole runtime (Control sets its own); empty is rejected.
    std::shared_ptr<ObservationCollector> observation;
    
    // Arena share of cacheBytes; 0 = cacheBytes / 2. Does not change admission.
    std::uint64_t postingArenaBytes = 0;
    
    // Required: submits an upload that Control polls later.
    BeginOwnedUpload beginOwnedUpload;
    
    // Required: starts each epoch build, polled in the MetadataWait step.
    BeginEpochFactory beginEpochFactory;
};

// Bytes of the device posting arena: postingArenaBytes when set, otherwise half of cacheBytes.
inline std::uint64_t PostingArenaBytes(const ResidencyConfig &config)
{
    return config.postingArenaBytes ? config.postingArenaBytes : config.cacheBytes / 2;
}

// Host segment of a posting: validRows rows from firstSourceRow, in one immutable buffer.
struct HostSegment
{
    std::uint64_t firstSourceRow = 0;
    std::uint64_t validRows = 0;

    // Typed row matrix, padding, then source-order VIDs; shared with the upload until READY.
    std::shared_ptr<const std::vector<unsigned char>> data;
};

// Host posting to add; effectiveRows = posting rows the cache covers.
struct HostPosting
{
    SizeType postingID = -1;
    std::uint64_t effectiveRows = 0;
    
    // Empty means reuse an already READY full segment of the same CID.
    std::vector<HostSegment> segments;
    
    // Lease allowing empty-segment reuse even after eviction; pins only this posting's segment.
    std::shared_ptr<const ReadyPostingToken> readyToken;
};

// One query row to promote; owned by its builder until a residency transaction takes it.
struct PromotionInput
{
    // Working charge, held until the transaction returns; declared first so it is released after
    // the arrays. Segment bytes are charged to each segment's data owner.
    std::shared_ptr<const void> promotionWorkingOwner;

    VectorValueType valueType = VectorValueType::Undefined;
    int dimension = 0;
    std::shared_ptr<const void> sourceOwner;
    std::vector<unsigned char> representative;
    float radiusSquared = 0;
    std::vector<HostPosting> postings;

    // Shared with routing and GPU metadata; null = no seeds.
    std::shared_ptr<const SeedData> seeds;

    // Read only to certify the seed vector IDs; null without seeds.
    std::shared_ptr<const SeedCoordinates> seedCoordinates;

    // Leading `postings` that form the base route part (the rest are supplements); 0 = all base.
    // Set only by snapshot restore; must not exceed postings.size().
    std::size_t basePostingCount = 0;
};

// Committed row as ExportRows stores it: host values only, no seed coordinates.
struct ResidentRowSnapshot
{
    // Identity and LRU position at export (lastUse 0 = unused since promotion).
    std::uint64_t generation = 0;
    std::uint64_t lastUse = 0;
    
    // Original typed layout (dimension x element size bytes).
    std::vector<unsigned char> representative;
    float radiusSquared = 0;

    // Postings in row order (the first basePostingCount are base): ID and effective rows.
    std::size_t basePostingCount = 0;
    std::vector<SizeType> postingIDs;
    std::vector<std::uint64_t> postingRows;

    // Seeds in row order: vector ID and head ID.
    std::vector<SizeType> seedIDs;
    std::vector<SizeType> seedHeadIDs;
};

// Host-side snapshot of one cached row, returned by GetRowInfo.
struct RowInfo
{
    std::uint64_t generation = 0;
    std::uint64_t coverageRevision = 0;

    float radiusSquared = 0;
    std::size_t basePostingCount = 0;
    std::vector<PostingRowRange> coverage;
};

// A block of device-visible segment bytes plus the owner that keeps it alive.
struct DeviceAllocation
{
    const unsigned char *data = nullptr;
    std::uint64_t bytes = 0;

    // Keeps the allocation alive until the last epoch reader releases it.
    std::shared_ptr<const void> owner;
};

// Handle to an asynchronous segment upload that Control polls until it completes.
class IPendingUpload
{
  public:
    virtual ~IPendingUpload() = default;
    virtual bool Poll() = 0;

    // Valid only after Poll proves completion; it transfers the READY allocation owner.
    virtual DeviceAllocation TakeReady() = 0;
};

// Stages of a pending publication. AbortDrain cleans up after an abort; Ready means CommitPending
// can publish; Failed is terminal.
enum class PublicationPhase
{
    UploadSubmit,
    UploadWait,
    MetadataSubmit,
    MetadataWait,
    AbortDrain,
    Ready,
    Failed
};

// Outcome of a promotion or eviction.
enum class ResidencyStatus
{
    Published,
    BudgetDenied,
    InvalidInput,
    BackendFailure,
    StaleRow,
    GenerationOverflow
};

// Arena placement failure (fragmentation or lease limit): the one capacity denial Control answers
// with an LRU eviction. A std::length_error, like the other capacity denials.
class PostingArenaPlacementError : public std::length_error
{
  public:
    using std::length_error::length_error;
};

// Per-row outcome; generations are monotonic row/epoch IDs.
struct ResidencyResult
{
    ResidencyStatus status = ResidencyStatus::InvalidInput;
    std::uint64_t rowGeneration = 0;
    std::uint64_t epochGeneration = 0;
    std::string reason;

    // BudgetDenied by arena placement; other budget denials leave it false and keep all rows.
    bool postingArenaPlacementFailure = false;
};

// Reason of an input whose resident posting now covers a different row count (written after it
// was cached). Thrown by PreparePosting; Control counts it via IsResidencyExtentConflict.
inline constexpr const char *QueryCacheExtentChangedReason = "Immutable resident Posting extent changed";

// True when `result` was refused for the reason above.
inline bool IsResidencyExtentConflict(const ResidencyResult &result)
{
    return result.status != ResidencyStatus::Published &&
           result.reason.find(QueryCacheExtentChangedReason) != std::string::npos;
}

// Resident-state counters; byte fields are device bytes unless the field comment says host-only.
struct ResidencyStats
{
    std::size_t activeRows = 0;
    std::size_t liveEpochs = 0;
    std::uint64_t liveSegmentBytes = 0;

    // Arrays shared by several epochs count once.
    std::uint64_t liveMetadataBytes = 0;

    // Bytes kept only by old epochs, READY tokens or a replaced epoch a reader still holds.
    std::uint64_t retiredBytes = 0;

    // Host-only owner-list bookkeeping across live epochs; not a device memory charge.
    std::uint64_t livePostingOwnerListBytes = 0;
    std::uint64_t postingOwnerListEntries = 0;

    // Host-only metadata charge and external leases; allocator overhead shows only in RSS.
    std::uint64_t residentDirectoryHostBytes = 0;
    std::uint64_t residentExternalPins = 0;
};

// Resident-row manager
class Residency
{
  public:
    // Throws std::invalid_argument for an invalid configuration or a missing upload/epoch hook.
    explicit Residency(ResidencyConfig config);
    ~Residency();

    // Returns proposed generations; only CommitPending changes CurrentEpoch.
    std::vector<ResidencyResult> BeginPromoteBatch(std::vector<PromotionInput> inputs);

    // Keeps the inputs; when HasPending() is false the caller can retry them without recapture.
    std::vector<ResidencyResult> BeginPreparedPromotionBatch(
        const std::vector<std::shared_ptr<const PromotionInput>> &inputs);

    // Stages eviction of the given rows in one transaction.
    ResidencyResult BeginEvictBatch(const std::vector<std::uint64_t> &generations);

    // Copies the host-side info of a row into info; false if the generation is not present.
    bool GetRowInfo(std::uint64_t generation, RowInfo &info) const;

    // Snapshot export: every committed row in LRU eviction order (lastUse, then generation), host
    // values only. Control writer only, with no pending transaction.
    std::vector<ResidentRowSnapshot> ExportRows() const;

    // LRU victims until their unique segment bytes cover the deficit and at least minVictims (at
    // most maxVictims) are chosen; a zero deficit picks exactly minVictims. The estimate excludes
    // READY-token pins and may be 0 or deferred by old readers: keep planning, do not wait.
    std::vector<std::uint64_t> SelectSpaceVictims(
        std::uint64_t requiredSegmentBytes, const std::vector<std::uint64_t> &excludedGenerations,
        std::size_t maxVictims = 32, std::uint64_t *predictedReclaimBytes = nullptr,
        std::size_t minVictims = 0) const;

    // Writer only: row generations after the pending transaction (no epoch kept, nothing copied).
    std::vector<std::uint64_t> PendingRowGenerations() const;

    bool HasPending() const noexcept;

    PublicationPhase GetPendingPhase() const;

    static constexpr std::size_t kAdvanceWorkQuantum = 32;
    static constexpr std::uint64_t kAdvanceSubmissionBytes = 4ULL * 1024 * 1024;

    // Non-blocking step on successive Control turns; bounds segment operations and started upload
    // bytes (one larger segment still starts). Both limits must be positive.
    bool AdvancePending(std::size_t workQuantum = kAdvanceWorkQuantum,
                        std::uint64_t submissionBytes = kAdvanceSubmissionBytes);

    std::shared_ptr<const GpuEpoch> CandidateEpoch() const;

    const std::vector<ResidencyResult> &PendingResults() const;
    
    std::vector<ResidencyResult> NarrowPendingPromotions(
        const std::vector<std::size_t> &survivingIndices);
    
    std::vector<HostPosting> ExportReadyPendingPostings();

    std::vector<ResidencyResult> CommitPending();

    void AbortPending();

    std::shared_ptr<const ReadyPostingToken> AcquireReadyPosting(SizeType postingID,
                                                                           std::uint64_t effectiveRows);

    std::shared_ptr<const GpuEpoch> CurrentEpoch() const;

    ResidencyStats Stats() const;
    ResidencyStats Usage() const;

    bool HasPosting(SizeType postingID, std::uint64_t effectiveRows) const;

    void Reset(bool shutdown = false);

  private:
    class Impl;
    std::unique_ptr<Impl> m_impl;
};

// Creates the shared CUDA posting arena (arenaBytes, up to leaseCapacity leases) and returns its
// upload adapter (ResidencyConfig::beginOwnedUpload). `observation` is required.
BeginOwnedUpload CreateQueryCacheCudaUploaders(
    int device, std::uint64_t arenaBytes, std::size_t leaseCapacity,
    std::shared_ptr<ObservationCollector> observation);

} // namespace RVECTOR
} // namespace SPTAG
