// Internal declarations of the residency manager (Core/Residency.h): ownership records, the
// READY-token state and Residency::Impl. Members are defined in (only these files include it):
//   Residency.cpp                         lifecycle, queries, eviction, certificates
//   Residency/ResidencyAccounting.cpp     byte accounting
//   Residency/ResidencyPrepare.cpp        publication preparation (mutation, postings, input)
//   Residency/ResidencyTransaction.cpp    publication transaction (begin, advance, commit)
//   Residency/ResidencyPromotion.cpp      promotion
#pragma once

#include "inc/Core/RVector/Core/Residency.h"
#include "inc/Core/RVector/Posting/PostingSource.h"
#include "inc/Helper/Logging.h"
#include "src/Core/RVector/Core/Residency/CanonicalVidTable.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace SPTAG
{
namespace RVECTOR
{
namespace residency_detail
{

// One resident segment of a posting: the device allocation and its descriptor.
struct OwnedSegment
{
    DeviceAllocation allocation;
    GpuResidentSegment descriptor;

    // Decoded host bytes [typed matrix][alignment padding][VIDs]; reset once the upload is READY.
    std::shared_ptr<const std::vector<unsigned char>> pendingUpload;
};

struct ResidentPostingCertificate;

// Identity of one certified resident posting; PreparePosting checks a returned READY token
// against it.
struct ResidentPostingDescriptor
{
    VectorValueType valueType = VectorValueType::Undefined;
    int dimension = 0;
    int device = 0;
    SizeType postingID = -1;
    std::uint64_t effectiveRows = 0;
};

// One immutable posting owner is shared by all rows/epochs using this CID.
// Its final owner returns the arena lease; row eviction alone does not call cudaFree.
struct OwnedPosting
{
    SizeType postingID = -1;
    std::uint64_t effectiveRows = 0;
    std::vector<OwnedSegment> segments;

    // Canonical-table VIDs, one per source row, so a same-CID re-supply can compare row VIDs.
    CanonicalVidLease canonicalVids;

    // Immutable decoded byte charge (no recount per epoch).
    std::uint64_t segmentBytes = 0;

    // Weak: certificate reuse without an ownership cycle.
    std::weak_ptr<ResidentPostingCertificate> certificate;

    // Measure pass that last counted this owner as active, live or retired; deduplicates owners
    // without hash sets. Control worker only (no synchronization); 0 never matches a pass.
    mutable std::uint64_t activeMark = 0;
    mutable std::uint64_t liveMark = 0;
    mutable std::uint64_t retiredMark = 0;

    // True exactly while postingDirectory[postingID] is this owner (kept by Commit and Reset).
    // Control worker only.
    bool inDirectory = false;
};

// Certificate that a posting's segments form a complete READY prefix (no unfinished DMA, no gaps).
struct ResidentPostingCertificate
{
    std::shared_ptr<OwnedPosting> posting;
    std::shared_ptr<const ResidentPostingDescriptor> descriptor;
    std::shared_ptr<const void> source;
    std::shared_ptr<const void> authority;

    // Writer-only: candidate bytes already have pending charges.
    bool wasPublished = false;

    // Live READY tokens (the only holders); publication ownership is not a reader pin.
    mutable std::atomic<std::uint64_t> externalPins{0};
};

// Descriptor occurrence counts, per row or summed over rows.
struct RowTotals
{
    std::uint64_t seeds = 0;
    std::uint64_t candidates = 0;
    std::uint64_t segments = 0;
};

// One resident cache row. Instances are immutable once published; a changed row is copied.
struct OwnedRow
{
    // Physical position in the epoch arrays; reused after eviction (`generation` is the identity).
    std::size_t cacheRow = 0;
    std::shared_ptr<const GpuCacheRowData> metadata;

    // Logical row identity (monotonic); also the GPU tie-break order of the row.
    std::uint64_t generation = 0;

    // Always 1 (row postings never change); kept in the GPU row descriptor and snapshot format.
    std::uint64_t coverageRevision = 1;

    // postings[0, basePostingCount) is base coverage; later entries are supplements.
    std::size_t basePostingCount = 0;
    std::shared_ptr<RecencyCell> recency;

    // Representative query in the original typed layout.
    std::vector<unsigned char> representative;

    // Only seeds are kept; a full native route would pin CPU coverage and workspaces.
    std::shared_ptr<const SeedData> seeds;

    // Seed coordinates, kept until commit (a narrowed publication certifies its rows again).
    std::shared_ptr<const SeedCoordinates> seedCoordinates;
    float radiusSquared = 0;

    // Candidate posting owners in candidate-edge order; shared by rows with the same CID.
    std::vector<std::shared_ptr<OwnedPosting>> postings;

    // Canonical-table VIDs of the seeds (certification only); shared by row copies, released once.
    std::shared_ptr<const CanonicalVidLease> canonicalSeeds;
    RowTotals totals;
};

// Owner tree of one published epoch (its persistentSegmentOwner): readers of an old epoch keep
// rows, postings and source alive.
struct EpochLifetime
{
    // Readers retain it after the manager replaces its current epoch.
    std::shared_ptr<const void> source;

    // Row owners pin their postings; a new epoch copies R row pointers, not R*H references.
    std::deque<std::shared_ptr<OwnedRow>> rows;

    // Built once from the proposed directory before any upload; live exactly as long as the epoch.
    std::vector<std::shared_ptr<OwnedPosting>> postingOwners;
    std::uint64_t postingOwnerListBytes = 0;
    std::uint64_t metadataBytes = 0;

    // Owning GPU epoch, set when READY; weak to avoid a cycle. Byte accounting asks it which
    // metadata arrays are shared. Expired while the epoch (and its arrays) is being destroyed.
    std::weak_ptr<const GpuEpoch> epoch;
};

// total += value with overflow detection; returns false when the sum would overflow.
inline bool AddBytes(std::uint64_t value, std::uint64_t &total)
{
    return CheckedPostingAdd(total, value, total);
}

// Physical segment bytes of a posting (allocations including aligned VID storage).
inline std::uint64_t PostingBytes(const OwnedPosting &posting)
{
    std::uint64_t total = 0;
    for (const auto &segment : posting.segments)
    {
        if (!AddBytes(segment.descriptor.segmentBytes, total))
        {
            throw std::overflow_error("Resident Posting bytes overflow");
        }
    }

    return total;
}

// Unique posting owners keyed by owner address.
using PostingOwners = std::map<const OwnedPosting *, std::shared_ptr<OwnedPosting>>;

inline std::uint32_t NarrowIndex(std::size_t count)
{
    if (count > (std::numeric_limits<std::uint32_t>::max)())
    {
        throw std::overflow_error("GPU resident directory index overflow");
    }

    return static_cast<std::uint32_t>(count);
}

} // namespace residency_detail

// Makes the shared types visible to the residency sources.
using namespace residency_detail;

// State behind a READY token: pins one certified posting owner and its source through the
// certificate, whose externalPins counts the live states.
struct ReadyPostingToken::State
{
    // Set right after construction (TokenForCertificate); never null.
    std::shared_ptr<const ResidentPostingCertificate> certificate;

    ~State()
    {
        // Token copies share this state; only the final owner releases the pin.
        certificate->externalPins.fetch_sub(1, std::memory_order_release);
    }
};

// Residency manager, used only by the control thread: logical directory, bounded canonical-VID
// table, weak tracking for byte accounting, and at most one in-flight publication (`pending`).
class Residency::Impl
{
  public:
    explicit Impl(ResidencyConfig options);

    ResidencyResult Failure(ResidencyStatus status, const std::string &reason);

    std::vector<std::shared_ptr<EpochLifetime>> LiveEpochs() const;

    // Certifies that `vectorID` denotes `coordinates` and records it in `lease`. Throws
    // std::invalid_argument on a conflict, std::length_error when the table is full of live VIDs;
    // a failed call changes nothing.
    void CertifyVector(CanonicalVidLease &lease, SizeType vectorID,
                       const unsigned char *coordinates);

    std::shared_ptr<ResidentPostingCertificate> CertificateFor(const std::shared_ptr<OwnedPosting> &posting,
                                                               std::shared_ptr<const void> source);

    // Issues a READY token; the pin is released when the last copy of its state dies.
    static std::shared_ptr<const ReadyPostingToken> TokenForCertificate(
        const std::shared_ptr<const ResidentPostingCertificate> &certificate)
    {
        auto state = std::make_shared<ReadyPostingToken::State>();
        state->certificate = certificate;
        certificate->externalPins.fetch_add(1, std::memory_order_acq_rel);
        return std::shared_ptr<const ReadyPostingToken>(new ReadyPostingToken(std::move(state)));
    }

    std::uint64_t MeasureResidentHostBytes(std::uint64_t *externalPins = nullptr) const;

    // Posting owners by address, to count each physical posting once.
    using OwnerSet = std::unordered_set<const OwnedPosting *>;

    // READY tokens and certificates whose posting is not a surviving directory owner; only these
    // can change the byte totals.
    struct DetachedPins
    {
        std::vector<std::shared_ptr<const ReadyPostingToken>> tokens;
        std::vector<std::shared_ptr<ResidentPostingCertificate>> certificates;
    };

    // Certificates that must be counted: published once, or pinned by an external reader.
    static bool CertificateIsAccounted(const ResidentPostingCertificate &certificate)
    {
        return certificate.wasPublished || certificate.externalPins.load(std::memory_order_acquire) != 0;
    }

    // A prepared, uncommitted directory change, built before the upload so Commit cannot fail or
    // allocate. directoryNodes/reverseNodes: owner and sorted generations of touched CIDs;
    // addedOwners/removedOwners: owners entering/leaving; freeCacheRowNodes: cache rows vacated;
    // rowNodes: new/changed rows; totals/segmentBytes/activePostings: values after the change.
    struct Mutation
    {
        RowTotals totals;
        std::vector<std::uint32_t> changedCacheRows;
        std::vector<SizeType> touched;

        std::map<SizeType, std::shared_ptr<OwnedPosting>> directoryNodes;
        std::map<SizeType, std::vector<std::uint64_t>> reverseNodes;
        std::vector<std::shared_ptr<OwnedPosting>> addedOwners;
        std::unordered_set<const OwnedPosting *> removedOwners;

        std::uint64_t addedBytes = 0;
        std::uint64_t removedBytes = 0;
        std::uint64_t segmentBytes = 0;
        std::size_t activePostings = 0;

        std::set<std::size_t> freeCacheRowNodes;
        std::map<std::uint64_t, const OwnedRow *> rowNodes;
        std::vector<std::uint64_t> removedGenerations;
    };

    static void ChangeTotal(std::uint64_t &total, std::uint64_t value, bool add);

    Mutation PrepareMutation(const std::deque<std::shared_ptr<OwnedRow>> &next) const;

    // Byte accounting for admission; `mutation` is the proposed change (null: current state).
    // Fast path when only the current epoch is live, else MeasureFullMarked (exact union).
    ResidencyStats Measure(const Mutation *mutation = nullptr, bool projectReplacement = false) const
    {
        StageTimer timer(config.observation,
                                   &ObservationCollector::residencyAccountingNs,
                                   &ObservationCollector::residencyAccountingCount);
        const ResidencyStats result = MeasureCurrent(mutation, projectReplacement);
        return result;
    }

    ResidencyStats MeasureCurrent(const Mutation *mutation, bool projectReplacement) const;

    // Device bytes of epoch metadata kept by live epochs; shared owners count once.
    //   live     all owners
    //   retired  owners that only retiring epochs keep
    struct MetadataTotals
    {
        std::uint64_t live = 0;
        std::uint64_t retired = 0;
    };

    // Metadata totals of `live`. Every epoch but the current one is retiring; with `retiresCurrent`
    // the current one is too (it is being replaced while a reader holds it).
    MetadataTotals MeasureMetadata(const std::vector<std::shared_ptr<EpochLifetime>> &live,
                                   bool retiresCurrent) const;

    // Slow path of MeasureCurrent (several live epochs); deduplicates with the marks of `pass`.
    ResidencyStats MeasureFullMarked(const Mutation *mutation, std::uint64_t pass,
                                               const std::vector<std::shared_ptr<EpochLifetime>> &live,
                                               const DetachedPins &detached, bool projectReplacement) const;

    // Latest Measure pass number (control worker only).
    mutable std::uint64_t accountingPass = 0;

    void ObserveReuse(const OwnedPosting &posting) const
    {
        Observe(config.observation, &ObservationCollector::reusedSegments, posting.segments.size());
        Observe(config.observation, &ObservationCollector::reusedSegmentBytes,
                PostingBytes(posting));
    }

    std::shared_ptr<OwnedPosting> PreparePosting(
        const HostPosting &input, const std::map<SizeType, std::shared_ptr<OwnedPosting>> *staged = nullptr);

    // Segment checks and descriptors of PreparePosting (new owner). Segment layout:
    // [validRows x dimension matrix][padding to alignof(SizeType)][validRows x VID].

    // Byte layout of one validated segment.
    struct ValidatedSegment
    {
        std::uint64_t endRow = 0;        // first source row after the segment
        std::uint64_t alignedMatrix = 0; // byte offset of the VID plane (matrix rounded up)
        std::uint64_t bytes = 0;         // total decoded bytes: alignedMatrix + VIDs
    };

    // Exception texts of the three segment checks (each caller keeps its own wording).
    struct SegmentErrors
    {
        const char *coverage;  // empty, not contiguous from expectedRow, past endRowLimit, overflow
        const char *byteLimit; // larger than config.maxSegmentBytes (or than size_t)
        const char *bytes;     // segment data missing or not exactly `bytes` long
    };

    // Checks that `source` covers rows from expectedRow up to endRowLimit with exactly the decoded
    // bytes needed (within config.maxSegmentBytes); else throws std::invalid_argument.
    ValidatedSegment ValidateSegment(const HostSegment &source, std::uint64_t expectedRow,
                                     std::uint64_t endRowLimit, const SegmentErrors &errors) const;

    // Appends a validated segment starting at source row firstRow to `posting` (VIDs at
    // layout.alignedMatrix), with its data as pending upload, and adds its bytes.
    void AppendSegment(OwnedPosting &posting, const HostSegment &source,
                       const ValidatedSegment &layout, std::uint64_t firstRow) const;

    GpuEpochInput BuildInput(const std::deque<std::shared_ptr<OwnedRow>> &next,
                                       const std::shared_ptr<EpochLifetime> &lifetime, std::uint64_t nextGeneration,
                                       const Mutation &mutation) const;

    // The in-flight publication; its owned tickets retain DMA sources and leases. `uploads`:
    // segments (owned by mutation.addedOwners) not yet READY, index-aligned with
    // uploadOperations/uploadReady/uploadFailed.
    struct ResidencyTransaction
    {
        // First member, so the host charge outlives every prepared owner until commit or rollback.
        std::vector<std::shared_ptr<const void>> workingOwners;

        PublicationPhase phase = PublicationPhase::UploadSubmit;
        std::deque<std::shared_ptr<OwnedRow>> next;
        Mutation mutation;
        std::shared_ptr<EpochLifetime> lifetime;
        std::shared_ptr<const GpuEpoch> epoch;
        std::shared_ptr<const RecencyView> expectedRecencyView;

        std::vector<OwnedSegment *> uploads;
        std::vector<std::unique_ptr<IPendingUpload>> uploadOperations;
        std::unique_ptr<IGpuPendingEpoch> epochOperation;
        std::vector<bool> uploadReady;
        std::vector<bool> uploadFailed;

        // Upload being submitted or polled; failures are attributed to it.
        std::size_t activeUploadIndex = (std::numeric_limits<std::size_t>::max)();

        // submitCursor: next upload to submit; pollCursor: round-robin poll cursor.
        std::size_t submitCursor = 0;
        std::size_t pollCursor = 0;
        std::size_t readyUploads = 0;

        // Metadata byte budget (remaining peak headroom at Begin).
        std::uint64_t metadataBudget = 0;

        // Manager generation when the transaction began; Commit refuses if it has moved.
        std::uint64_t baseGeneration = 0;

        // Row generation echoed in the Begin result and log.
        std::uint64_t changedRow = 0;

        // Rows with generation >= this are new and get their recency stamp before exposure.
        std::uint64_t firstNewGeneration = 0;

        // Row generations consumed by a promotion batch; added to nextRowGeneration at commit.
        std::size_t generationAdvance = 0;

        // Rows removed (explicit eviction or LRU), for observation.
        std::size_t removedRows = 0;
        bool explicitEviction = false;

        std::vector<ResidencyResult> results;

        // Prepared rows for rebuilding a smaller proposal without recopying or repeating DMA.
        std::vector<std::shared_ptr<OwnedRow>> promotionRows;

        std::chrono::steady_clock::time_point started;
    };

    ResidencyResult BeginPublish(std::deque<std::shared_ptr<OwnedRow>> next,
                                           std::shared_ptr<const void> sourceOwner, std::uint64_t changedRow,
                                           std::uint64_t firstNewGeneration = 0);

    // postingArenaPlacementFailure marks the failed results as an arena placement failure.
    void FailPending(ResidencyStatus status, const std::string &reason,
                     bool postingArenaPlacementFailure = false);

    void RecordUploadFailure();

    void RecordElapsed(QueryCacheObservationCounter sum, QueryCacheObservationCounter count,
                       std::chrono::steady_clock::time_point begin) const;

    static std::uint64_t ElapsedNs(std::chrono::steady_clock::time_point begin)
    {
        return static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - begin).count());
    }

    // Phase steps of Advance().
    bool AdvanceAbortDrain(ResidencyTransaction &transaction, std::size_t workQuantum);
    void SubmitUploads(ResidencyTransaction &transaction, std::size_t workQuantum,
                       std::uint64_t submissionBytes);
    void PollUploads(ResidencyTransaction &transaction, std::size_t workQuantum);
    void SubmitMetadata(ResidencyTransaction &transaction);
    bool PollMetadata(ResidencyTransaction &transaction);

    bool Advance(std::size_t workQuantum, std::uint64_t submissionBytes);

    void Commit();

    // The in-flight publication (at most one), owned by the control thread.
    std::unique_ptr<ResidencyTransaction> pending;

    // Writer-only scratch: original proposed generations (with holes) kept across replanning.
    std::vector<std::uint64_t> plannedRowGenerations;

    ResidencyConfig config;

    // Identity stamped into certificates and tokens; tokens from another manager are rejected.
    const std::shared_ptr<const void> tokenAuthority = std::make_shared<int>(0);

    std::shared_ptr<RecencyClock> recencyClock;

    // Current logical rows in insertion order.
    std::deque<std::shared_ptr<OwnedRow>> rows;

    // CID -> unique owner of every posting referenced by a current row.
    std::map<SizeType, std::shared_ptr<OwnedPosting>> postingDirectory;

    // CID -> sorted generations of the current rows that reference it.
    std::map<SizeType, std::vector<std::uint64_t>> reverseRows;

    // Row generation -> row (non-owning); changed only at commit.
    std::map<std::uint64_t, const OwnedRow *> rowDirectory;

    // Unused physical cache rows (updated at commit).
    std::set<std::size_t> freeCacheRows;

    // Weak: accounts detached READY allocations without retaining them.
    std::vector<std::weak_ptr<const ReadyPostingToken>> readyTokens;

    // Weak, for accounting of detached certificates.
    std::vector<std::weak_ptr<ResidentPostingCertificate>> certificates;

    // Descriptor totals and unique segment bytes of the current directory.
    RowTotals activeTotals;
    std::uint64_t activeSegmentBytes = 0;

    // VID -> (coordinate hash, owner count), at most maxCanonicalVectors live VIDs. Leases co-own
    // it, so it outlives the manager while old epochs remain.
    const std::shared_ptr<CanonicalVidTable> canonicalTable =
        std::make_shared<CanonicalVidTable>(config.maxCanonicalVectors);

    // Every live EpochLifetime (current and reader-held), tracked weakly.
    std::vector<std::weak_ptr<EpochLifetime>> epochs;

    // Current published epoch objects.
    std::shared_ptr<const GpuEpoch> currentEpoch;
    std::shared_ptr<EpochLifetime> currentLifetime;

    // generation: current epoch (Begin proposes + 1); nextRowGeneration: next row generation.
    std::uint64_t generation = 0;
    std::uint64_t nextRowGeneration = 1;
};

} // namespace RVECTOR
} // namespace SPTAG
