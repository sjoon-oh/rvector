// Data model of the GPU-resident query cache (segments, rows, epochs, lookup decisions, slot
// sizes, coverage mirror, notice); most code includes QueryCacheResident.h instead.
#pragma once

#include "inc/Core/RVector/Gpu/QueryCacheResidentConfig.h"
#include "inc/Core/RVector/HeadMatrix/HeadMatrixRouter.h"

#include "inc/Core/RVector/Core/RouteData.h"
#include "inc/Core/RVector/Core/Policy/Recency.h"

#include "inc/Core/RVector/Gpu/PostingTypes.h"
#include "inc/Core/RVector/Gpu/ResidentPostingTable.h"
#include "inc/Core/RVector/Posting/CheckedArithmetic.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace SPTAG
{
namespace RVECTOR
{

// Non-owning descriptor of a READY resident segment; the epoch's persistentSegmentOwner pins it
// (CUDA reader tickets are not persistent pins). Byte offsets within one allocation:
// [typed vectors: validRows x rowStride] [alignment padding] [VID: validRows].
struct GpuResidentSegment
{
    // Device address inside an arena lease; not owned.
    const unsigned char *data = nullptr;
    std::uint64_t segmentBytes = 0;
    std::uint64_t matrixOffset = 0;
    std::uint64_t idsOffset = 0;
    std::uint64_t rowStride = 0;
    std::uint64_t firstSourceRow = 0;
    std::uint64_t validRows = 0;
    SizeType postingID = -1;
};

// Miss scoring segment descriptors per GPU slot: two per route posting of a full batch.
inline std::uint64_t PqGpuMissSegmentCapacity(int maxBatch, int routeLimit)
{
    const std::uint64_t segments = std::uint64_t(maxBatch) * std::uint64_t(routeLimit) * 2;
    return segments > 0 ? segments : 1;
}

// Device and pinned bytes of one slot's GPU PQ selection and miss scoring buffers, exactly as
// Slot::InitializeRoute allocates them; shared by the GPU memory plan and the route report.
struct PqGpuSlotBytes
{
    std::uint64_t device = 0; // scratch and its 8-byte cursor, records, miss scoring buffers
    std::uint64_t pinned = 0; // host copies of records, miss results and statuses
};

// Miss partials exist only when partitionCapacity > 1 (the builder passes maxWarpsPerQuery as an
// upper bound, the backend the planned capacity). scratchBytes: one slot's selection scratch;
// recordBytes: one query's record. Callers bound maxBatch and maxK to 1..4096, so no overflow.
inline PqGpuSlotBytes PqGpuSlotMemory(int maxBatch, int maxK, int routeLimit, int partitionCapacity,
                                      std::uint64_t scratchBytes, std::uint64_t recordBytes)
{
    const std::uint64_t batch = std::uint64_t(maxBatch);
    const std::uint64_t resultBytes = batch * std::uint64_t(maxK) * sizeof(GpuPostingResult);
    PqGpuSlotBytes bytes;

    // PQ selection: the scratch with its bump cursor and the per-query records.
    bytes.device = scratchBytes + sizeof(unsigned long long) + batch * recordBytes;

    // Miss scoring: counts, CSR offsets, segment list, work plans, partials, top-K, status bytes.
    bytes.device += batch * sizeof(std::uint32_t) + (batch + 1) * sizeof(std::uint32_t);
    bytes.device += PqGpuMissSegmentCapacity(maxBatch, routeLimit) * sizeof(GpuResidentSegment);
    bytes.device += batch * sizeof(GpuResidentWorkPlan);
    if (partitionCapacity > 1)
        bytes.device += std::uint64_t(partitionCapacity) * resultBytes;
    bytes.device += resultBytes + batch;

    // Pinned host copies: the records, the miss results and their statuses.
    bytes.pinned = batch * recordBytes + resultBytes + batch;
    return bytes;
}

// A row's candidate posting: its range in the epoch's segment array and the rows scored for it.
struct GpuResidentCandidate
{
    SizeType postingID = -1;
    std::uint32_t firstSegment = 0;
    std::uint32_t segmentCount = 0;
    std::uint64_t effectiveRows = 0;
};

// One cache row: candidate and seed ranges into the epoch arrays and a squared acceptance radius;
// `active` marks an occupied row. `generation` detects stale row reuse.
struct GpuCacheRow
{
    std::uint64_t generation = 0;
    std::uint32_t firstCandidate = 0;
    std::uint32_t candidateCount = 0;
    std::uint32_t firstSeed = 0;
    std::uint32_t seedCount = 0;
    
    float radiusSquared = 0;
    bool active = false;
    
    // Logical insertion order; survives row reuse and LRU eviction and keeps GPU ties stable.
    std::uint64_t order = 0;
    
    // Changes with posting content, independently of row replacement.
    std::uint64_t coverageRevision = 1;
    
    // Candidates: base prefix, then Demand Push supplements.
    std::uint32_t baseCandidateCount = 0;
};

// Rows per epoch metadata page (copy-on-write unit) and device bytes of one row descriptor (cache
// row plus four row-array addresses; DeviceRow checks it), for the memory plan without CUDA types.
inline constexpr int GpuMetadataPageRows = 256;
inline constexpr std::size_t GpuDeviceRowBytes = sizeof(GpuCacheRow) + 4 * sizeof(void *);

// 56 bytes: `active` is padded up to the 8-byte `order`.
static_assert(sizeof(GpuCacheRow) == 56, "GpuCacheRow layout changed; check the memory plan");

// Immutable host data of one row; owns no GPU segments, so a coverage mirror cannot pin VRAM.
struct GpuCacheRowData
{
    std::vector<unsigned char> representative;
    std::vector<GpuResidentCandidate> candidates;
    std::vector<GpuResidentSegment> segments;
    
    // Shared immutable seed arrays; null for a row without seeds.
    std::shared_ptr<const SeedData> seeds;

    const std::vector<SizeType> &SeedIDs() const noexcept
    {
        return QueryCacheSeedIDs(seeds);
    }

    // Seed heads; their coordinates live in the head router's arena.
    const std::vector<SizeType> &SeedHeadIDs() const noexcept
    {
        return QueryCacheSeedHeadIDs(seeds);
    }
};

// Input of one epoch: row descriptors, row data shared between epochs and a segment owner. The
// factory packs representatives into dense FP32 pages and copies only changed rows/pages.
struct GpuEpochInput
{
    VectorValueType valueType = VectorValueType::Undefined;
    
    int dimension = 0;
    std::uint64_t epochGeneration = 0;
    std::vector<GpuCacheRow> rows;

    // Holds the segment pins; data must be immutable and replicated VIDs must score the same.
    std::shared_ptr<const void> persistentSegmentOwner;

    // Host-only, indexed by GPU row; never copied to CUDA.
    std::shared_ptr<const RecencyView> recencyView;

    // Certified row data per cache row (null if inactive); representatives/seeds keep their dtype.
    std::vector<std::shared_ptr<const GpuCacheRowData>> rowData;

    // Delta: base epoch plus the rows whose descriptor or row data changed. An empty list means no
    // change only when hasCacheRowDelta is set; without a delta every row is prepared.
    bool hasCacheRowDelta = false;
    std::uint64_t deltaBaseGeneration = 0;
    std::vector<std::uint32_t> changedCacheRows;
};

// GPU lookup result of one query: Hit, or why it was not served.
enum class GpuOutcome : int
{
    Hit = 0,
    EmptyCache,
    ConfidenceMiss,
    CapacityMiss,
    DescriptorMiss
};

// Flat selection scratch [batch, topM], ordered by distance then logical insertion order.
struct GpuNearSelection
{
    int row = -1;
    float distance = MaxDist;
    
    std::uint64_t generation = 0;
    std::uint64_t order = 0;
    std::uint64_t coverageRevision = 1;
};

// Per-query lookup decision: outcome, primary row, and selected-row and planned-work counters. A
// query with nearSelectedCount < minSelectedRows is not served (ConfidenceMiss with a primary).
struct GpuDecision
{
    GpuOutcome outcome = GpuOutcome::EmptyCache;
    
    int row = -1;
    float representativeDistance = MaxDist;
    
    std::uint64_t rowGeneration = 0;
    std::uint32_t nearSelectedCount = 0;
    std::uint32_t uniqueCandidates = 0;
    std::uint32_t candidateOccurrences = 0;
    std::uint64_t scoredRows = 0;
};

// Values of one query row (the router's dimension); throws std::invalid_argument without a router.
inline std::uint64_t GpuQCQueryRowValues(const GpuResidentConfig &config)
{
    if (!config.headRouter || config.headRouter->Dimension() <= 0)
        throw std::invalid_argument("GPU QueryCache backend needs a device head router");

    return std::uint64_t(config.headRouter->Dimension());
}

// Bytes of one query row in the router's element type (dimension x element size).
inline std::uint64_t GpuQCQueryRowBytes(const GpuResidentConfig &config)
{
    return GpuQCQueryRowValues(config) * GetValueTypeSize(config.headRouter->ValueType());
}

// Device bytes of one GPU slot's fixed scratch at maxBatch, exactly as Slot::Initialize allocates
// (partition scratch is planned separately). Overflow throws std::invalid_argument.
inline std::uint64_t GpuSlotDeviceBytes(const GpuResidentConfig &config)
{
    const auto add = [](std::uint64_t left, std::uint64_t right) {
        return CheckedAddOrThrow<std::invalid_argument>(left, right, "Resident resource size overflow");
    };

    const auto multiply = [](std::uint64_t left, std::uint64_t right) {
        return CheckedMultiplyOrThrow<std::invalid_argument>(left, right, "Resident resource size overflow");
    };

    const std::uint64_t batch = std::uint64_t(config.maxBatch);

    // typedQuery (row bytes in the element type) + queryMatrix (FP32), both [maxBatch, dimension].
    std::uint64_t bytes = multiply(batch, add(GpuQCQueryRowBytes(config),
                                     multiply(GpuQCQueryRowValues(config), sizeof(float))));

    // dots: GEMM scratch [maxBatch, lookupTile] floats.
    bytes = add(bytes, multiply(batch, multiply(config.lookupTile, sizeof(float))));

    // results: final Top-K [maxBatch, maxK].
    bytes = add(bytes, multiply(batch, multiply(config.maxK, sizeof(GpuPostingResult))));

    // queryNorms [maxBatch] floats + decisions [maxBatch].
    bytes = add(bytes, multiply(batch, sizeof(float) + sizeof(GpuDecision)));

    // nearSelections [maxBatch, topM] + int candidateIndices [maxBatch, topM * maxCandidatesPerRow]
    return add(bytes, multiply(multiply(batch, config.topM),
                               add(sizeof(GpuNearSelection),
                                   multiply(config.maxCandidatesPerRow, sizeof(int)))));
}

// Pinned staging bytes of one GPU slot (query, results, decisions, nearSelections); staging stays
// pinned until the slot's final event is observed.
inline std::uint64_t GpuSlotPinnedBytes(const GpuResidentConfig &config)
{
    const auto add = [](std::uint64_t left, std::uint64_t right) {
        return CheckedAddOrThrow<std::invalid_argument>(left, right, "Resident resource size overflow");
    };

    const auto multiply = [](std::uint64_t left, std::uint64_t right) {
        return CheckedMultiplyOrThrow<std::invalid_argument>(left, right, "Resident resource size overflow");
    };

    const std::uint64_t batch = std::uint64_t(config.maxBatch);

    // hostQuery: [maxBatch] query rows in the element type.
    std::uint64_t bytes = multiply(batch, GpuQCQueryRowBytes(config));
    bytes = add(bytes, multiply(batch, multiply(config.maxK, sizeof(GpuPostingResult))));
    bytes = add(bytes, multiply(batch, sizeof(GpuDecision)));

    return add(bytes, multiply(multiply(batch, config.topM), sizeof(GpuNearSelection)));
}

// Slot bytes for device head routing (router scratch excluded), as Slot::InitializeRoute allocates.
struct GpuSlotRouteBytes
{
    std::uint64_t device = 0; // routed mask, one byte per query
    std::uint64_t pinned = 0; // its host copy and the route heads [maxBatch, capacity]
};

// The backend bounds maxBatch to 1..4096 and capacity to the router's, so no overflow.
inline GpuSlotRouteBytes GpuSlotRouteMemory(int maxBatch, int headRouteMaxCapacity)
{
    const std::uint64_t batch = std::uint64_t(maxBatch);

    GpuSlotRouteBytes bytes;
    bytes.device = batch;
    bytes.pinned = batch + batch * std::uint64_t(headRouteMaxCapacity) * sizeof(HeadMatrixRouteEntry);

    return bytes;
}

// One owner of epoch metadata device memory. Epochs share owners, so a total over epochs counts
// each `identity` (the same address in every epoch keeping it) once.
struct GpuMetadataOwner
{
    const void *identity = nullptr;
    std::uint64_t bytes = 0;
};

// Handle to one immutable published epoch; Input() is the host description it was built from.
class GpuEpoch
{
  public:
    virtual ~GpuEpoch() = default;
    virtual const GpuEpochInput &Input() const = 0;

    // Device bytes of every metadata array this epoch keeps alive, shared ones included.
    virtual std::uint64_t MetadataBytes() const = 0;

    // MetadataBytes() minus the arrays shared with the epoch it was built from (default: none).
    virtual std::uint64_t NewMetadataBytes() const
    {
        return MetadataBytes();
    }

    // Appends its metadata owners (may repeat; dedupe by `identity`); default: the epoch itself.
    virtual void AppendMetadataOwners(std::vector<GpuMetadataOwner> &owners) const
    {
        owners.push_back({this, MetadataBytes()});
    }

    // Device view of this epoch's resident posting table; empty unless residentPostingTable is
    // set. The arrays belong to the epoch and are complete once its READY event has completed.
    virtual GpuResidentPostingTableView ResidentPostings() const
    {
        return {};
    }
};

// CPU mirror of an epoch's rows/candidates/segments for CPU policy; owns no GPU memory.
struct GpuCoverage
{
    std::uint64_t epochGeneration = 0;
    std::vector<GpuCacheRow> rows;

    // Row data per cache row; segment addresses are descriptive only (no GPU pins).
    std::vector<std::shared_ptr<const GpuCacheRowData>> rowData;
};

// Early sideband: `token` names the group; decisions and selections give each query's outcome
// and top-M rows. The final Top-K arrives separately and owns the completion boundary.
struct GpuResidentNotice
{
    std::uint64_t token = 0;
    std::vector<GpuDecision> decisions;
    std::shared_ptr<const GpuCoverage> coverage;

    int nearSelectionStride = 0;
    std::vector<GpuNearSelection> nearSelections;
};

// Checks the mirror shape: stride (top-M) in 1..16 and decisions.size() * stride selections.
template <typename Output> inline void ValidateGpuQCNearSelections(const Output &output)
{
    if (output.nearSelectionStride < 1 || output.nearSelectionStride > 16 ||
        output.nearSelections.size() != output.decisions.size() * output.nearSelectionStride)
        throw std::runtime_error("QueryCache selection mirror shape mismatch");
}

// Selected top-M rows of one query (empty unless Hit). Throws std::runtime_error on an
// inconsistent mirror (count, primary row, identities, strict order or duplicates).
template <typename Output>
inline std::vector<GpuNearSelection> NearSelectedCacheRows(const Output &notice, std::size_t query)
{
    ValidateGpuQCNearSelections(notice);
    const auto &decision = notice.decisions.at(query);
    
    if (decision.outcome != GpuOutcome::Hit)
        return {};
    if (!decision.nearSelectedCount || decision.nearSelectedCount > unsigned(notice.nearSelectionStride))
        throw std::runtime_error("QueryCache selected row count mismatch");

    // Row `query` is [query * stride, query * stride + nearSelectedCount); the rest is padding.
    const auto first = notice.nearSelections.begin() + query * notice.nearSelectionStride;
    std::vector<GpuNearSelection> selected(first, first + decision.nearSelectedCount);

    // The primary decision must match the first selected row (the identity the GPU used).
    if (selected.front().row != decision.row || selected.front().generation != decision.rowGeneration ||
        selected.front().distance != decision.representativeDistance)
        throw std::runtime_error("QueryCache primary selection mismatch");

    // Check every identity and adjacent distance/order pair before trusting the mirror.
    for (std::size_t i = 0; i < selected.size(); ++i)
    {
        // Distances follow the index distance (inner-product distances may be negative).
        if (selected[i].row < 0 || !selected[i].generation || !selected[i].coverageRevision ||
            !std::isfinite(selected[i].distance))
            throw std::runtime_error("Invalid QueryCache selected row identity");

        const auto order = [](const GpuNearSelection &item) {
            return item.order ? item.order : std::uint64_t(item.row) + 1;
        };

        if (i && (selected[i - 1].distance > selected[i].distance ||
                  (selected[i - 1].distance == selected[i].distance && order(selected[i - 1]) >= order(selected[i]))))
            throw std::runtime_error("QueryCache selected rows are not uniquely ordered");
            
        // Physical row and logical generation must each occur once in the top-M union.
        for (std::size_t prior = 0; prior < i; ++prior)
            if (selected[prior].row == selected[i].row || selected[prior].generation == selected[i].generation)
                throw std::runtime_error("Duplicate QueryCache selected row");
    }

    return selected;
}

} // namespace RVECTOR
} // namespace SPTAG
