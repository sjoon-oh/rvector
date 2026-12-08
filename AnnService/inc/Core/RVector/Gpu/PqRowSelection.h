// GPU PQ row selection. After a group's GPU head routing, on the route stream, one block per routed
// query builds its route (same rule as the CPU evaluation), splits it into covered postings (whole
// resident copy, scored on the GPU) and cold postings (read from SSD), and picks cold rows by PQ
// distance into one fixed-size record per query (read on the host by PqRowsForColdPostings).
#pragma once

#include "inc/Core/Common.h"
#include "inc/Core/RVector/HeadMatrix/HeadMatrixRouter.h"
#include "inc/Core/RVector/Gpu/PostingTypes.h"
#include "inc/Core/RVector/Gpu/PqArena.h"
#include "inc/Core/RVector/Gpu/ResidentPostingTable.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

// cudaStream_t is `CUstream_st *`; declared here to avoid CUDA includes.
struct CUstream_st;

namespace SPTAG
{
namespace RVECTOR
{

// Selection rules from the index options, fixed per runtime:
// - maxDistRatio, routeLimit: route rule (MaxDistRatio, SearchInternalResultNum);
// - maxRows, minRows: R_max (QueryCachePqReadRows), R_min (QueryCachePqReadRowsMin, <= R_max);
// - nearPercent: near part = first nearPercent % of the route (QueryCachePqNearPercent, (0, 100]);
// - skipColdShare: no cold read when the near part's cold row share u <= it
//   (QueryCachePqSkipColdShare, [0, 1]; 0 = never skip).
// Otherwise R_eff = clamp(round(maxRows * u), minRows, maxRows) rows over all cold postings.
// Only a resident copy of all rows of a posting covers it.
struct PqRowSelectionRules
{
    float maxDistRatio = 0.0f;
    int routeLimit = 0;
    std::uint32_t maxRows = 0;
    std::uint32_t minRows = 0;
    double skipColdShare = 0.0;
    double nearPercent = 100.0;
};

// Kernel limits: the shared-memory sort holds a power-of-two key area for R; R stays below it.
constexpr std::uint32_t kPqRowSelectionMaxKeep = 2048;
constexpr std::uint32_t kPqRowSelectionMaxRows = 2000;

// Keys kept for R = `maxRows`: the smallest power of two that holds them.
constexpr std::uint32_t PqKeptKeyCapacity(std::uint32_t maxRows)
{
    std::uint32_t keys = 1;
    while (keys < maxRows)
        keys <<= 1;
    return keys;
}

static_assert(PqKeptKeyCapacity(kPqRowSelectionMaxRows) == kPqRowSelectionMaxKeep,
              "The largest R must need exactly the largest key area");

// 32-bit candidate key: cold posting position in the route (high bits), row in it (low bits).
// The hash stores key + 1 (0 = covered VID, 0xffffffff = empty), so keys stay below 0xfffffffe.
constexpr std::uint32_t kPqPositionBits = 11;
constexpr std::uint32_t kPqRowBits = 32 - kPqPositionBits;
constexpr std::uint32_t kPqMaxRouteLimit = (1u << kPqPositionBits) - 1;
constexpr std::uint32_t kPqMaxRowInKey = (1u << kPqRowBits) - 1;
static_assert((((kPqMaxRouteLimit - 1) << kPqRowBits) | kPqMaxRowInKey) < 0xfffffffeu,
              "A candidate key plus one must not reach the hash's empty marker");

// The only places that pack and unpack a candidate key.
SPTAG_RESIDENT_POSTING_HD inline std::uint32_t PqPackRowKey(std::uint32_t position,
                                                            std::uint32_t row)
{
    return (position << kPqRowBits) | row;
}

SPTAG_RESIDENT_POSTING_HD inline std::uint32_t PqKeyPosition(std::uint32_t key)
{
    return key >> kPqRowBits;
}

SPTAG_RESIDENT_POSTING_HD inline std::uint32_t PqKeyRow(std::uint32_t key)
{
    return key & kPqMaxRowInKey;
}

// True when `rules` fit the kernel; otherwise `reason` names the first violated limit.
inline bool PqRowSelectionRulesValid(const PqRowSelectionRules &rules, const char *&reason)
{
    if (rules.routeLimit < 1 || std::uint32_t(rules.routeLimit) > kPqMaxRouteLimit)
        reason = "route limit (SearchInternalResultNum) must lie in [1, 2047]";
    else if (rules.maxRows < 1 || rules.maxRows > kPqRowSelectionMaxRows)
        reason = "QueryCachePqReadRows must lie in [1, 2000] for the GPU selection";
    else if (rules.minRows > rules.maxRows)
        reason = "QueryCachePqReadRowsMin must not exceed QueryCachePqReadRows";

    // Written as "inside the range" so NaN fails.
    else if (!(rules.skipColdShare >= 0.0 && rules.skipColdShare <= 1.0))
        reason = "QueryCachePqSkipColdShare must lie in [0, 1]";
    else if (!(rules.nearPercent > 0.0 && rules.nearPercent <= 100.0))
        reason = "QueryCachePqNearPercent must lie in (0, 100]";
    else
        return true;

    return false;
}

// Rules from the route settings and the four read options; R_min above R_max is lowered to it.
// Throws std::invalid_argument for an out-of-range option or rules the kernel cannot run.
inline PqRowSelectionRules PqRowSelectionRulesFromOptions(float maxDistRatio, int routeLimit,
                                                          int readRows, int readRowsMin,
                                                          double skipColdShare, double nearPercent)
{
    // Check signed values first: the rules hold unsigned counts.
    if (readRows < 1)
        throw std::invalid_argument(
            "QueryCachePqReadRows must be at least 1 for the selective read");
    if (readRowsMin < 1)
        throw std::invalid_argument("QueryCachePqReadRowsMin must be at least 1");

    PqRowSelectionRules rules;
    rules.maxDistRatio = maxDistRatio;
    rules.routeLimit = routeLimit;
    rules.maxRows = static_cast<std::uint32_t>(readRows);

    // R_min above R_max would make the clamp empty; R_max wins.
    rules.minRows = static_cast<std::uint32_t>(readRowsMin < readRows ? readRowsMin : readRows);
    rules.skipColdShare = skipColdShare;
    rules.nearPercent = nearPercent;

    const char *reason = nullptr;
    if (!PqRowSelectionRulesValid(rules, reason))
        throw std::invalid_argument(std::string("GPU PQ selection: ") + reason);

    return rules;
}

enum class PqRowSelectionStatus : std::uint32_t
{
    NotRouted = 0,
    Selected = 1,
    Overflow = 2,
    UnknownHead = 3, 
};

// Fixed part of one record (64 bytes).
struct PqRowSelectionHeader
{
    std::uint32_t status = 0;            // PqRowSelectionStatus
    std::uint32_t routePostings = 0;
    std::uint32_t coldPostings = 0;
    std::uint32_t coveredPostings = 0;
    std::uint32_t rowsWritten = 0;       // used row array entries
    std::uint32_t candidateRows = 0;     // distinct cold VIDs no covered posting holds
    std::uint32_t selectedRows = 0;      // rows chosen over all cold postings (<= rowBudget)
    std::uint32_t rowBudget = 0;         // R_eff (0 when skipped)
    std::uint32_t coldSharePermille = 0; // near part's cold row share u, in 1/1000
    std::uint32_t nearPostings = 0;
    std::uint32_t nearColdPostings = 0;
    std::uint8_t decided = 0;            // 1: budget decided (some cold posting offered)
    std::uint8_t skipped = 0;            // 1: budget said skip (no cold row read)
    std::uint8_t reserved0[2] = {0, 0};
    
    // Pads to 64 bytes so the posting arrays start 16-byte aligned.
    std::uint32_t reserved[4] = {0, 0, 0, 0};
};

static_assert(sizeof(PqRowSelectionHeader) == 64, "record header layout");

// Cold posting (route order); its rows: row array [firstRow, firstRow + rowCount), ascending.
struct PqColdPosting
{
    SizeType postingID = -1;
    std::uint32_t firstRow = 0;
    std::uint32_t rowCount = 0;
};

// Covered posting: the GPU scores its rows [0, coveredRows) from a whole copy.
struct PqCoveredPosting
{
    SizeType postingID = -1;
    std::uint32_t coveredRows = 0;
};

// Record layout of one runtime: routeLimit bounds both posting arrays, rowCapacity (maxRows) the
// chosen rows. All records have one size; record q starts at q * RecordBytes().
struct PqRowSelectionShape
{
    std::uint32_t routeLimit = 0;
    std::uint32_t rowCapacity = 0;

    SPTAG_RESIDENT_POSTING_HD std::size_t ColdOffset() const
    {
        return sizeof(PqRowSelectionHeader);
    }

    SPTAG_RESIDENT_POSTING_HD std::size_t CoveredOffset() const
    {
        return ColdOffset() + std::size_t(routeLimit) * sizeof(PqColdPosting);
    }

    SPTAG_RESIDENT_POSTING_HD std::size_t RowOffset() const
    {
        return CoveredOffset() + std::size_t(routeLimit) * sizeof(PqCoveredPosting);
    }

    SPTAG_RESIDENT_POSTING_HD std::size_t RecordBytes() const
    {
        // Rounded up to 16 bytes so every record starts aligned.
        const std::size_t bytes = RowOffset() + std::size_t(rowCapacity) * sizeof(std::uint32_t);
        return (bytes + 15) / 16 * 16;
    }
};

// Sole row-list entry meaning "read the whole posting"; it lies outside every posting, so
// ChooseColdPages reads the posting whole.
constexpr std::uint32_t kPqReadWholePosting = 0xffffffffu;

// Up to this many cold postings are scanned; longer lists are sorted and binary-searched.
constexpr std::size_t kPqColdScanLimit = 128;

SPTAG_RESIDENT_POSTING_HD inline std::uint32_t PqNearPostingCount(std::uint32_t routeLength, double nearPercent)
{
    if (routeLength == 0)
        return 0;

    const double scaled = static_cast<double>(routeLength) * nearPercent / 100.0;
    const double rounded = ceil(scaled - 1e-9);

    if (!(rounded >= 1.0))
        return 1;
    if (rounded >= static_cast<double>(routeLength))
        return routeLength;
    return static_cast<std::uint32_t>(rounded);
}

// Row budget of one query: skip, or cold rows to choose; coldSharePermille is diagnostics only.
struct PqRowBudget
{
    bool skip = false;
    std::uint32_t rows = 0;
    std::uint32_t coldSharePermille = 1000;
};

// Skip when cold <= threshold * all near rows (threshold > 0), else R_eff = clamp(llround(R_max *
// u), R_min, R_max) with u = cold / all; a near part without rows counts as u = 1 (never skips).
SPTAG_RESIDENT_POSTING_HD inline PqRowBudget PqDecideRowBudget(std::uint64_t coldNearRows,
                                                               std::uint64_t coveredNearRows,
                                                               const PqRowSelectionRules &rules)
{
    PqRowBudget budget;
    const std::uint64_t nearRows = coldNearRows + coveredNearRows;
    const double coldShare =
        nearRows == 0 ? 1.0 : static_cast<double>(coldNearRows) / static_cast<double>(nearRows);

    // u in 1/1000, rounded up with integer arithmetic.
    budget.coldSharePermille =
        nearRows == 0 ? 1000u
                      : static_cast<std::uint32_t>((coldNearRows * 1000 + nearRows - 1) / nearRows);

    // No division, so an exact share (1 of 4 at threshold 0.25) skips.
    if (rules.skipColdShare > 0.0 && nearRows > 0 &&
        static_cast<double>(coldNearRows) <= rules.skipColdShare * static_cast<double>(nearRows))
    {
        budget.skip = true;
        budget.rows = 0;
        return budget;
    }

    // llround rounds halves away from zero on host and device.
    const std::uint32_t lower = rules.minRows < rules.maxRows ? rules.minRows : rules.maxRows;
    const std::uint64_t proportional =
        static_cast<std::uint64_t>(llround(static_cast<double>(rules.maxRows) * coldShare));

    std::uint64_t rows = proportional > lower ? proportional : lower;
    if (rows > rules.maxRows)
        rows = rules.maxRows;

    budget.rows = static_cast<std::uint32_t>(rows);
    return budget;
}

// Rows of `postingID` the epoch covers: `listRows` (PQ member list length) when a resident copy
// holds all of them, else 0.
SPTAG_RESIDENT_POSTING_HD inline std::uint32_t PqCoveredRows(
    const GpuResidentPostingTableView &table, SizeType postingID, std::uint32_t listRows)
{
    const std::int32_t index = FindResidentPosting(table, postingID);
    if (index < 0)
        return 0;

    const std::uint32_t coveredRows = table.entries[index].coveredRows;
    return coveredRows != 0 && coveredRows == listRows ? coveredRows : 0;
}

// Record shape for `rules`: one entry per route posting in each array, R_max rows.
inline PqRowSelectionShape PqRowSelectionShapeFor(const PqRowSelectionRules &rules)
{
    PqRowSelectionShape shape;
    shape.routeLimit = static_cast<std::uint32_t>(rules.routeLimit);
    shape.rowCapacity = rules.maxRows;

    return shape;
}

// Everything one selection launch reads and writes (device addresses).
struct PqRowSelectionLaunch
{
    // Queries (UInt8, Int8 or Float); `dot`: inner product (Cosine, InnerProduct), else L2.
    int count = 0;
    const void *typedQueries = nullptr;
    VectorValueType valueType = VectorValueType::Undefined;
    int dimension = 0;
    bool dot = false;

    const HeadMatrixRouteEntry *heads = nullptr;
    int headCapacity = 0;
    const unsigned char *rowMask = nullptr;

    GpuResidentPostingTableView residentPostings;
    PqDeviceView pq;
    PqRowSelectionRules rules;

    void *scratch = nullptr;
    std::uint64_t scratchBytes = 0;
    unsigned long long *scratchCursor = nullptr;

    // Output: count records of `shape`.
    PqRowSelectionShape shape;
    unsigned char *records = nullptr;
};

// Queues every routed query's selection on `stream` (one block per query). 
void EnqueuePqRowSelection(const PqRowSelectionLaunch &launch, CUstream_st *stream);

void RequirePqSelectionSharedMemory(int device, bool dot, std::uint32_t subspaces,
                                    std::uint32_t routeLimit, std::uint32_t maxRows);

enum class PqGpuMissStatus : unsigned char
{
    None = 0,
    Scored = 1,
    Overflow = 2,
};

struct PqRowSelectionRef
{
    std::shared_ptr<const unsigned char> record;
    PqRowSelectionShape shape;
    std::shared_ptr<const GpuPostingResult> missResults;

    int missK = 0;
    PqGpuMissStatus missStatus = PqGpuMissStatus::None;

    bool MissScored() const
    {
        return record && missResults && missStatus == PqGpuMissStatus::Scored;
    }

    // Copy of the header (record bytes may be unaligned).
    PqRowSelectionHeader Header() const
    {
        PqRowSelectionHeader header;
        std::memcpy(&header, record.get(), sizeof(header));
        return header;
    }

    bool Selected() const
    {
        return record &&
               Header().status == static_cast<std::uint32_t>(PqRowSelectionStatus::Selected);
    }
};

inline std::uint32_t PqRowsForColdPostings(const PqRowSelectionRef &selection,
                                           const std::vector<SizeType> &cold,
                                           std::vector<std::vector<std::uint32_t>> &ssdRows)
{
    const PqRowSelectionHeader header = selection.Header();
    const unsigned char *record = selection.record.get();
    const PqRowSelectionShape &shape = selection.shape;

    std::vector<PqColdPosting> coldEntries(header.coldPostings);
    if (!coldEntries.empty())
        std::memcpy(coldEntries.data(), record + shape.ColdOffset(),
                    coldEntries.size() * sizeof(PqColdPosting));

    const unsigned char *rows = record + shape.RowOffset();

    // Sort a long list by posting id for binary search (a route's cold postings are distinct).
    const bool sorted = coldEntries.size() > kPqColdScanLimit;
    if (sorted)
        std::sort(coldEntries.begin(), coldEntries.end(),
                  [](const PqColdPosting &left, const PqColdPosting &right) {
                      return left.postingID < right.postingID;
                  });

    ssdRows.assign(cold.size(), std::vector<std::uint32_t>());

    std::uint32_t wholeReads = 0;
    for (std::size_t index = 0; index < cold.size(); ++index)
    {
        const SizeType posting = cold[index];

        const PqColdPosting *entry = nullptr;
        if (sorted)
        {
            const auto found = std::lower_bound(
                coldEntries.begin(), coldEntries.end(), posting,
                [](const PqColdPosting &left, SizeType id) { return left.postingID < id; });
            if (found != coldEntries.end() && found->postingID == posting)
                entry = &*found;
        }
        else
        {
            for (const PqColdPosting &candidate : coldEntries)
            {
                if (candidate.postingID == posting)
                {
                    entry = &candidate;
                    break;
                }
            }
        }
        
        if (entry == nullptr)
        {
            ssdRows[index].assign(1, kPqReadWholePosting);
            ++wholeReads;
            continue;
        }

        // entry->rowCount rows from the record's row array.
        ssdRows[index].resize(entry->rowCount);
        if (entry->rowCount > 0)
        {
            std::memcpy(ssdRows[index].data(), rows + std::size_t(entry->firstRow) * sizeof(std::uint32_t),
                        std::size_t(entry->rowCount) * sizeof(std::uint32_t));
        }
    }

    return wholeReads;
}

inline std::uint64_t PqRowSelectionScratchBytes(std::uint64_t queries, std::uint32_t routeLimit,
                                                double meanListRows)
{
    const double perRow = 4.0 * 8.0 + 8.0;
    const double perQuery = double(routeLimit) * (meanListRows < 1.0 ? 1.0 : meanListRows) * perRow;
    return static_cast<std::uint64_t>(double(queries) * perQuery * 1.25) + (1ULL << 20);
}

} // namespace RVECTOR
} // namespace SPTAG
