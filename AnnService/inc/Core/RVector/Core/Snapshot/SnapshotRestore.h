// Types exchanged when a cache is exported to or restored from a snapshot, and restore planning.
// A restore holds the runtime's search gate. Saved rows are cut, in file order, into groups of one
// residency transaction each: its tickets read from SSD the postings no earlier group used (Demand
// Push preparation), earlier ones are reused from the GPU, then the rows publish with saved values.
// File order is kept throughout, so the restored LRU order equals the saved one.
#pragma once

#include "inc/Core/RVector/Core/Residency.h"
#include "inc/Core/RVector/Core/RouteData.h"
#include "inc/Core/RVector/Core/ServiceRowQuery.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace SPTAG
{
namespace RVECTOR
{

// One exported row (Control::ExportSnapshotRows): the residency values of one generation.
struct ControlSnapshotRow
{
    ResidentRowSnapshot row;
};

// Restore plan limits, filled by the runtime from its configuration and restore budget.
struct SnapshotRestoreLimits
{
    // Rows per group: max(publishRows, snapshotRestoreGroupRows), as the memory plan reserves.
    std::size_t groupRows = 0;
    
    // Restore host budget per group; tickets stay charged until the group uploads.
    std::uint64_t groupBytes = 0;
    std::uint64_t ticketBytes = 0;
    std::size_t ticketPostings = 0;

    // Bytes every ticket reserves besides its postings (preflight base, query copy, head list).
    std::uint64_t ticketFixedBytes = 0;
};

// One planned ticket; reservedBytes includes the fixed part, as the Service preflight charges.
struct SnapshotPlanTicket
{
    std::vector<SizeType> postingIDs;
    std::uint64_t reservedBytes = 0;
};

// One planned group: saved rows [rowBegin, rowEnd) and the tickets of the postings it uses first.
struct SnapshotPlanGroup
{
    std::size_t rowBegin = 0;
    std::size_t rowEnd = 0;
    std::vector<SnapshotPlanTicket> tickets;
    std::uint64_t reservedBytes = 0;
};

// Cuts the rows (file order) into groups and packs each group's first-used postings into tickets;
// postingBytes(id) is one posting's reservation. Groups and tickets close before exceeding a
// limit. False with `reason` (groups unchanged) when a limit is zero, a posting does not fit an
// empty ticket, or one row's new postings alone exceed groupBytes.
bool PackSnapshotRestoreGroups(const std::vector<std::vector<SizeType>> &rowPostings,
                               const std::function<std::uint64_t(SizeType)> &postingBytes,
                               const SnapshotRestoreLimits &limits,
                               std::vector<SnapshotPlanGroup> &groups, std::string &reason);

// One saved row to publish: snapshot values plus seeds re-read from the head index.
struct SnapshotRestoreRowInput
{
    std::vector<unsigned char> representative;
    float radiusSquared = 0;
    std::size_t basePostingCount = 0;

    // Postings in row order (base part first) with their effective row counts.
    std::vector<SizeType> postingIDs;
    std::vector<std::uint64_t> postingRows;

    std::shared_ptr<const SeedData> seeds;
    std::shared_ptr<const SeedCoordinates> seedCoordinates;
};

// One read ticket; its search data lists exactly these postings at distance 0, padded with -1
// to SearchInternalResultNum entries (switches off the MaxDistRatio cut).
struct SnapshotReadTicket
{
    std::vector<SizeType> postingIDs;
    std::shared_ptr<const PostingSearchData> searchData;
    std::uint64_t reservedBytes = 0;
};

// One restore group (Control::RestoreSnapshotGroup): rows in file order and the read tickets.
struct SnapshotRestoreGroup
{
    VectorValueType valueType = VectorValueType::Undefined;
    int dimension = 0;
    
    // Pins the posting source while the group's data lives.
    std::shared_ptr<const void> sourceOwner;
    
    // Shape-only query of every ticket (never scored): the group's first representative.
    std::shared_ptr<const ServiceRowQuery> rowQuery;

    std::vector<SnapshotRestoreRowInput> rows;
    std::vector<SnapshotReadTicket> tickets;
};

// What one restored group did (Control::RestoreSnapshotGroup).
struct SnapshotGroupReport
{
    std::size_t rows = 0;
    std::size_t published = 0;
    std::size_t tickets = 0;
    std::uint64_t preparedBytes = 0;
};

// Result of RVectorRuntime::ImportQueryCacheSnapshot.
struct SnapshotImportReport
{
    // Rows in the snapshot and rows published (all or none; 0 after a rollback).
    std::uint64_t rows = 0;
    std::uint64_t published = 0;
    
    // Refused before anything was published (cache unchanged).
    bool refused = false;
    
    // A started restore failed and was rolled back (cache empty).
    bool rolledBack = false;

    // Plan and work of the restore.
    std::uint64_t groups = 0;
    std::uint64_t tickets = 0;
    std::uint64_t preparedBytes = 0;

    // Restore host budget in force (bytes) and whether it was automatic.
    std::uint64_t hostBudgetBytes = 0;
    bool hostBudgetAutomatic = false;

    // Searches that arrived during the restore and waited for it.
    std::uint64_t searchesWaited = 0;

    double planSeconds = 0;
    double seconds = 0;

    // First refusal or failure reason (empty on success).
    std::string reason;
};

} // namespace RVECTOR
} // namespace SPTAG
