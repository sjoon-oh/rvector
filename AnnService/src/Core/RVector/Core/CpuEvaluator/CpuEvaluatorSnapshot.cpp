// CpuEvaluator: cache snapshot restore planning (row checks, groups, read tickets) and group build.
#include "src/Core/RVector/Core/CpuEvaluator/CpuEvaluatorImpl.h"

#include <limits>
#include <set>
#include <unordered_map>

namespace SPTAG
{
namespace RVECTOR
{
namespace
{

// Checks one saved row against this index's postings, heads and live translation; false with
// `reason` on the first mismatch.
bool CheckSnapshotRow(const IPostingSource &source, VectorIndex &head,
                      const CpuEvaluatorConfig &config, const ResidentRowSnapshot &row,
                      std::string &reason)
{
    const PostingSourceSnapshot &snapshot = source.Snapshot();
    const std::size_t vectorBytes = GpuVectorBytes(snapshot.valueType, snapshot.dimension);
    const std::size_t postingCount = row.postingIDs.size();

    // Shape of the saved row.
    if (row.representative.size() != vectorBytes)
        reason = "representative size differs from the index vector size";
    else if (postingCount == 0 || row.postingRows.size() != postingCount)
        reason = "posting list is empty or its row counts do not match";
    else if (row.basePostingCount == 0 || row.basePostingCount > postingCount)
        reason = "base posting count is outside the posting list";
    else if (row.seedIDs.size() != row.seedHeadIDs.size())
        reason = "seed vector and head lists differ in length";
    else if (!std::isfinite(row.radiusSquared) || row.radiusSquared < 0)
        reason = "radius is not a finite non-negative value";
    else if (std::set<SizeType>(row.postingIDs.begin(), row.postingIDs.end()).size() !=
             postingCount)
        reason = "a posting appears twice";
    if (!reason.empty())
        return false;

    // Postings: each must exist with the saved effective row count.
    for (std::size_t position = 0; position < postingCount; ++position)
    {
        const SizeType postingID = row.postingIDs[position];
        PostingSourceRecord record;
        if (source.Describe(postingID, record) != ErrorCode::Success ||
            record.postingID != postingID || record.effectiveRows == 0 ||
            record.effectiveRows != row.postingRows[position])
        {
            reason = "posting " + std::to_string(postingID) +
                     " does not exist with the saved row count";
            return false;
        }
    }

    // Seeds: each head must exist and translate to the saved seed vector ID.
    const SizeType headCount = head.GetNumSamples();
    const SizeType translateCount = config.liveTranslateCount();
    for (std::size_t seed = 0; seed < row.seedHeadIDs.size(); ++seed)
    {
        const SizeType headID = row.seedHeadIDs[seed];
        if (headID < 0 || headID >= headCount || headID >= translateCount ||
            config.liveTranslate(headID) != std::uint64_t(row.seedIDs[seed]))
        {
            reason = "seed head " + std::to_string(headID) +
                     " does not translate to the saved seed vector";
            return false;
        }
    }

    return true;
}

} // namespace

bool CpuEvaluator::PlanSnapshotRestore(const std::vector<ControlSnapshotRow> &rows,
                                       SnapshotRestoreLimits limits,
                                       std::vector<SnapshotPlanGroup> &groups,
                                       std::string &reason) const
{
    const Impl &impl = *m_impl;
    const PostingSourceSnapshot &snapshot = impl.source->Snapshot();

    // Phase 1: check every row first, so a snapshot of another index is refused as a whole.
    std::vector<std::vector<SizeType>> rowPostings;
    rowPostings.reserve(rows.size());
    for (std::size_t index = 0; index < rows.size(); ++index)
    {
        std::string why;
        if (!CheckSnapshotRow(*impl.source, *impl.head, impl.config, rows[index].row, why))
        {
            reason = "row " + std::to_string(index) + ": " + why;
            return false;
        }

        rowPostings.push_back(rows[index].row.postingIDs);
    }

    // Phase 2: ticket shape. One native read covers SearchInternalResultNum heads; fixed bytes
    // are the query copy and head list that PreflightPreparePostings adds to every ticket.
    limits.ticketPostings = std::size_t(impl.config.searchInternalResultNum);
    limits.ticketFixedBytes =
        std::uint64_t(GpuVectorBytes(snapshot.valueType, snapshot.dimension)) +
        std::uint64_t(impl.config.searchInternalResultNum) * sizeof(BasicResult);

    // Phase 3: bytes per posting from a single-posting preflight (overestimates), memoized.
    std::unordered_map<SizeType, std::uint64_t> postingBytes;
    bool preflightFailed = false;
    const auto bytesOf = [&](SizeType postingID) -> std::uint64_t {
        const auto found = postingBytes.find(postingID);
        if (found != postingBytes.end())
            return found->second;

        const PromotionPreflight single = PreflightQueryCachePostings(
            *impl.source, {postingID}, impl.config.segmentBytes,
            (std::numeric_limits<std::uint64_t>::max)());
        if (single.status != PromotionPreflightStatus::Ready)
            preflightFailed = true;

        postingBytes.emplace(postingID, single.reservedBytes);
        return single.reservedBytes;
    };

    // Phase 4: groups and tickets.
    std::vector<SnapshotPlanGroup> planned;
    if (!PackSnapshotRestoreGroups(rowPostings, bytesOf, limits, planned, reason))
        return false;
    if (preflightFailed)
    {
        reason = "a posting failed its preflight";
        return false;
    }

    groups = std::move(planned);
    return true;
}

bool CpuEvaluator::MakeSnapshotRestoreGroup(const std::vector<ControlSnapshotRow> &rows,
                                            const SnapshotPlanGroup &plan,
                                            const SearchSettings &settings,
                                            std::uint64_t ticketBytes,
                                            SnapshotRestoreGroup &group, std::string &reason)
{
    const Impl &impl = *m_impl;
    const PostingSourceSnapshot &snapshot = impl.source->Snapshot();
    const std::size_t vectorBytes = GpuVectorBytes(snapshot.valueType, snapshot.dimension);

    if (plan.rowBegin >= plan.rowEnd || plan.rowEnd > rows.size())
    {
        reason = "invalid group row range";
        return false;
    }

    SnapshotRestoreGroup built;
    built.valueType = snapshot.valueType;
    built.dimension = snapshot.dimension;
    built.sourceOwner = settings.sourceOwner;

    // Phase 1: rows with saved values; seed coordinates (head vectors) are read per group so a
    // whole snapshot's coordinates are never held at once.
    built.rows.reserve(plan.rowEnd - plan.rowBegin);
    for (std::size_t index = plan.rowBegin; index < plan.rowEnd; ++index)
    {
        const ControlSnapshotRow &saved = rows[index];
        SnapshotRestoreRowInput input;
        input.representative = saved.row.representative;
        input.radiusSquared = saved.row.radiusSquared;
        input.basePostingCount = saved.row.basePostingCount;
        input.postingIDs = saved.row.postingIDs;
        input.postingRows = saved.row.postingRows;

        auto seeds = std::make_shared<SeedData>();
        seeds->valueType = snapshot.valueType;
        seeds->dimension = snapshot.dimension;
        seeds->seedIDs = saved.row.seedIDs;
        seeds->seedHeadIDs = saved.row.seedHeadIDs;

        auto coordinates = std::make_shared<SeedCoordinates>();
        coordinates->reserve(saved.row.seedHeadIDs.size() * vectorBytes);
        for (const auto headID : saved.row.seedHeadIDs)
        {
            const auto *vector =
                static_cast<const unsigned char *>(impl.head->GetSample(headID));
            coordinates->insert(coordinates->end(), vector, vector + vectorBytes);
        }

        input.seeds = std::move(seeds);
        input.seedCoordinates = std::move(coordinates);
        built.rows.push_back(std::move(input));
    }

    // Phase 2: query owner; preparation never scores it, so the first representative serves all.
    auto query = std::make_shared<QueryBlock>();
    query->valueType = snapshot.valueType;
    query->dimension = snapshot.dimension;
    query->count = 1;
    query->values = built.rows.front().representative;

    auto rowQuery = std::make_shared<ServiceRowQuery>();
    rowQuery->settings = settings;
    rowQuery->query = std::move(query);
    built.rowQuery = std::move(rowQuery);

    // Phase 3: tickets. Search data covers exactly the ticket's postings (whole ranges); heads are
    // those postings at distance 0 (disables the MaxDistRatio cut), padded with -1 to
    // SearchInternalResultNum entries, the minimum the native search needs.
    const std::size_t headEntries = std::size_t(impl.config.searchInternalResultNum);
    try
    {
        for (const auto &planned : plan.tickets)
        {
            PostingRowRangeList coverage;
            std::vector<BasicResult> heads;
            heads.reserve(headEntries);
            for (const auto postingID : planned.postingIDs)
            {
                PostingSourceRecord record;
                if (impl.source->Describe(postingID, record) != ErrorCode::Success)
                {
                    reason = "posting " + std::to_string(postingID) + " cannot be described";
                    return false;
                }

                coverage.ranges.push_back(
                    {postingID, 0, record.effectiveRows, record.effectiveRows});
                heads.emplace_back(postingID, 0.0f);
            }

            heads.resize((std::max)(headEntries, heads.size()), BasicResult(-1, MaxDist));

            SnapshotReadTicket ticket;
            ticket.postingIDs = planned.postingIDs;
            ticket.searchData = MakePostingSearchData(
                settings.sourceOwner, coverage, std::move(heads), {}, {}, {},
                snapshot.valueType, snapshot.dimension, impl.config.maxRanges);

            // The Service's preflight of this ticket must pass the ticket byte limit.
            DemandPreparationTicket probe;
            probe.rowQuery = built.rowQuery;
            probe.searchData = ticket.searchData;
            probe.wantedPostings = ticket.postingIDs;
            const PromotionPreflight preflight = PreflightPreparePostings(probe, ticketBytes);
            if (preflight.status != PromotionPreflightStatus::Ready ||
                preflight.reservedBytes > ticketBytes)
            {
                reason = "a read ticket of " + std::to_string(ticket.postingIDs.size()) +
                         " postings failed the preparation preflight";
                return false;
            }

            ticket.reservedBytes = preflight.reservedBytes;
            built.tickets.push_back(std::move(ticket));
        }
    }
    catch (const std::exception &error)
    {
        // MakePostingSearchData refuses coverage above maxRanges.
        reason = std::string("read ticket: ") + error.what();
        return false;
    }

    group = std::move(built);
    return true;
}

} // namespace RVECTOR
} // namespace SPTAG
