// CPU side of the QueryCache: routes a query from the GPU router's head list, plans its
// postings, and starts native SPANN posting searches (misses) and Demand Push preparations.
// The stepwise search task is in CpuEvaluator/CpuEvaluation.cpp.
#include "src/Core/RVector/Core/CpuEvaluator/CpuEvaluatorImpl.h"
#include "inc/Core/Common/QueryResultSet.h"
#include "inc/Core/RVector/HeadMatrix/HeadMatrixRouter.h"

namespace SPTAG::RVECTOR
{
// Checks that heads, source, translation and policy agree and segmentBytes holds one decoded
// row (throws std::runtime_error otherwise).
CpuEvaluator::Impl::Impl(CpuEvaluatorConfig options, std::shared_ptr<VectorIndex> heads,
                                   std::shared_ptr<const IPostingSource> postings)
    : config(std::move(options)), head(std::move(heads)), source(std::move(postings))
{
    // Native searches run only as stepwise tasks, so an async continuation is required.
    // The source is null-checked before its snapshot is read (short-circuit order).
    Require(source && head && config.nativeAsyncContinuation &&
                MakeGpuNumericContract(source->Snapshot().valueType,
                                       source->Snapshot().dimension)
                    .supported,
            "QueryCache CPU requires an owned native asynchronous continuation");

    // Routing translates head IDs through the live table; both functions must exist.
    Require(bool(config.liveTranslate) && bool(config.liveTranslateCount),
            "QueryCache CPU requires the live head translation");
    Require(head->GetVectorValueType() == source->Snapshot().valueType &&
                head->GetFeatureDim() == source->Snapshot().dimension &&
                head->GetNumSamples() <= source->Snapshot().postingCount &&
                GpuMetricSupported(head->GetDistCalcMethod()) && config.headCapacity > 0 &&
                config.headCapacity <= 4096 && config.searchInternalResultNum > 0 &&
                config.searchInternalResultNum <= config.headCapacity && std::isfinite(config.maxDistRatio) &&
                config.maxDistRatio >= 0,
            "QueryCache native head/source/policy mismatch");

    // A row cut keeps fewer heads than the route selects postings from (0 = no cut).
    Require(config.rowHeadLimit >= 0 && config.rowHeadLimit < config.searchInternalResultNum,
            "QueryCache row head limit must be 0 or below SearchInternalResultNum");

    Require(config.cpuWorkers == 4 || config.cpuWorkers == 8 || config.cpuWorkers == 16,
            "QueryCache CPU worker profiles are 4, 8 and 16");

    // Every posting search data and scan scope is bounded by this many coverage ranges.
    Require(config.maxRanges > 0, "QueryCache CPU requires a positive coverage range limit");

    // One counter shard per CPU worker plus one for the other threads that count.
    shardCount = static_cast<std::size_t>(config.cpuWorkers) + 1;
    shards = std::make_unique<CounterShard[]>(shardCount);

    // At start-up the live translation covers exactly the loaded heads.
    const SizeType translateCount = config.liveTranslateCount();
    Require(translateCount == head->GetNumSamples(),
            "QueryCache head translation does not match the head index");

    // Entries are original VIDs below the vector count; MaxSize and UINT64_MAX mark invalid.
    for (SizeType id = 0; id < translateCount; ++id)
    {
        const std::uint64_t vid = config.liveTranslate(id);
        Require(vid == static_cast<std::uint64_t>(MaxSize) || vid == (std::numeric_limits<std::uint64_t>::max)() ||
                    vid < static_cast<std::uint64_t>(source->Snapshot().vectorCount),
                "QueryCache head translation contains an invalid original VID");
    }

    // Reject a segment size that cannot hold one decoded row now, not at every preparation.
    std::uint64_t segmentRows = 0;
    Success(SegmentRowCapacity(source->Snapshot().valueType, source->Snapshot().dimension,
                               config.segmentBytes, segmentRows),
            "QueryCache posting segment layout invalid");

    SPTAGLIB_LOG(Helper::LogLevel::LL_Info,
                 "QueryCache CPU native continuation ready: workers=%d "
                 "posting_io=native_batch_aio distance=native_simd separate_cpu_reader=0\n",
                 config.cpuWorkers);
}

// Validates the query block and settings; returns row `rowIndex` of the row-major block.
const unsigned char *CpuEvaluator::Impl::QueryRow(const QueryBlock &queries, int rowIndex,
                                                  const SearchSettings &settings) const
{
    Require(rowIndex >= 0 && rowIndex < queries.count &&
                queries.dimension == source->Snapshot().dimension &&
                queries.valueType == source->Snapshot().valueType,
            "QueryCache native CPU request shape mismatch");

    std::uint64_t valueBytes = 0;
    const std::size_t rowBytes = GpuVectorBytes(queries.valueType, queries.dimension);
    Require(settings.k > 0 && settings.k <= 4096 && settings.headCapacity == config.headCapacity &&
                settings.k <= settings.headCapacity &&
                CheckedPostingMultiply(queries.count, rowBytes, valueBytes) &&
                valueBytes == queries.values.size(),
            "QueryCache native CPU request bounds are invalid");

    return queries.values.data() + std::size_t(rowIndex) * rowBytes;
}

CpuEvaluator::CpuEvaluator(CpuEvaluatorConfig config, std::shared_ptr<VectorIndex> head,
                                               std::shared_ptr<const IPostingSource> source,
                                               std::shared_ptr<IHeadMatrixRouter> router, int probe)
    : m_impl(std::make_shared<Impl>(std::move(config), std::move(head), std::move(source))),
      m_router(std::move(router)), m_probe(probe)
{
    // Every route comes from the GPU head router; these checks guard direct constructions.
    if (!m_router)
        throw std::invalid_argument("QueryCache CPU evaluator requires the GPU head matrix router");
    if (m_probe < 1)
        throw std::invalid_argument("QueryCache CPU evaluator requires headRouteProbeCount >= 1");
}

CpuEvaluator::~CpuEvaluator() = default;

// Coverage half of the preparation preflight: every wanted CID must be covered whole and match
// its source descriptor. InvalidSource for owner/data/coverage/descriptor faults, InvalidShape
// for a partial CID or any exception. Never throws.
PromotionPreflightStatus CpuEvaluator::Impl::PreparationCoverageStatus(
    const DemandPreparationTicket &ticket) const noexcept
{
    try
    {
        Require(ticket.rowQuery && ticket.rowQuery->query,
                "QueryCache native CPU request shape mismatch");
        const ServiceRowQuery &rowQuery = *ticket.rowQuery;
        QueryRow(*rowQuery.query, 0, rowQuery.settings);

        const std::shared_ptr<const PostingSearchData> &searchData = ticket.searchData;
        if (!rowQuery.settings.sourceOwner || !searchData ||
            !QueryCacheCoverageIsNormalized(searchData->requiredCoverage, config.maxRanges))
            return PromotionPreflightStatus::InvalidSource;

        // A prepared posting must be a complete extent; appearing in the route is not enough.
        const std::vector<PostingRowRange> &ranges = searchData->requiredCoverage.ranges;
        for (const auto cid : ticket.wantedPostings)
        {
            const auto found = std::lower_bound(
                ranges.begin(), ranges.end(), cid,
                [](const PostingRowRange &range, SizeType id) { return range.postingID < id; });
            if (found == ranges.end() || found->postingID != cid || found->beginRow != 0 ||
                found->endRow != found->effectiveRows)
                return PromotionPreflightStatus::InvalidShape;

            PostingSourceRecord record;
            if (source->Describe(cid, record) != ErrorCode::Success || record.postingID != cid ||
                record.effectiveRows != found->effectiveRows)
                return PromotionPreflightStatus::InvalidSource;
        }

        return PromotionPreflightStatus::Ready;
    }
    catch (...)
    {
        return PromotionPreflightStatus::InvalidShape;
    }
}

// Full preparation preflight: the coverage half, then the byte half (postings plus the owned
// query and head copies, against `limit`). Run once per ticket to size the budget grant.
// Never throws; a denial is the returned status.
PromotionPreflight CpuEvaluator::PreflightPreparePostings(const DemandPreparationTicket &ticket,
                                                          std::uint64_t limit) noexcept
{
    PromotionPreflight denied;
    denied.status = m_impl->PreparationCoverageStatus(ticket);
    if (denied.status != PromotionPreflightStatus::Ready)
        return denied;

    try
    {
        auto result = PreflightQueryCachePostings(*m_impl->source, ticket.wantedPostings,
                                                  m_impl->config.segmentBytes, limit);
        if (result.status != PromotionPreflightStatus::Ready)
            return result;

        // The task owns a query copy and the head list: charge them before it is accepted.
        std::uint64_t queryBytes = 0, headBytes = 0, extra = 0;
        if (!CheckedPostingMultiply(m_impl->source->Snapshot().dimension,
                                    GetValueTypeSize(m_impl->source->Snapshot().valueType),
                                    queryBytes) ||
            !CheckedPostingMultiply(ticket.searchData->rawHeads.size(), sizeof(BasicResult),
                                    headBytes) ||
            !CheckedPostingAdd(queryBytes, headBytes, extra) ||
            !CheckedPostingAdd(result.persistentBytes, extra, result.persistentBytes) ||
            !CheckedPostingAdd(result.reservedBytes, extra, result.reservedBytes))
            result.status = PromotionPreflightStatus::Overflow;
        else if (result.reservedBytes > limit)
            result.status = PromotionPreflightStatus::TooLarge;
        return result;
    }
    catch (...)
    {
        denied.status = PromotionPreflightStatus::InvalidShape;
        return denied;
    }
}

// Starts a detached posting preparation that owns copies of the query and raw heads.
// The coverage half of the preflight runs here (denial throws std::runtime_error); the byte
// half runs once in the task's first step, where a denial fails the task.
std::unique_ptr<CpuSearchTask> CpuEvaluator::BeginPreparePostings(
    const DemandPreparationTicket &ticket, std::uint64_t limit, PostingPreparationResult &output)
{
    Require(m_impl->PreparationCoverageStatus(ticket) == PromotionPreflightStatus::Ready,
            "Demand Push native preparation preflight denied");

    // The coverage check proved the ticket carries its query and search data.
    const ServiceRowQuery &rowQuery = *ticket.rowQuery;
    const unsigned char *query = m_impl->QueryRow(*rowQuery.query, 0, rowQuery.settings);
    const PostingSourceSnapshot &snapshot = m_impl->source->Snapshot();
    const std::size_t vectorBytes = std::size_t(snapshot.dimension) * GetValueTypeSize(snapshot.valueType);

    PostingPreparationConfig config;
    config.source = m_impl->source;
    config.sourceOwner = rowQuery.settings.sourceOwner;

    // Copy the query: native async I/O borrows only task-owned data.
    config.query.assign(query, query + vectorBytes);
    config.rawHeads = ticket.searchData->rawHeads;
    config.postingIDs = ticket.wantedPostings;
    config.segmentBytes = m_impl->config.segmentBytes;
    config.byteLimit = limit;

    // The ticket's byte owners follow the decoded buffers through upload/quarantine.
    config.backingOwner = ticket.backingOwner;
    config.workingOwner = ticket.workingOwner;
    config.nativeAsyncContinuation = m_impl->config.nativeAsyncContinuation;

    return BeginQueryCachePostingPreparation(std::move(config), output);
}

int CpuEvaluator::RouteCapacity(const SearchSettings &settings) const
{
    return (std::max)(settings.k, m_impl->config.searchInternalResultNum);
}

// One synchronous GPU-router call for one row, made by a CPU worker.
std::shared_ptr<const PostingSearchData> CpuEvaluator::RouteOneRow(const QueryBlock &queries,
                                                                   int rowIndex,
                                                                   const SearchSettings &settings)
{
    if (rowIndex < 0 || rowIndex >= queries.count)
        throw std::runtime_error("QueryCache matrix route row is out of range");

    const int capacity = RouteCapacity(settings);
    std::vector<BasicResult> heads(static_cast<std::size_t>(capacity));

    // Row `rowIndex` of the [count, dimension] query matrix.
    const unsigned char *query =
        queries.values.data() +
        std::size_t(rowIndex) * GpuVectorBytes(queries.valueType, queries.dimension);
    m_router->RouteBatch(query, 1, std::size_t(queries.dimension), capacity, m_probe, heads.data());

    // The rest is the same preparation as for a packet row.
    return PreparePostingSearch(queries, rowIndex, settings, heads.data(), capacity);
}

// One router call for all rows of a batch that skipped the GPU lookup; marks every row routed.
std::shared_ptr<const GpuRoutePacket> CpuEvaluator::RouteBatch(const QueryBlock &queries,
                                                               const SearchSettings &settings)
{
    if (queries.count <= 0)
        throw std::runtime_error("QueryCache batch route has no queries");

    const int count = queries.count;
    const int capacity = RouteCapacity(settings);
    auto packet = std::make_shared<GpuRoutePacket>();
    packet->count = count;
    packet->capacity = capacity;

    // Heads are laid out [count, capacity], one row after another.
    packet->heads.resize(std::size_t(count) * std::size_t(capacity));
    m_router->RouteBatch(queries.values.data(), count, std::size_t(queries.dimension), capacity,
                         m_probe, packet->heads.data());

    packet->routed.assign(std::size_t(count), 1);
    packet->status = ErrorCode::Success;
    return std::shared_ptr<const GpuRoutePacket>(std::move(packet));
}

// Posting search data of a query row from a GPU-router head list (native order); no head search
// here. Throws std::runtime_error for invalid input or a list that is not exactly RouteCapacity
// entries; only accepted lists are counted.
std::shared_ptr<const PostingSearchData> CpuEvaluator::PreparePostingSearch(
    const QueryBlock &queries, int rowIndex, const SearchSettings &settings,
    const BasicResult *heads, int count)
{
    // Validate the query row and settings only.
    (void)m_impl->QueryRow(queries, rowIndex, settings);
    Require(heads && count == RouteCapacity(settings),
            "QueryCache supplied head list has the wrong capacity");
    m_impl->LocalShard().routeFromHeadsCount.fetch_add(1, std::memory_order_relaxed);

    // The evaluator generation: head index, posting source and policy (translation read live).
    const Impl &impl = *m_impl;
    const PostingSourceSnapshot &snapshot = impl.source->Snapshot();
    const int capacity = count;

    PostingRowRangeList requiredCoverage;
    std::vector<SizeType> seedIDs;
    std::vector<SizeType> seedHeadIDs;
    std::vector<unsigned char> seedVectors;
    PostingTargets plan;

    PostingTargetParameters policy;
    policy.headCount = impl.head->GetNumSamples();
    policy.searchInternalResultNum = impl.config.searchInternalResultNum;

    // The live translation is bounded by the head count at routing time.
    policy.translateCount = impl.config.liveTranslateCount();
    policy.maxDistRatio = impl.config.maxDistRatio;

    // Select postings like the native search: callbacks test for rows and translate head IDs to
    // original VIDs. The plan is local; the native search selects again from the raw heads.
    Success(SelectPostingsFromHeads(
                heads, capacity, policy,
                [&](SizeType cid) {
                    PostingSourceRecord record;
                    Success(impl.source->Describe(cid, record), "QueryCache source Describe failed");
                    return record.effectiveRows > 0;
                },
                [&](SizeType id) { return impl.config.liveTranslate(id); }, plan),
            "QueryCache native head plan failed");

    // One whole-posting range per selected CID, in effective original rows (no padding).
    for (const auto cid : plan.postingIDs)
    {
        PostingSourceRecord record;
        Success(impl.source->Describe(cid, record), "QueryCache source range failed");
        requiredCoverage.ranges.push_back({cid, 0, record.effectiveRows, record.effectiveRows});
    }

    // Row part: a cached row keeps only the postings and seeds of its rowHeads nearest heads.
    // Heads are nearest first and plan.postingIDs keeps that order (one entry per head with a
    // posting), so the row postings are a prefix: walk the first rowHeads heads, count matches.
    const int rowHeads = impl.config.rowHeadLimit;
    const bool rowCut = rowHeads > 0;
    PostingRowRangeList rowCoverage;
    if (rowCut)
    {
        std::size_t rowPostingCount = 0;
        const int walked = (std::min)(rowHeads, capacity);
        for (int position = 0; position < walked; ++position)
        {
            if (rowPostingCount < plan.postingIDs.size() &&
                plan.postingIDs[rowPostingCount] == heads[position].VID)
                ++rowPostingCount;
        }

        rowCoverage.ranges.assign(requiredCoverage.ranges.begin(),
                                  requiredCoverage.ranges.begin() + rowPostingCount);
    }

    // Translate seeds to original VIDs; keep their head IDs (router arena key) and coordinates.
    // Invalid/padding seeds add no vector. Row seeds (positions < rowHeads) come first.
    std::size_t rowSeedCount = 0;
    for (int position = 0; position < capacity; ++position)
    {
        const SizeType original = plan.seedResults[position].VID;
        if (original < 0 || original == MaxSize)
            continue;

        Require(heads[position].VID >= 0, "QueryCache translated seed has no head sample");
        const auto *vector =
            static_cast<const unsigned char *>(impl.head->GetSample(heads[position].VID));
        seedIDs.push_back(original);
        seedHeadIDs.push_back(heads[position].VID);
        seedVectors.insert(seedVectors.end(), vector,
                           vector + GpuVectorBytes(snapshot.valueType, snapshot.dimension));

        if (rowCut && position < rowHeads)
            ++rowSeedCount;
    }

    // Publish once before handing off; raw heads stay untranslated for the native search.
    // Without a cut the row uses the whole route.
    return MakePostingSearchData(settings.sourceOwner, requiredCoverage,
                                 std::vector<BasicResult>(heads, heads + capacity),
                                 std::move(seedIDs), std::move(seedHeadIDs),
                                 std::move(seedVectors), snapshot.valueType, snapshot.dimension,
                                 impl.config.maxRanges, rowCut ? &rowCoverage : nullptr,
                                 rowSeedCount);
}

// Creates row `rowIndex`'s stepwise task (the caller advances it until Done); it borrows the
// batch and shares the row's immutable search data.
std::unique_ptr<CpuSearchTask> CpuEvaluator::BeginEvaluate(service_detail::ServiceBatch &batch,
                                                           int rowIndex)
{
    return std::make_unique<Impl::EvaluationTask>(m_impl, batch, rowIndex);
}

// Makes subsequent preparations fail.
void CpuEvaluator::StopIO()
{
    m_impl->stopped.store(true, std::memory_order_release);
}

// Sum of one counter over all shards (each add went to exactly one shard).
std::uint64_t CpuEvaluator::Impl::Total(
    std::atomic<std::uint64_t> CounterShard::*counter) const noexcept
{
    std::uint64_t total = 0;
    for (std::size_t index = 0; index < shardCount; ++index)
        total += (shards[index].*counter).load(std::memory_order_relaxed);
    return total;
}

// Sum of bin `bin` of one histogram over all shards.
std::uint64_t CpuEvaluator::Impl::TotalBin(
    std::array<std::atomic<std::uint64_t>, 5> CounterShard::*histogram,
    std::size_t bin) const noexcept
{
    std::uint64_t total = 0;
    for (std::size_t index = 0; index < shardCount; ++index)
        total += (shards[index].*histogram)[bin].load(std::memory_order_relaxed);
    return total;
}

// Derived keys (EvaluatorDerivedKeys.def order): the selective-read switch, then three
// read-budget histograms.
void CpuEvaluator::Impl::WriteDerivedDiagnosticKeys(std::ostream &output) const
{
    output << " cold_read_enabled=" << (config.gpuColdRows ? 1 : 0);

    // Five bin counts a/b/c/d/e summed over shards (bin edges in CpuEvaluation.cpp).
    const auto bins = [this](std::array<std::atomic<std::uint64_t>, 5> CounterShard::*histogram) {
        std::ostringstream text;
        for (std::size_t bin = 0; bin < 5; ++bin)
            text << (bin == 0 ? "" : "/") << TotalBin(histogram, bin);
        return text.str();
    };

    output << " cold_read_cold_share_bins=" << bins(&CounterShard::coldReadColdShareBins)
           << " cold_read_near_cold_bins=" << bins(&CounterShard::coldReadNearColdBins)
           << " cold_read_row_budget_bins=" << bins(&CounterShard::coldReadRowBudgetBins);
}

// Evaluator counters as key=value text (EvaluatorCounters.def order, then derived keys).
// It must start with a key: the runtime adds the separator blank.
std::string CpuEvaluator::Diagnostics() const
{
    std::ostringstream output;

    // Counters printed as the sums of their shards, in list order.
#define QUERY_CACHE_EVALUATOR_COUNTER(field, key, unit, summary, description)                     \
    output << " " key "=" << m_impl->Total(&Impl::CounterShard::field);
#include "inc/Core/RVector/Core/Observation/EvaluatorCounters.def"
#undef QUERY_CACHE_EVALUATOR_COUNTER

    m_impl->WriteDerivedDiagnosticKeys(output);

    // Every token starts with a blank; drop the first one so the text starts with a key.
    std::string text = output.str();
    if (!text.empty() && text.front() == ' ')
        text.erase(0, 1);
    return text;
}

} // namespace SPTAG::RVECTOR
