// CpuEvaluator::Impl::EvaluationTask: the stepwise native search task of one row.
#include "src/Core/RVector/Core/CpuEvaluator/CpuEvaluatorImpl.h"

namespace SPTAG::RVECTOR
{

namespace
{

// Bins of the read-budget diagnostics (five bins each).

// Cold share of near rows in 1/1000: 0 / (0, 10 %] / (10, 25 %] / (25, 50 %] / (50, 100 %].
std::size_t ColdShareBin(std::uint32_t permille)
{
    if (permille == 0)
        return 0;
    if (permille <= 100)
        return 1;
    if (permille <= 250)
        return 2;
    if (permille <= 500)
        return 3;
    return 4;
}

// Cold postings among the near postings: 0 / 1 / 2 / 3-4 / 5 or more.
std::size_t NearColdBin(std::uint32_t nearColdPostings)
{
    if (nearColdPostings <= 2)
        return nearColdPostings;
    if (nearColdPostings <= 4)
        return 3;
    return 4;
}

// R_eff of an evaluation that read: <= 16 / 17-32 / 33-64 / 65-127 / 128 or more.
std::size_t RowBudgetBin(std::uint64_t rowBudget)
{
    if (rowBudget <= 16)
        return 0;
    if (rowBudget <= 32)
        return 1;
    if (rowBudget <= 64)
        return 2;
    if (rowBudget < 128)
        return 3;
    return 4;
}

} // namespace

// Binds the task to its row (bounds-checked) and takes the row's GPU PQ selection record.
CpuEvaluator::Impl::EvaluationTask::EvaluationTask(std::shared_ptr<Impl> owner,
                                                   service_detail::ServiceBatch &evaluatedBatch,
                                                   int evaluatedRow)
    : m_impl(std::move(owner)), batch(evaluatedBatch),
      row(batch.rows.at(std::size_t(evaluatedRow))), rowIndex(evaluatedRow),
      pqSelection(PacketPqSelection(row.deviceRoutePacket, row.deviceRouteIndex))
{
}

// The record's covered postings as the miss's GPU-scored coverage, sorted by posting ID.
// Only whole required postings fully held by the copy count; others stay in the CPU scan
// (the canonical merge keeps one entry per VID).
PostingRowRangeList CpuEvaluator::Impl::EvaluationTask::RecordCoverage()
{
    const PqRowSelectionHeader header = pqSelection.Header();
    std::vector<PqCoveredPosting> covered(header.coveredPostings);
    if (!covered.empty())
    {
        std::memcpy(covered.data(), pqSelection.record.get() + pqSelection.shape.CoveredOffset(),
                    covered.size() * sizeof(PqCoveredPosting));
    }

    PostingRowRangeList plan;
    std::uint64_t rejected = 0;
    const std::vector<PostingRowRange> &required = row.searchData->requiredCoverage.ranges;
    for (const auto &copy : covered)
    {
        const auto found = std::lower_bound(required.begin(), required.end(), copy.postingID,
                                            [](const PostingRowRange &value, SizeType cid) { return value.postingID < cid; });
        const bool whole = found != required.end() && found->postingID == copy.postingID && found->beginRow == 0 &&
                           found->endRow == found->effectiveRows;

        // Only a whole copy counts (search-only postings never grow).
        const bool shapeOk =
            whole && copy.coveredRows > 0 && copy.coveredRows == found->effectiveRows;
        if (!shapeOk)
        {
            ++rejected;
            continue;
        }

        plan.ranges.push_back({copy.postingID, 0, copy.coveredRows, found->effectiveRows});
    }

    CounterShard &counters = m_impl->LocalShard();
    counters.recordCoveragePostings.fetch_add(plan.ranges.size(), std::memory_order_relaxed);
    counters.recordCoverageRejected.fetch_add(rejected, std::memory_order_relaxed);

    std::sort(plan.ranges.begin(), plan.ranges.end(),
              [](const PostingRowRange &left, const PostingRowRange &right) {
                  return left.postingID < right.postingID;
              });

    return plan;
}

// First step: builds the scan scope, installs the observer callbacks and returns the native
// continuation as a child task for ChildTask to drive.
std::unique_ptr<CpuSearchTask> CpuEvaluator::Impl::EvaluationTask::Start()
{
    const SearchSettings &settings = batch.settings;
    Require(batch.queries != nullptr, "QueryCache native CPU request shape mismatch");

    // Borrowed from the batch's query block; the batch outlives the native child.
    const unsigned char *query = m_impl->QueryRow(*batch.queries, rowIndex, settings);

    // The native continuation relies on the raw head count, unchecked until here.
    const PostingSearchData *searchData = row.searchData.get();
    Require(!m_impl->stopped.load(std::memory_order_acquire) && searchData &&
                searchData->rawHeads.size() ==
                    static_cast<std::size_t>(
                        (std::max)(settings.k, m_impl->config.searchInternalResultNum)),
            "QueryCache native CPU continuation route shape mismatch");

    // Postings the GPU already scored for this miss leave the CPU scan; their GPU results are
    // merged later. A miss without a scored record reads its whole scope.
    PostingRowRangeList missCoverage;
    if (pqSelection.MissScored())
    {
        missCoverage = RecordCoverage();
        row.cpuResult.gpuMissCoverage = !missCoverage.ranges.empty();
    }

    // Only the miss-coverage subtraction needs its own scan storage.
    const PostingRowRangeList *excluded = missCoverage.ranges.empty() ? nullptr : &missCoverage;
    if (excluded &&
        SubtractPostingCoverage(searchData->requiredCoverage, *excluded, m_impl->config.maxRanges,
                                ownedScan) != TransitionContractError::Success)
    {
        // GPU coverage does not fit the posting: scan the whole route. The canonical merge
        // collapses the overlap, so the result is never worse than native.
        m_impl->LocalShard().staleCoverageFallbacks.fetch_add(1, std::memory_order_relaxed);
        excluded = nullptr;
        ownedScan = {};
    }

    scan = excluded ? &ownedScan : &searchData->requiredCoverage;

    if (excluded)
    {
        // Row exclusion runs before the native deduper.
        // allowPosting: keep a CID only if some scan range still contains it.
        observer.allowPosting = [this](SizeType cid) {
            const auto first =
                std::lower_bound(scan->ranges.begin(), scan->ranges.end(), cid,
                                 [](const PostingRowRange &range, SizeType id) { return range.postingID < id; });
            return first != scan->ranges.end() && first->postingID == cid;
        };

        // allowRow: keep a source row only inside a remaining [beginRow, endRow) of its CID.
        observer.allowRow = [this](SizeType cid, std::uint64_t sourceRow) {
            auto first =
                std::lower_bound(scan->ranges.begin(), scan->ranges.end(), cid,
                                 [](const PostingRowRange &range, SizeType id) { return range.postingID < id; });

            // A CID can have several uncovered intervals.
            while (first != scan->ranges.end() && first->postingID == cid)
            {
                if (first->beginRow <= sourceRow && sourceRow < first->endRow)
                    return true;
                ++first;
            }

            return false;
        };
    }

    // postingRead: once per whole posting read (partial reads: FinishColdSelection).
    observer.postingRead = [this](SizeType, const void *, std::size_t bytes) {
        row.cpuResult.logicalReadBytes += bytes;
        ++row.cpuResult.readPipelineOperations;
    };

    // Selective cold reads use the rows of the GPU PQ selection record; without a usable
    // record every cold posting is read whole (counted).
    if (m_impl->config.gpuColdRows)
    {
        if (!pqSelection.Selected())
        {
            m_impl->LocalShard().coldReadGpuMissing.fetch_add(1, std::memory_order_relaxed);
        }
        else
        {
            cold.installed = true;
            observer.selectColdRows = [this](const std::vector<SizeType> &coldPostings,
                                             NativeRowSelection &selection) {
                const std::chrono::steady_clock::time_point begin = std::chrono::steady_clock::now();

                // Postings the record does not list as cold are read whole.
                const std::uint32_t mismatched =
                    PqRowsForColdPostings(pqSelection, coldPostings, selection.ssdRows);
                m_impl->LocalShard().coldReadGpuMismatchWhole.fetch_add(mismatched,
                                                                        std::memory_order_relaxed);

                // Copied here so an evaluation whose hook never fires keeps zero counters.
                cold.header = pqSelection.Header();

                const std::chrono::nanoseconds spent =
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - begin);
                cold.selectNs += static_cast<std::uint64_t>(spent.count());
            };
        }
    }

    // Start the native search; the returned child task is polled.
    return m_impl->config.nativeAsyncContinuation(query, searchData->rawHeads, &observer,
                                                  nativeResults, nativeScanned);
}

// After the native search: final top-K (canonical for GPU-scored misses, else native order).
void CpuEvaluator::Impl::EvaluationTask::Finish()
{
    CpuSearchResult &result = row.cpuResult;
    result.scoredRows = observer.scoredRows;

    CounterShard &counters = m_impl->LocalShard();
    counters.nativeEvaluations.fetch_add(1, std::memory_order_relaxed);

    // GPU-scored miss: canonical result, merged with the GPU branch later.
    if (result.gpuMissCoverage)
    {
        const std::uint64_t limit =
            (std::max)(nativeResults.size(), static_cast<std::size_t>(batch.settings.k));

        // One VID can carry a router and a CPU score; the numeric contract sets the tolerance.
        const PostingSourceSnapshot &snapshot = m_impl->source->Snapshot();
        const GpuNumericContract contract =
            MakeGpuNumericContract(snapshot.valueType, snapshot.dimension);
        const CanonicalTopKLimits limits{std::size_t(batch.settings.k), limit, limit,
                                         contract.scoreTolerance};
        Require(CanonicalUniqueTopK(nativeResults, limits, result.topK) ==
                    TransitionContractError::Success,
                "QueryCache native canonical K failed");
    }
    else
    {
        // Keep the native order, padding and float bits.
        result.nativeOrderedResult = true;
        result.topK.assign(nativeResults.begin(), nativeResults.begin() + batch.settings.k);
    }

    if (cold.installed)
        FinishColdSelection();

    counters.logicalReadBytes.fetch_add(result.logicalReadBytes, std::memory_order_relaxed);
    counters.logicalReadOperations.fetch_add(result.readPipelineOperations,
                                             std::memory_order_relaxed);
    counters.scoredRows.fetch_add(result.scoredRows, std::memory_order_relaxed);
}

// Adds partial cold reads (not seen by postingRead) to the read volume and counters.
void CpuEvaluator::Impl::EvaluationTask::FinishColdSelection() noexcept
{
    CpuSearchResult &result = row.cpuResult;
    result.logicalReadBytes += observer.coldPartialPages * static_cast<std::uint64_t>(PageSize);
    result.readPipelineOperations += observer.coldPartialReads;

    // Diagnostics sums into this thread's counter shard.
    CounterShard &counters = m_impl->LocalShard();
    const std::memory_order relaxed = std::memory_order_relaxed;
    counters.coldReadEvaluations.fetch_add(1, relaxed);
    counters.coldReadPostings.fetch_add(observer.coldPostings, relaxed);
    counters.coldReadWhole.fetch_add(observer.coldWholeReads, relaxed);
    counters.coldReadPartial.fetch_add(observer.coldPartialReads, relaxed);
    counters.coldReadSkipped.fetch_add(observer.coldSkipped, relaxed);
    counters.coldReadPagesTotal.fetch_add(observer.coldPagesTotal, relaxed);
    counters.coldReadPages.fetch_add(observer.coldPagesRead, relaxed);
    counters.coldReadCandidateRows.fetch_add(cold.header.candidateRows, relaxed);
    counters.coldReadSelectedRows.fetch_add(cold.header.selectedRows, relaxed);
    counters.coldReadSelectNs.fetch_add(cold.selectNs, relaxed);

    // Read budget, only when the selector decided one.
    if (cold.header.decided)
    {
        counters.coldReadDecisions.fetch_add(1, relaxed);
        counters.coldReadColdShareBins[ColdShareBin(cold.header.coldSharePermille)].fetch_add(
            1, relaxed);
        counters.coldReadNearColdBins[NearColdBin(cold.header.nearColdPostings)].fetch_add(
            1, relaxed);

        // A skipped evaluation has no R_eff.
        if (cold.header.skipped)
        {
            counters.coldReadSkipEvaluations.fetch_add(1, relaxed);
        }
        else
        {
            counters.coldReadRowBudgetBins[RowBudgetBin(cold.header.rowBudget)].fetch_add(1,
                                                                                          relaxed);
            counters.coldReadRowBudget.fetch_add(cold.header.rowBudget, relaxed);
        }
    }
}

// Logs a failed step; ChildTask then cancels the task and drains the native child.
void CpuEvaluator::Impl::EvaluationTask::OnError(const char *what) noexcept
{
    if (what)
        SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "QueryCache CPU evaluation failed: %s\n", what);
}
} // namespace SPTAG::RVECTOR
