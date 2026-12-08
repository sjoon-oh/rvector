// Internal declarations of the CPU evaluator: Impl (generation and counters) and the per-row
// EvaluationTask. Included only by CpuEvaluator.cpp and CpuEvaluator/CpuEvaluation.cpp.
#pragma once

#include "inc/Core/RVector/Core/CpuEvaluator.h"
#include "inc/Core/RVector/Core/Observation/StageTimer.h"
#include "inc/Core/RVector/Pipeline/ChildTask.h"
#include "inc/Core/RVector/Posting/PostingSegment.h"
#include "src/Core/RVector/Core/Service/ServiceRow.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace SPTAG::RVECTOR
{
namespace cpu_evaluator_detail
{

// Throws std::runtime_error(reason) when a precondition is violated.
inline void Require(bool valid, const char *reason)
{
    if (!valid)
        throw std::runtime_error(reason);
}

// Throws unless `status` is Success.
inline void Success(ErrorCode status, const char *reason)
{
    Require(status == ErrorCode::Success, reason);
}

// A new evaluator id (1, 2, ...; never reused); keys the thread-local shard choice.
inline std::uint64_t NextCounterOwnerId() noexcept
{
    static std::atomic<std::uint64_t> next{0};
    return next.fetch_add(1, std::memory_order_relaxed) + 1;
}

} // namespace cpu_evaluator_detail

// Makes Require/Success visible to the evaluator sources.
using namespace cpu_evaluator_detail;

// One immutable generation (head index, posting source; VID translation read live through
// config.liveTranslate) plus counters. Shared so in-flight tasks outlive the evaluator object.
class CpuEvaluator::Impl
{
  public:
    class EvaluationTask;

    CpuEvaluatorConfig config;
    std::shared_ptr<VectorIndex> head;
    std::shared_ptr<const IPostingSource> source;

    // Set by StopIO(); afterwards no new evaluation is prepared.
    std::atomic<bool> stopped{false};

    // Diagnostic counters (listed in EvaluatorCounters.def), sharded per thread to avoid shared
    // cache lines; Diagnostics() prints the sum over the shards.
    struct alignas(64) CounterShard
    {
        // One zero-initialised atomic per list entry.
#define QUERY_CACHE_EVALUATOR_COUNTER(field, key, unit, summary, description)                 \
        std::atomic<std::uint64_t> field{0};
#include "inc/Core/RVector/Core/Observation/EvaluatorCounters.def"
#undef QUERY_CACHE_EVALUATOR_COUNTER

        // Read-budget histograms of decided selections (5 bins, edges in CpuEvaluation.cpp):
        // cold share of near rows, R_eff, and cold near postings.
        std::array<std::atomic<std::uint64_t>, 5> coldReadColdShareBins{}, coldReadRowBudgetBins{},
            coldReadNearColdBins{};
    };

    // One shard per CPU worker plus one for other threads. Indices wrap, so threads may share
    // a shard; adds stay relaxed atomic RMWs (the counters order nothing).
    std::size_t shardCount = 0;
    std::unique_ptr<CounterShard[]> shards;

    // Next shard index to hand out (modulo shardCount).
    mutable std::atomic<std::size_t> nextShard{0};
    const std::uint64_t counterOwnerId = NextCounterOwnerId();

    // The calling thread's shard, chosen on its first add and cached thread-locally per
    // evaluator id. Const so that const members can add too.
    CounterShard &LocalShard() const noexcept
    {
        thread_local std::uint64_t chosenFor = 0;
        thread_local std::size_t chosenShard = 0;
        if (chosenFor != counterOwnerId)
        {
            chosenShard = nextShard.fetch_add(1, std::memory_order_relaxed) % shardCount;
            chosenFor = counterOwnerId;
        }

        return shards[chosenShard];
    }

    // Sum of one counter, or of one bin of one histogram, over all shards.
    std::uint64_t Total(std::atomic<std::uint64_t> CounterShard::*counter) const noexcept;
    std::uint64_t TotalBin(std::array<std::atomic<std::uint64_t>, 5> CounterShard::*histogram,
                           std::size_t bin) const noexcept;

    Impl(CpuEvaluatorConfig options, std::shared_ptr<VectorIndex> heads,
         std::shared_ptr<const IPostingSource> postings);

    // Validates queries and settings and returns row `rowIndex`. Throws std::runtime_error.
    const unsigned char *QueryRow(const QueryBlock &queries, int rowIndex,
                                  const SearchSettings &settings) const;

    // Coverage half of PreflightPreparePostings: every wanted posting is covered whole and
    // matches its live source descriptor. Returns Ready or the denial status; never throws.
    PromotionPreflightStatus PreparationCoverageStatus(
        const DemandPreparationTicket &ticket) const noexcept;

    // Derived Diagnostics() keys (EvaluatorDerivedKeys.def); each token starts with a blank.
    void WriteDerivedDiagnosticKeys(std::ostream &output) const;
};

// One CPU evaluation: Start() builds the scan scope (minus GPU-scored postings), installs the
// observer and starts the native SPANN search; Finish() produces results, provenance and cost.
// Callbacks capture this stable object. An exception or Cancel() drains the child first.
class CpuEvaluator::Impl::EvaluationTask final : public ChildTask
{
  public:
    // Selective cold read: set up by Start(), filled by the hook, read by FinishColdSelection().
    struct ColdSelection
    {
        // Start() installed observer.selectColdRows.
        bool installed = false;

        // Copy of the GPU record's header taken by the hook; all zero when it never fires.
        // Only `decided` queries enter the budget diagnostics; rowBudget = R_eff (0 if skipped).
        PqRowSelectionHeader header;

        // Wall time inside the hook, in ns.
        std::uint64_t selectNs = 0;
    };

    // Keeps the shared evaluator state alive for the task's lifetime.
    std::shared_ptr<Impl> m_impl;

    // Borrowed; the owning row job keeps the batch alive. During the CPU phase only this task
    // touches the row: it reads searchData and writes cpuResult.
    service_detail::ServiceBatch &batch;
    service_detail::ServiceRow &row;
    int rowIndex;

    // The row's GPU PQ selection record (shares the route packet); empty without one.
    PqRowSelectionRef pqSelection;

    // Storage for the subtracted scan scope when something is excluded.
    PostingRowRangeList ownedScan;

    // Ranges the native search may score: ownedScan or the search data's coverage.
    const PostingRowRangeList *scan = nullptr;

    // Callbacks injected into the native posting search: row/posting filters and read hook.
    NativePostingSearchObserver observer;

    // Raw results of the native continuation (not yet cut to k).
    std::vector<BasicResult> nativeResults;

    // Native out-parameter, unread; written until the child is Done, so it lives here.
    int nativeScanned = 0;

    ColdSelection cold;

    // Binds the task to one row and takes its GPU PQ selection record.
    EvaluationTask(std::shared_ptr<Impl> owner, service_detail::ServiceBatch &evaluatedBatch,
                   int evaluatedRow);

    // Returns the asynchronous native search child (null if it completed synchronously).
    std::unique_ptr<CpuSearchTask> Start() override;

    // Miss coverage from the record's covered postings; empty when none matches the route.
    PostingRowRangeList RecordCoverage();

    void Finish() override;

    // Counters and partial-read report of a selective read.
    void FinishColdSelection() noexcept;

    // Failed steps are logged before ChildTask cancels the task.
    void OnError(const char *what) noexcept override;

    const char *ChildFailure() const noexcept override
    {
        return "Asynchronous native CPU evaluation failed";
    }
};

} // namespace SPTAG::RVECTOR
