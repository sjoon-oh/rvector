// Internal declarations of the Control worker (Core/Control.h): class Control::Impl only.
// Control sources (records live in namespace control_detail):
//   Control/ControlHelpers.h         checked byte arithmetic, running maximum, config checks
//   Control/ControlView.h            published and prepared views
//   Control/ControlDemandRecord.h    Demand Push records: job, binding, retirement wait, intake
//   Control/ControlTransaction.h     in-flight device transaction record, PublishKindOf
//   Control.cpp                      lifecycle, Run() loop, public facade
//   Control/ControlAdmission.cpp     GPU admission view and its revalidation
//   Control/ControlPublication.cpp   transaction scheduling and view publication
//   Control/ControlTransaction.cpp   transaction state machine (start, advance, finish, fail)
//   Control/ControlDemandIntake.cpp  Demand Push intake: shape check, candidate intake
//   Control/ControlDemandTurn.cpp    Demand Push planning, preparation tracking, record visits
//   Control/ControlDemandBatch.cpp   Demand batches: space check, construction, validation
//   Control/ControlStats.cpp         statistics, diagnostic mirrors, Diagnostics()
//   Control/ControlSnapshotGroup.h   state of one cache snapshot restore group
//   Control/ControlSnapshot.cpp      snapshot tasks, export, restore groups, rollback
#pragma once

#include "inc/Core/RVector/Core/Control.h"
#include "inc/Core/RVector/Posting/CheckedArithmetic.h"
#include "inc/Core/RVector/Core/BoundedQueue.h"
#include "inc/Core/RVector/Core/Service.h"
#include "inc/Helper/Logging.h"
#include "src/Core/RVector/Core/Control/ControlDemandRecord.h"
#include "src/Core/RVector/Core/Control/ControlHelpers.h"
#include "src/Core/RVector/Core/Control/ControlSnapshotGroup.h"
#include "src/Core/RVector/Core/Control/ControlTransaction.h"
#include "src/Core/RVector/Core/Control/ControlView.h"
#include <unordered_set>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <iomanip>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <utility>

namespace SPTAG
{
namespace RVECTOR
{

// control_detail helpers and records.
using namespace control_detail;

// Implementation of Control (pimpl).
// Producers (serving threads, Runtime) hand over candidates and read immutable published views;
// they never touch residency, population or demand state. One Control thread (`worker`, Run())
// owns Residency, the serving generations, demand records and the single in-flight GPU
// transaction, and installs a new immutable PublishedView with an atomic store after each commit.
class Control::Impl
{
    // Bit 63 of `gate`: admission closed; the low bits count producers inside (ProducerGuard).
    static constexpr std::uint64_t closedBit = std::uint64_t{1} << 63;

    // RAII producer scope: on exit leaves the gate and wakes Control.
    struct ProducerGuard
    {
        Impl &owner;

        ~ProducerGuard()
        {
            owner.gate.fetch_sub(1, std::memory_order_release);
            owner.wake.notify_all();
        }
    };

  public:
    explicit Impl(ControlConfig options);

    // Closes admission, drains outstanding work and joins the Control thread.
    ~Impl()
    {
        StopAndDrain();
    }

    bool Enter() noexcept;

    ControlAdmissionView Admission(std::uint64_t nonce) noexcept;

    bool ValidateView(const ControlAdmissionView &view) const noexcept;

    // Closes admission (the demand channel too) and wakes Control to drain.
    void Stop() noexcept
    {
        config.demandChannel->StopAdmission();
        gate.fetch_or(closedBit, std::memory_order_acq_rel);
        wake.notify_all();
    }

    bool StopAndDrain() noexcept;

    // Current epoch pointer of the published view; empty when failed or stopped.
    std::shared_ptr<const GpuEpoch> Peek() const noexcept
    {
        if (failed.load(std::memory_order_acquire) || (gate.load(std::memory_order_acquire) & closedBit))
            return {};
        const auto current = std::atomic_load_explicit(&published, std::memory_order_acquire);
        return current ? current->epoch : nullptr;
    }

    // Candidate intake: QueueCandidate on the dispatcher thread (appends under its own mutex),
    // DrainCandidateIntake on the Control thread.
    ControlCandidateAdmission QueueCandidate(std::shared_ptr<const ServiceRowQuery> rowQuery,
                                             std::shared_ptr<const PostingSearchData> searchData,
                                             std::uint64_t nonce);

    void DrainCandidateIntake();

    void RecordCandidateLatency(const DemandRecord &record) noexcept;

    // Runs `task` on the Control thread at the start of a turn and waits for it (no timeout).
    // False with "Control stopped" when the loop has ended; the task then never runs.
    bool RunOnControlThread(std::function<bool(std::string &)> task, std::string &reason);

    // Control-thread bodies of ExportSnapshotRows, RestoreSnapshotGroup, ClearSnapshotRestore.
    bool ExportSnapshotRowsNow(std::vector<ControlSnapshotRow> &rows, std::string &reason);
    bool InstallSnapshotGroup(SnapshotRestoreGroup group,
                              std::shared_ptr<std::promise<SnapshotGroupOutcome>> done,
                              std::string &reason);
    bool ClearSnapshotRestoreNow(std::string &reason);

    // Epoch for diagnostics; ignores the failed/closed state.
    std::shared_ptr<const GpuEpoch> DiagnosticEpoch() const
    {
        const auto snapshot = std::atomic_load_explicit(&published, std::memory_order_acquire);
        return snapshot ? snapshot->epoch : nullptr;
    }

    ControlStats Statistics() const noexcept;

  private:
    // Everything below runs on the Control thread unless stated otherwise.

    void Mirror(bool force);

    // Requests a forced diagnostic refresh at the end of the turn (FlushDiagnosticMirrors()).
    void RequestDiagnosticRefresh() noexcept
    {
        diagnosticRefreshRequested = true;
    }

    void ClearServingPopulation() noexcept;

    // Section: view preparation and commit.

    PreparedView PrepareView(std::shared_ptr<const GpuEpoch> epoch);

    void RefreshServingPopulation(const PublishedView &view);

    // Row limit for the next content transaction.
    std::size_t TransactionRowLimit();

    void InstallView(PreparedView prepared);

    // Marks Control failed (sticky), closes admission and withdraws the published view.
    void BackendFailed()
    {
        failed.store(true, std::memory_order_release);
        Stop();
        std::atomic_store_explicit(&published, std::shared_ptr<const PublishedView>{},
                                   std::memory_order_release);
    }

    void FlushDiagnosticMirrors() noexcept;

    bool DemandShapeValid(const ServiceRowQuery &rowQuery,
                          const PostingSearchData &searchData) const noexcept;

    void DetachDemandBinding(DemandPreparationBinding &binding);

    void ClearDemandPreparation(DemandRecord &record, bool keepPlan = true);

    void SettleDemand(const std::shared_ptr<DemandRecord> &record, bool failedPreparation = false);

    // PreparationKey of one required posting range of a record.
    PreparationKey KeyFor(const DemandRecord &record, const PostingRowRange &range) const
    {
        // The source is fixed per Control; the effective extent prevents reuse across extents.
        const ServiceRowQuery &rowQuery = *record.rowQuery;
        return {rowQuery.query->valueType, rowQuery.query->dimension, range.postingID,
                range.effectiveRows};
    }

    std::shared_ptr<const PostingPreparationResult> AccountReadyDemandPreparation(
        DemandPreparationJob &job);

    void RetireDemandPreparations();

    std::vector<PostingRowRange> DemandWanted(const DemandRecord &record) const;

    bool PlanDemand(DemandRecord &record);

    void FollowDemandPreparation(DemandRecord &record,
                                 const std::shared_ptr<DemandPreparationJob> &job, SizeType cid);

    void RelieveDemandPreparationPressure();

    // State of one AdvanceDemandRecords() turn, shared by its record visits.
    struct DemandTurn
    {
        // Settle every visited record (admission closed or Control failed).
        bool stopping = false;

        // Records that may still start new work in this turn.
        std::size_t quantum = 0;

        // Set once the arena-space preflight for novel postings ran.
        bool preparationSpaceChecked = false;

        // Committed epoch generation (0 without an epoch), for the READY skip.
        std::uint64_t committedEpochGeneration = 0;
    };

    // What HarvestDemandPreparations() found in one record's preparation bindings.
    struct DemandHarvest
    {
        // A Queued or Running job: the record waits.
        bool preparing = false;

        // A job ended in a state other than Ready: the record fails.
        bool failed = false;

        // A READY job contributed its postings during this visit.
        bool harvested = false;
    };

    // Steps of AdvanceDemandRecords() (ControlDemandTurn.cpp).
    DemandHarvest HarvestDemandPreparations(const std::shared_ptr<DemandRecord> &record);
    bool ResolveWantedPostings(const std::shared_ptr<DemandRecord> &record,
                               bool &preparationSpaceChecked);

    // Publishes one preparation ticket for `postings` and registers its job. False when the job
    // registry is full (the record retries in 5 ms) or the channel refused the ticket.
    bool PublishDemandPreparation(const std::shared_ptr<DemandRecord> &record,
                                  std::vector<SizeType> postings,
                                  std::shared_ptr<const PostingSearchData> searchData,
                                  const std::vector<PostingRowRange> &wanted);

    // Snapshot steps (ControlSnapshot.cpp): run or fail queued Control tasks; advance the restore
    // group; record its transaction end; settle an ended group and release its caller.
    void RunControlTasks(bool stopping) noexcept;
    void AdvanceSnapshotGroup();
    void EndSnapshotTransaction(std::size_t published, std::size_t inputs, std::string failure);
    bool FinishSnapshotGroup(bool stopping) noexcept;

    void VisitDemandRecord(const std::shared_ptr<DemandRecord> &record, DemandTurn &turn);

    void AdvanceDemandRecords();

    // Section: transaction state machine (one in-flight GPU transaction).

    // minVictims: the new rows the caller would add; an eviction removes at least that many rows.
    bool DemandHasSpace(const std::shared_ptr<DemandRecord> &record, const std::vector<PostingRowRange> &wanted,
                        const std::vector<HostPosting> *preparedBatch = nullptr,
                        bool allowEviction = true, std::size_t minVictims = 0);

    void RetryDemandSpaceEvictions();

    // Arena placement failures: an aborted replacement batch records an eviction request, the
    // scheduler starts it, and a bounded wait for the freed bytes prevents repeated evictions.
    void RecordPlacementEvictionRequest(const std::vector<ResidencyResult> &results);
    bool TryPlacementEviction();

    // The Demand batch built by BeginReadyDemandBatch(); its steps fill it in place.
    struct DemandBatch
    {
        // Members and per-input bookkeeping of the transaction.
        GpuTransaction pending;

        // One new representative row per member.
        std::vector<PromotionInput> promotions;

        // Prepared posting per CID, shared by the members.
        std::map<SizeType, HostPosting> uniquePostings;

        // Source owner shared by every member.
        std::shared_ptr<const void> source;
    };

    // Steps of BeginReadyDemandBatch() (ControlDemandBatch.cpp), in call order.
    bool SelectDemandBatchMember(const std::shared_ptr<DemandRecord> &record,
                                 std::size_t rowLimit, std::size_t observationLimit,
                                 const DemandBatch &batch, std::vector<HostPosting> &selected);
    void AddDemandBatchMember(const std::shared_ptr<DemandRecord> &record, DemandBatch &batch,
                              const std::vector<HostPosting> &selected);
    void StartDemandBatch(DemandBatch &batch);

    void BeginReadyDemandBatch(std::size_t targetRows);

    void UpdatePendingPopulation();

    void StartPending(GpuTransaction pending);

    void ClearPending() noexcept;

    void FailPending() noexcept;

    bool ValidateDemandTransaction();

    // Steps of AdvanceTransaction() (ControlTransaction.cpp), in call order.
    void AbortTransaction(const std::vector<ResidencyResult> &results);
    void PrepareTransactionView(const std::shared_ptr<const GpuEpoch> &candidate,
                                std::optional<PreparedView> &preparedView);
    std::uint64_t SettleCommitted(const std::vector<ResidencyResult> &committed);
    void InstallTransactionView(std::optional<PreparedView> &preparedView,
                                std::uint64_t publishedDemandObservations);
    void RecordTransactionCommit(const std::vector<ResidencyResult> &committed);

    void AdvanceTransaction();

    // Residency construction, mutation and upload stay on this Control thread.
    void StartNextTransaction();

    // Control thread main loop (Control.cpp).
    void Run() noexcept;

    // Adds the turn's busy time and per-step times (indexed by ControlStep) to the counters.
    void RecordTurnTiming(const std::uint64_t *steps, std::uint64_t busy) noexcept;

    // Validated configuration (immutable after construction).
    ControlConfig config;

    // Producers append under candidateIntakeMutex; Control swaps the list out. candidateOutstanding
    // counts intake entries plus unsettled records (QueueCandidate reserves, SettleDemand returns).
    std::mutex candidateIntakeMutex;
    std::vector<CandidateIntake> candidateIntake;
    std::atomic<std::size_t> candidateOutstanding{0};

    // Snapshot restore group in progress (Control only; null if none); blocks other transactions.
    std::unique_ptr<SnapshotGroupState> snapshotGroup;

    // Control-thread tasks (RunOnControlThread), appended under controlTaskMutex. RunControlTasks
    // runs each once; after the loop ends it runs them with stopping = true and closes the queue.
    std::mutex controlTaskMutex;
    std::deque<std::function<void(bool)>> controlTasks;
    bool controlTasksClosed = false;

    // Forces one Mirror() refresh at the end of the turn (Control only).
    bool diagnosticRefreshRequested = false;

    std::chrono::steady_clock::time_point nextDemandPressureCleanup{};
    std::size_t demandPressureCursor = 0;
    std::size_t demandTurnCursor = 0; // Control only.

    // The single in-flight GPU transaction, if any.
    std::optional<GpuTransaction> pendingTransaction;

    // Residency manager (Control thread only).
    std::unique_ptr<Residency> manager;

    // Accepted demand records and source/CID preparation claims (Control only).
    std::deque<std::shared_ptr<DemandRecord>> demandRecords;

    // Preparation jobs handed to the demand channel, in hand-over order.
    std::vector<std::shared_ptr<DemandPreparationJob>> demandJobs;

    // In-flight preparation jobs by key (weak; a key maps to the newest job that registered it).
    std::map<PreparationKey, std::weak_ptr<DemandPreparationJob>> demandPreparing;

    // Last demand record id handed out.
    std::uint64_t nextDemandId = 0;

    // Most registered preparation jobs (demandPreparedJobLimit or queue + candidate capacity).
    std::uint64_t demandJobLimit = 0;

    // Alternates removals and Demand batches; no delay when only one kind has work.
    PublishOrder publishOrder;

    // Serving-eligible generations of the last published view (Control only; reserved up front).
    std::unordered_set<std::uint64_t> eligibleGenerations;

    // Current immutable view; accessed with std::atomic_load/store by every thread.
    std::shared_ptr<const PublishedView> published;

    // Revision of the last published view (Control only).
    std::uint64_t admissionRevision = 0;

    // Placement eviction (Control only): rows requested by the last aborted replacement batch
    // (0 = none), back-off after a budget refusal, and the capped wait for the freed bytes.
    std::size_t placementEvictionRequestRows = 0;
    std::chrono::steady_clock::time_point placementRetryAfter{};
    SegmentRetirementWait placementWait;

    // Fulfilled when Run() finished initialising.
    std::promise<void> initialized;

    // The Control thread.
    std::thread worker;

    // Protects only the sleeping wait of the Control thread.
    std::mutex wakeMutex;

    // Serialises concurrent StopAndDrain callers.
    std::mutex drainMutex;

    std::condition_variable wake;

    // Admission gate (see closedBit).
    std::atomic<std::uint64_t> gate{0};

    // Highest query-epoch tick seen from producers; clock for prepared-view nonces.
    std::atomic<std::uint64_t> latestNonce{0};

    // Sticky failure flag set by BackendFailed(); serving then bypasses the cache.
    std::atomic<bool> failed{false};

    // Writer-only diagnostic bookkeeping; readers consume atomic mirror fields.
    bool diagnosticInitialized = false;

    // Retirement rechecks wait this many times the last refresh duration (about 5% duty cycle).
    static constexpr std::int64_t kDiagnosticRefreshCostMultiple = 19;
    bool diagnosticHasRetiredOwners = false;
    std::chrono::steady_clock::time_point nextRetirementRefresh{};

#define CONTROL_COUNTER(name)                                                                                          \
    std::atomic<std::uint64_t> name                                                                                    \
    {                                                                                                                  \
        0                                                                                                              \
    }

    // Statistics counters: relaxed atomics written by Control (producers for admission counters),
    // read lock-free by Statistics(). Listed and documented in Observation/ControlCounters.def;
    // FIELD entries are snapshot-only fields.
#define QUERY_CACHE_CONTROL_COUNTER(field, key, unit, summary, description)                       \
    std::atomic<std::uint64_t> field{0};
#define QUERY_CACHE_CONTROL_FIELD(field, key, unit, summary, description) // No atomic member.
#include "inc/Core/RVector/Core/Observation/ControlCounters.def"
#undef QUERY_CACHE_CONTROL_FIELD
#undef QUERY_CACHE_CONTROL_COUNTER

    // Counters without a same-named Statistics() field.

    // Projected change in serving-eligible rows if the pending transaction commits (signed).
    std::atomic<std::int64_t> pendingEligibleNetChange{0};

    // Started/committed transactions per PublishKindSlot (0 removal, 1 replacement).
    std::array<std::atomic<std::uint64_t>, publishKindCount> transactionStarts{};
    std::array<std::atomic<std::uint64_t>, publishKindCount> transactionKindCommits{};

    // Log2 histogram of rows per transaction.
    std::array<std::atomic<std::uint64_t>, 16> transactionRowHistogram{};

    CONTROL_COUNTER(demandPushPublished);
    CONTROL_COUNTER(demandPushPublishedObservations);
#undef CONTROL_COUNTER
};

} // namespace RVECTOR
} // namespace SPTAG
