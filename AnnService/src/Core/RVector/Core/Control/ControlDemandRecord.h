// Demand Push records of the Control worker: preparation jobs, demand records, candidate intake.
#pragma once

#include "inc/Core/RVector/Core/Control.h"
#include "inc/Core/RVector/Core/Service.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <tuple>
#include <vector>

namespace SPTAG
{
namespace RVECTOR
{
namespace control_detail
{

// Shared preparation job key: (value type, dimension, posting ID, effective rows).
using PreparationKey = std::tuple<VectorValueType, DimensionType, SizeType, std::uint64_t>;

// One native preparation job published to the demand channel. Owned by Impl::demandJobs;
// retired once no record follows it and the job is not running.
struct DemandPreparationJob
{
    // Ticket handed to the demand channel (the Service holds it too).
    std::shared_ptr<DemandPreparationTicket> ticket;

    // Keys registered in Impl::demandPreparing; retirement erases only these.
    std::vector<PreparationKey> keys;

    // Records bound to the job; they, not shared_ptr counts, decide when it can settle.
    std::size_t followers = 0;

    // READY bytes and postings were counted (once per job).
    bool accounted = false;

    // False after a pressure withdrawal: no new followers; existing ones keep it.
    bool reusable = true;
};

// A record's binding to one preparation job.
struct DemandPreparationBinding
{
    // CID ownership and `harvested` belong to this follower, not to the shared job.
    // Counts as one of the job's followers while `job` is set.
    std::shared_ptr<DemandPreparationJob> job;
    std::vector<SizeType> neededPostings;
    bool harvested = false;
};

// Wait for the bytes of one space-making LRU eviction: old-epoch GPU readers keep them live,
// so no further eviction until the live segment drops below its start value. Control only.
struct SegmentRetirementWait
{
    // Starts the wait; an eviction that frees no bytes has nothing to wait for.
    void Start(bool freesBytes, std::uint64_t liveSegmentBytes,
               std::optional<std::chrono::steady_clock::time_point> waitDeadline = std::nullopt)
    {
        waiting = freesBytes;
        segmentBytesBefore = liveSegmentBytes;
        deadline = waitDeadline;
    }

    // True while old readers may still hold the bytes. Ends for good on deadline or bytes freed.
    template <typename LiveSegmentBytes> bool Waiting(LiveSegmentBytes &&liveSegmentBytes)
    {
        if (!waiting)
            return false;
        if ((deadline && std::chrono::steady_clock::now() >= *deadline) ||
            liveSegmentBytes() < segmentBytesBefore)
            waiting = false;
        return waiting;
    }

    // Ends the wait.
    void Clear() noexcept
    {
        waiting = false;
    }

  private:
    bool waiting = false;

    // Live segment bytes at eviction start; the wait ends below this value.
    std::uint64_t segmentBytesBefore = 0;

    // Optional end of the wait even if the bytes never come free.
    std::optional<std::chrono::steady_clock::time_point> deadline;
};

// Where a demand record is in its life. Control thread only.
enum class DemandStage
{
    // Control may plan, prepare and batch it.
    Queued,

    // In the pending transaction (batch member or eviction starter); ClearPending -> Queued.
    Publishing,

    // Final: SettleDemand released it; the next AdvanceDemandRecords removes it.
    Settled
};

// Control-side state of one demand-push opportunity from a promotion candidate; its plan is
// one new row. planDirty, readyToPublish and needsSpace are independent of `stage` and of
// each other. forceFreshPreparation and soloBatch stay set once set.
struct DemandRecord
{
    // ---- Input: set at creation, never changed ----

    // Unique id (Impl::nextDemandId); the key of demandById.
    std::uint64_t id = 0;

    // Query-epoch tick of the original miss (records do not expire).
    std::uint64_t nonce = 0;

    // Typed query row and its settings.
    std::shared_ptr<const ServiceRowQuery> rowQuery;

    // Immutable CPU route: required coverage and seeds.
    std::shared_ptr<const PostingSearchData> searchData;

    // From QueueCandidate (always true); holds one candidateOutstanding unit until SettleDemand.
    bool fromCandidate = false;

    // Steady-clock ns at intake; start of the promotion latency recorded at commit.
    std::uint64_t intakeSteadyNs = 0;

    // ---- Life ----

    // Changed only by SettleDemand and the two transitions below.
    DemandStage stage = DemandStage::Queued;

    // Queued -> Publishing when its transaction starts; Settled stays Settled.
    void BeginPublishing() noexcept
    {
        if (stage == DemandStage::Queued)
            stage = DemandStage::Publishing;
    }

    // Publishing -> Queued when the transaction ends (ClearPending).
    void EndPublishing() noexcept
    {
        if (stage == DemandStage::Publishing)
            stage = DemandStage::Queued;
    }

    // ---- Plan ----

    // 0 until the first PlanDemand (1); a pressure withdrawal advances it. READY is per revision.
    std::uint64_t planRevision = 0;

    // Plan must be checked again (new record or pressure withdrawal).
    bool planDirty = true;

    // ---- Preparation ----

    // Prepared host postings so far (resident READY tokens or segment data).
    std::vector<HostPosting> postings;

    // Jobs this record follows; a job may have several followers.
    std::vector<DemandPreparationBinding> preparations;

    // Keeps every working credit alive while its decoded descriptors stay in this record.
    std::shared_ptr<std::vector<std::shared_ptr<const void>>> workingOwners =
        std::make_shared<std::vector<std::shared_ptr<const void>>>();

    // Do not join an existing shared job; prepare afresh.
    bool forceFreshPreparation = false;

    // ---- Batch and transaction ----

    // All wanted segments have stable owners; the transaction may still wait.
    bool readyToPublish = false;

    // Committed epoch of the READY plan; re-planning is skipped while it is unchanged.
    std::uint64_t readyEpochGeneration = 0;

    // After a failed multi-member batch: retry alone.
    bool soloBatch = false;

    // Failed batch attempts; settled as failed after 64.
    std::size_t retryCount = 0;

    // Retry backoff: not touched before this time.
    std::chrono::steady_clock::time_point retryAfter{};

    // ---- Arena space ----

    // Waiting for posting arena space before prepare or publish.
    bool needsSpace = false;

    // Wait for the bytes of this record's own eviction (no deadline).
    SegmentRetirementWait spaceWait;
};

// A promotion candidate between QueueCandidate (any thread) and DrainCandidateIntake (Control).
struct CandidateIntake
{
    std::shared_ptr<const ServiceRowQuery> rowQuery;
    std::shared_ptr<const PostingSearchData> searchData;
    std::uint64_t nonce = 0;
    std::uint64_t intakeSteadyNs = 0;
};

} // namespace control_detail
} // namespace RVECTOR
} // namespace SPTAG
