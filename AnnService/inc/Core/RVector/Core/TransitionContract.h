// Coverage and result-join contracts protect CPU/GPU response correctness.

// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#ifndef _SPTAG_RVECTOR_QUERYCACHETRANSITIONCONTRACT_H_
#define _SPTAG_RVECTOR_QUERYCACHETRANSITIONCONTRACT_H_

#include "inc/Core/SearchResult.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace SPTAG
{
namespace RVECTOR
{

// Distinct failures for logs; a mismatch never turns a failed merge into a success.
enum class TransitionContractError : std::uint8_t
{
    Success,
    InvalidRange,
    RangeExtentMismatch,
    WorkLimitExceeded,
    InvalidVectorID,
    NonFiniteScore,
    ScoreMismatch,
    InvalidTopK,
    NonCanonicalBranch
};

// Stable printable name, for logs.
const char *TransitionContractErrorName(TransitionContractError error);

// Rows [beginRow, endRow) of one posting; endRow <= effectiveRows (the posting's row extent),
// on which all ranges of one posting must agree.
struct PostingRowRange
{
    SizeType postingID = -1;
    std::uint64_t beginRow = 0;
    std::uint64_t endRow = 0;
    std::uint64_t effectiveRows = 0;
};

// Posting rows to search, all in the runtime's single posting source.
struct PostingRowRangeList
{
    // Half-open ORIGINAL row coordinates, independent of GPU chunk offsets.
    std::vector<PostingRowRange> ranges;
};

// Sorts by posting and start row, merges overlapping/adjacent ranges and drops empty ones.
// maxRanges bounds input and output; output is replaced only on success.
// Fails with InvalidRange, RangeExtentMismatch or WorkLimitExceeded.
TransitionContractError NormalizePostingCoverage(const PostingRowRangeList &input, std::size_t maxRanges,
                                                 PostingRowRangeList &output);

// Ranges of `required` not covered by `gpuPlanned` (the rows still to read).
TransitionContractError SubtractPostingCoverage(const PostingRowRangeList &required,
                                                const PostingRowRangeList &gpuPlanned, std::size_t maxRanges,
                                                PostingRowRangeList &output);

// Canonical top-K limits: K and bounds on input and distinct candidates.

struct CanonicalTopKLimits
{
    std::size_t topK = 0;
    std::size_t maxInputCandidates = 0;
    std::size_t maxUniqueCandidates = 0;

    // Allowed relative score difference for one VID (GpuNumericContract); 0 = bit-identical.
    float scoreTolerance = 0.0f;
};

// Sorted (distance, VID) unique top-K. Pass every seed and posting candidate BEFORE any K
// truncation. Skips padding VIDs; negative VIDs, non-finite or disagreeing duplicate scores and
// exceeded limits are errors. Same-VID scores need identical FP32 bits (tolerance 0) or agree
// within scoreTolerance * max(1, |a|, |b|); the smaller is kept (order-independent).
TransitionContractError CanonicalUniqueTopK(const std::vector<BasicResult> &candidates,
                                            const CanonicalTopKLimits &limits, std::vector<BasicResult> &output);

// Validates both branches (each sorted, unique, finite, at most K) and merges them through
// CanonicalUniqueTopK. The caller certifies the common score policy.
TransitionContractError MergeCanonicalTopK(const std::vector<BasicResult> &gpu, const std::vector<BasicResult> &cpu,
                                           const CanonicalTopKLimits &limits, std::vector<BasicResult> &output);

// Request class after the cache lookup: pending, GPU-only hit, or CPU demand miss.
enum class QueryRequestMode : std::uint8_t
{
    Pending,
    FastHit,
    DemandMiss
};

// How the public response was finally produced.
enum class QueryResponseOutcome : std::uint8_t
{
    GpuOnly,
    CpuDemand,
    Error,
    Cancelled
};

// Final classification of a request; claimed once via TryClaimResponse.
struct QueryResponseCompletion
{
    QueryRequestMode mode = QueryRequestMode::Pending;
    QueryResponseOutcome outcome = QueryResponseOutcome::Error;
    ErrorCode error = ErrorCode::Success;
};

// Joins a request's lookup, GPU and CPU events into one public response. Dispatcher thread only
// (no atomics or locks). First report of each event counts; claimed exactly once; cancel counts
// only before the claim. 
class QueryResponseJoinState
{
  public:
    QueryResponseJoinState() = default;

    // True only for the first report of each event.
    bool OnLookupComplete(bool eligibleHit, ErrorCode status = ErrorCode::Success);
    bool OnGpuSearchComplete(ErrorCode status = ErrorCode::Success);
    bool OnCpuComplete(ErrorCode status = ErrorCode::Success);

    bool GpuSearchSucceeded() const noexcept
    {
        return m_gpu.done && m_gpu.status == ErrorCode::Success;
    }

    // Cancels the logical outcome; false if cancelled or already claimed.
    bool RequestCancel();

    bool TryClaimResponse(QueryResponseCompletion &completion);

    // The claimed response (default until TryClaimResponse succeeds).
    const QueryResponseCompletion &Completion() const noexcept
    {
        return m_completion;
    }

  private:
    struct Event
    {
        bool done = false;
        ErrorCode status = ErrorCode::Success;
    };

    // Records the first report; false (no change) for a repeat.
    static bool CompleteEvent(Event &event, ErrorCode status);

    bool Decide(QueryResponseCompletion &completion) const;

    // Branch events; m_lookupHit: the lookup was an eligible cache hit.
    Event m_lookup;
    Event m_gpu;
    Event m_cpu;
    bool m_lookupHit = false;

    bool m_cancelled = false;
    bool m_responseTaken = false;
    QueryResponseCompletion m_completion;
};

} // namespace RVECTOR
} // namespace SPTAG

#endif // _SPTAG_RVECTOR_QUERYCACHETRANSITIONCONTRACT_H_
