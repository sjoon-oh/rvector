// Coverage and result-join contracts protect CPU/GPU response correctness.

// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "inc/Core/RVector/Core/TransitionContract.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>

namespace SPTAG
{
namespace RVECTOR
{
namespace
{

// Canonical candidate order: ascending distance, ties broken by ascending VID.
bool CandidateLess(const BasicResult &left, const BasicResult &right)
{
    return left.Dist < right.Dist || (left.Dist == right.Dist && left.VID < right.VID);
}

// Raw IEEE-754 bit pattern of a score, used for exact (bitwise) replica comparison.
std::uint32_t ScoreBits(float score)
{
    static_assert(sizeof(float) == sizeof(std::uint32_t), "FP32 score required");
    static_assert(std::numeric_limits<float>::is_iec559, "IEEE-754 score required");
    std::uint32_t bits = 0;
    std::memcpy(&bits, &score, sizeof(bits));
    return bits;
}

// Small open-addressing ID -> value map; one thread_local instance per function, storage only
// grows. Reset sizes it to >= 2 * expected buckets (load <= 0.5); Emplace keeps an existing
// value. Empty buckets hold INT64_MIN, which no SizeType can equal.
template <typename Value> class FlatIdMap
{
  public:
    void Reset(std::size_t expected)
    {
        std::size_t capacity = 16;
        while (capacity < 2 * expected)
            capacity <<= 1;
        if (keys_.size() < capacity)
        {
            keys_.resize(capacity);
            values_.resize(capacity);
        }

        mask_ = capacity - 1;
        std::fill(keys_.begin(), keys_.begin() + capacity, kEmpty);
    }

    std::pair<Value *, bool> Emplace(SizeType id, const Value &value)
    {
        std::size_t bucket = Bucket(id);
        while (keys_[bucket] != kEmpty)
        {
            if (keys_[bucket] == std::int64_t(id))
                return {&values_[bucket], false};
            bucket = (bucket + 1) & mask_;
        }

        keys_[bucket] = std::int64_t(id);
        values_[bucket] = value;
        return {&values_[bucket], true};
    }

    const Value *Find(SizeType id) const
    {
        std::size_t bucket = Bucket(id);
        while (keys_[bucket] != kEmpty)
        {
            if (keys_[bucket] == std::int64_t(id))
                return &values_[bucket];
            bucket = (bucket + 1) & mask_;
        }

        return nullptr;
    }

  private:
    static constexpr std::int64_t kEmpty = std::numeric_limits<std::int64_t>::min();

    // Fibonacci hashing of the 32-bit ID; the table size is a power of two (mask_ + 1).
    std::size_t Bucket(SizeType id) const
    {
        const std::uint64_t mixed = std::uint64_t(std::uint32_t(id)) * 0x9E3779B97F4A7C15ULL;
        return std::size_t(mixed >> 32) & mask_;
    }

    std::vector<std::int64_t> keys_;
    std::vector<Value> values_;
    std::size_t mask_ = 0;
};

// True for the two padding VIDs (-1 and MaxSize) that carry no neighbour.
bool IsPadding(SizeType vectorID)
{
    return vectorID == -1 || vectorID == MaxSize;
}

// Requires topK > 0 and both candidate limits to be at least topK.
TransitionContractError ValidateLimits(const CanonicalTopKLimits &limits)
{
    if (limits.topK == 0 || limits.maxUniqueCandidates < limits.topK || limits.maxInputCandidates < limits.topK)
    {
        return TransitionContractError::InvalidTopK;
    }

    return TransitionContractError::Success;
}

// Checks that one branch is a canonical Top-K list: at most topK entries, valid VIDs, finite
// scores, unique VIDs and strictly increasing (distance, VID) order.
TransitionContractError ValidateCanonicalBranch(const std::vector<BasicResult> &branch, std::size_t topK)
{
    if (branch.size() > topK)
    {
        return TransitionContractError::NonCanonicalBranch;
    }

    // VIDs seen so far (thread-local reusable table).
    thread_local FlatIdMap<unsigned char> seen;
    seen.Reset(branch.size());

    // Checking each branch alone keeps a later merge from hiding corruption.
    for (std::size_t i = 0; i < branch.size(); ++i)
    {
        const BasicResult &candidate = branch[i];
        if (candidate.VID < 0 || candidate.VID == MaxSize)
        {
            return TransitionContractError::InvalidVectorID;
        }

        if (!std::isfinite(candidate.Dist))
        {
            return TransitionContractError::NonFiniteScore;
        }

        if (!seen.Emplace(candidate.VID, 1).second || (i != 0 && !CandidateLess(branch[i - 1], candidate)))
        {
            return TransitionContractError::NonCanonicalBranch;
        }
    }

    return TransitionContractError::Success;
}

} // namespace

// Stable name of a contract error for logging.
const char *TransitionContractErrorName(TransitionContractError error)
{
    switch (error)
    {
    case TransitionContractError::Success:
        return "Success";
    case TransitionContractError::InvalidRange:
        return "InvalidRange";
    case TransitionContractError::RangeExtentMismatch:
        return "RangeExtentMismatch";
    case TransitionContractError::WorkLimitExceeded:
        return "WorkLimitExceeded";
    case TransitionContractError::InvalidVectorID:
        return "InvalidVectorID";
    case TransitionContractError::NonFiniteScore:
        return "NonFiniteScore";
    case TransitionContractError::ScoreMismatch:
        return "ScoreMismatch";
    case TransitionContractError::InvalidTopK:
        return "InvalidTopK";
    case TransitionContractError::NonCanonicalBranch:
        return "NonCanonicalBranch";
    }

    return "UnknownTransitionContractError";
}

// Posting row interval normalization: overlaps merge so no source row is evaluated twice.
namespace
{

// Shared body: validates the size and every range (even empty), sorts a copy into `ordered`,
// then merges overlapping/touching ranges of one posting into `out`, dropping empty ones.
// Both are caller scratch; `out` is meaningful only on success.
TransitionContractError NormalizeRanges(const PostingRowRangeList &input, std::size_t maxRanges,
                                        std::vector<PostingRowRange> &ordered, std::vector<PostingRowRange> &out)
{
    if (maxRanges == 0 || input.ranges.size() > maxRanges)
    {
        return TransitionContractError::WorkLimitExceeded;
    }

    // Validate even empty ranges: malformed metadata must not vanish with a zero-width range.
    ordered.assign(input.ranges.begin(), input.ranges.end());
    for (const auto &range : ordered)
    {
        if (range.postingID < 0 || range.postingID == MaxSize || range.beginRow > range.endRow ||
            range.endRow > range.effectiveRows)
        {
            return TransitionContractError::InvalidRange;
        }
    }

    std::sort(ordered.begin(), ordered.end(), [](const PostingRowRange &left, const PostingRowRange &right) {
        if (left.postingID != right.postingID)
        {
            return left.postingID < right.postingID;
        }

        if (left.beginRow != right.beginRow)
        {
            return left.beginRow < right.beginRow;
        }

        return left.endRow < right.endRow;
    });

    out.clear();
    SizeType previousPosting = -1;
    std::uint64_t previousExtent = 0;

    // One sweep: ranges of one CID merge; conflicting extents are errors even when empty.
    for (const auto &range : ordered)
    {
        if (range.postingID == previousPosting && range.effectiveRows != previousExtent)
        {
            return TransitionContractError::RangeExtentMismatch;
        }

        previousPosting = range.postingID;
        previousExtent = range.effectiveRows;

        if (range.beginRow == range.endRow)
        {
            continue;
        }

        if (!out.empty() && out.back().postingID == range.postingID && range.beginRow <= out.back().endRow)
        {
            out.back().endRow = (std::max)(out.back().endRow, range.endRow);
        }
        else
        {
            out.push_back(range);
        }
    }

    return TransitionContractError::Success;
}

} // namespace

// Validates, sorts and merges `input` (see NormalizeRanges); `output` is untouched on error.
TransitionContractError NormalizePostingCoverage(const PostingRowRangeList &input, std::size_t maxRanges,
                                                 PostingRowRangeList &output)
{
    thread_local std::vector<PostingRowRange> ordered;
    PostingRowRangeList normalized;
    const TransitionContractError status = NormalizeRanges(input, maxRanges, ordered, normalized.ranges);
    if (status != TransitionContractError::Success)
    {
        return status;
    }

    output = std::move(normalized);
    return TransitionContractError::Success;
}

// Subtracts GPU-planned row coverage from the CPU-required plan, keeping partial gaps (a CID-only
// difference would lose them). Result: half-open row intervals, at most maxRanges (else
// WorkLimitExceeded); `output` is untouched on error.
TransitionContractError SubtractPostingCoverage(const PostingRowRangeList &required,
                                                const PostingRowRangeList &gpuPlanned, std::size_t maxRanges,
                                                PostingRowRangeList &output)
{
    // Thread-local buffers reused across calls (this runs once per CPU miss query).
    thread_local std::vector<PostingRowRange> ordered;
    thread_local std::vector<PostingRowRange> neededRanges;
    thread_local std::vector<PostingRowRange> coveredRanges;

    TransitionContractError status = NormalizeRanges(required, maxRanges, ordered, neededRanges);
    if (status != TransitionContractError::Success)
    {
        return status;
    }

    status = NormalizeRanges(gpuPlanned, maxRanges, ordered, coveredRanges);
    if (status != TransitionContractError::Success)
    {
        return status;
    }

    // Check the original metadata too: a dropped empty range must not hide a changed extent.
    // The first range of a posting defines its required extent.
    thread_local FlatIdMap<std::uint64_t> requiredExtents;
    requiredExtents.Reset(required.ranges.size());
    for (const auto &range : required.ranges)
    {
        requiredExtents.Emplace(range.postingID, range.effectiveRows);
    }

    for (const auto &range : gpuPlanned.ranges)
    {
        const std::uint64_t *requiredExtent = requiredExtents.Find(range.postingID);
        if (requiredExtent && *requiredExtent != range.effectiveRows)
        {
            return TransitionContractError::RangeExtentMismatch;
        }
    }

    // Logical ranges only; the source may still read the full aligned posting span.
    const std::vector<PostingRowRange> &needed = neededRanges;
    const std::vector<PostingRowRange> &covered = coveredRanges;
    PostingRowRangeList delta;

    // Each covered range adds at most one piece: reserve needed + covered (<= maxRanges).
    delta.ranges.reserve((std::min)(maxRanges, needed.size() + covered.size()));
    std::size_t coveredIndex = 0;

    // Both plans are sorted by CID/start: coveredIndex only moves forward, and `cursor` tracks
    // the still-missing suffix of each need.
    for (const auto &range : needed)
    {
        while (coveredIndex < covered.size() &&
               (covered[coveredIndex].postingID < range.postingID ||
                (covered[coveredIndex].postingID == range.postingID && covered[coveredIndex].endRow <= range.beginRow)))
        {
            ++coveredIndex;
        }

        std::uint64_t cursor = range.beginRow;

        // Only overlapping coverage of this CID can subtract from the current range.
        for (std::size_t i = coveredIndex; i < covered.size(); ++i)
        {
            const auto &resident = covered[i];
            if (resident.postingID != range.postingID)
            {
                break;
            }

            if (resident.beginRow >= range.endRow)
            {
                break;
            }

            if (resident.beginRow > cursor)
            {
                if (delta.ranges.size() == maxRanges)
                {
                    return TransitionContractError::WorkLimitExceeded;
                }

                // Emit the gap before the next covered interval (half-open source rows).
                delta.ranges.push_back(
                    {range.postingID, cursor, resident.beginRow, range.effectiveRows});
            }

            cursor = (std::max)(cursor, (std::min)(resident.endRow, range.endRow));
            if (cursor == range.endRow)
            {
                break;
            }
        }

        // Any suffix not consumed by covered intervals must be evaluated on CPU.
        if (cursor < range.endRow)
        {
            if (delta.ranges.size() == maxRanges)
            {
                return TransitionContractError::WorkLimitExceeded;
            }

            delta.ranges.push_back({range.postingID, cursor, range.endRow, range.effectiveRows});
        }
    }

    output = std::move(delta);
    return TransitionContractError::Success;
}

// Deduplicates `candidates` by VID into a sorted Top-K (padding skipped; duplicate scores must
// match bitwise, or within scoreTolerance). `output` is replaced only on success.
TransitionContractError CanonicalUniqueTopK(const std::vector<BasicResult> &candidates,
                                            const CanonicalTopKLimits &limits, std::vector<BasicResult> &output)
{
    TransitionContractError status = ValidateLimits(limits);
    if (status != TransitionContractError::Success)
    {
        return status;
    }

    if (candidates.size() > limits.maxInputCandidates)
    {
        return TransitionContractError::WorkLimitExceeded;
    }

    // Per-VID value: the score bits under the exact contract, the position in `unique` under the
    // tolerant one (its kept score may be lowered).
    const bool exact = limits.scoreTolerance <= 0.0f;
    std::vector<BasicResult> unique;
    unique.reserve((std::min)(candidates.size(), limits.maxUniqueCandidates));
    thread_local FlatIdMap<std::uint32_t> seen;
    seen.Reset(candidates.size());

    // Validate all candidates before truncation: an inconsistent duplicate fails even if cut.
    for (const auto &candidate : candidates)
    {
        if (IsPadding(candidate.VID))
        {
            continue;
        }

        if (candidate.VID < 0)
        {
            return TransitionContractError::InvalidVectorID;
        }

        if (!std::isfinite(candidate.Dist))
        {
            return TransitionContractError::NonFiniteScore;
        }

        const unsigned int *existing = seen.Find(candidate.VID);
        if (existing)
        {
            if (exact)
            {
                // Exact contract: replica equality is bitwise FP32, not an epsilon comparison.
                if (*existing != ScoreBits(candidate.Dist))
                {
                    return TransitionContractError::ScoreMismatch;
                }

                continue;
            }

            auto &kept = unique[*existing];

            // Tolerant contract (same terms, other order): relative to the larger magnitude,
            // with an absolute floor of scoreTolerance near zero.
            const float scale = (std::max)({1.0f, std::fabs(kept.Dist), std::fabs(candidate.Dist)});
            if (std::fabs(kept.Dist - candidate.Dist) > limits.scoreTolerance * scale)
            {
                return TransitionContractError::ScoreMismatch;
            }

            // Keep the smaller score, independent of which candidate came first.
            if (candidate.Dist < kept.Dist)
            {
                kept.Dist = candidate.Dist;
            }

            continue;
        }

        if (unique.size() == limits.maxUniqueCandidates)
        {
            return TransitionContractError::WorkLimitExceeded;
        }

        seen.Emplace(candidate.VID,
                     exact ? ScoreBits(candidate.Dist) : static_cast<std::uint32_t>(unique.size()));
        unique.push_back(candidate);
    }

    std::sort(unique.begin(), unique.end(), CandidateLess);
    if (unique.size() > limits.topK)
    {
        unique.resize(limits.topK);
    }

    output = std::move(unique);
    return TransitionContractError::Success;
}

// Merges canonical GPU/CPU branches into a unique Top-K after validating each branch.
TransitionContractError MergeCanonicalTopK(const std::vector<BasicResult> &gpu, const std::vector<BasicResult> &cpu,
                                           const CanonicalTopKLimits &limits, std::vector<BasicResult> &output)
{
    TransitionContractError status = ValidateLimits(limits);
    if (status != TransitionContractError::Success)
    {
        return status;
    }

    // Subtraction avoids size_t overflow before allocating the at-most-2K join.
    if (gpu.size() > limits.maxInputCandidates || cpu.size() > limits.maxInputCandidates - gpu.size())
    {
        return TransitionContractError::WorkLimitExceeded;
    }

    status = ValidateCanonicalBranch(gpu, limits.topK);
    if (status != TransitionContractError::Success)
    {
        return status;
    }

    status = ValidateCanonicalBranch(cpu, limits.topK);
    if (status != TransitionContractError::Success)
    {
        return status;
    }

    std::vector<BasicResult> joined;
    joined.reserve(gpu.size() + cpu.size());
    joined.insert(joined.end(), gpu.begin(), gpu.end());
    joined.insert(joined.end(), cpu.begin(), cpu.end());
    return CanonicalUniqueTopK(joined, limits, output);
}

// Records one event; true only for the first report. Also recorded after cancel or a claimed
// response (late physical completions are still accounted).
bool QueryResponseJoinState::CompleteEvent(Event &event, ErrorCode status)
{
    if (event.done)
        return false;
    event.done = true;
    event.status = status;
    return true;
}

// Event notifications (true on the first report); the lookup also records an eligible hit.
bool QueryResponseJoinState::OnLookupComplete(bool eligibleHit, ErrorCode status)
{
    if (!CompleteEvent(m_lookup, status))
        return false;
    m_lookupHit = eligibleHit;
    return true;
}

bool QueryResponseJoinState::OnGpuSearchComplete(ErrorCode status)
{
    return CompleteEvent(m_gpu, status);
}

bool QueryResponseJoinState::OnCpuComplete(ErrorCode status)
{
    return CompleteEvent(m_cpu, status);
}

// Cancels the logical outcome unless already claimed or cancelled (true if this call did);
// outstanding compute/I/O still needs its physical drain.
bool QueryResponseJoinState::RequestCancel()
{
    if (m_cancelled || m_responseTaken)
        return false;
    m_cancelled = true;
    return true;
}

// Pure decision: true with `completion` filled when the request can be answered. Check order:
// cancellation, lookup status, needed-branch failure, missing branch.
bool QueryResponseJoinState::Decide(QueryResponseCompletion &completion) const
{
    completion = QueryResponseCompletion{};

    // The mode is known once the lookup completed.
    if (m_lookup.done)
        completion.mode = m_lookupHit ? QueryRequestMode::FastHit : QueryRequestMode::DemandMiss;

    if (m_cancelled)
    {
        completion.outcome = QueryResponseOutcome::Cancelled;
        completion.error = ErrorCode::ExternalAbort;
        return true;
    }

    if (!m_lookup.done)
        return false;
    if (m_lookup.status != ErrorCode::Success)
    {
        completion.error = m_lookup.status;
        return true;
    }

    // Demand misses wait for the native CPU search, fast hits for the GPU search only.
    const bool needsCpu = completion.mode == QueryRequestMode::DemandMiss;
    const bool needsGpu = completion.mode != QueryRequestMode::DemandMiss;
    if (needsCpu && m_cpu.done && m_cpu.status != ErrorCode::Success)
    {
        completion.error = m_cpu.status;
        return true;
    }

    if (needsGpu && m_gpu.done && m_gpu.status != ErrorCode::Success)
    {
        completion.error = m_gpu.status;
        return true;
    }

    if ((needsCpu && !m_cpu.done) || (needsGpu && !m_gpu.done))
        return false;

    completion.outcome = completion.mode == QueryRequestMode::DemandMiss ? QueryResponseOutcome::CpuDemand
                                                                         : QueryResponseOutcome::GpuOnly;
    return true;
}

// Claims the response once the events satisfy the mode; only the first call claims it, in any
// CPU/GPU report order.
bool QueryResponseJoinState::TryClaimResponse(QueryResponseCompletion &completion)
{
    if (m_responseTaken)
        return false;
    QueryResponseCompletion ready;
    if (!Decide(ready))
        return false;

    m_responseTaken = true;
    m_completion = ready;
    completion = ready;
    return true;
}

} // namespace RVECTOR
} // namespace SPTAG
