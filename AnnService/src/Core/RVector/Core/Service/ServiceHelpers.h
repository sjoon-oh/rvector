// Inline helpers shared by the Service sources: checked budget arithmetic, deterministic
// sampling, branch/coverage validation and the service-thread marker.
#pragma once

#include "inc/Core/RVector/Core/Service.h"
#include "inc/Core/RVector/Core/BoundedQueue.h"
#include "inc/Core/RVector/Core/PendingQueue.h"
#include "inc/Core/RVector/Core/Promotion/PromotionBudget.h"
#include "inc/Core/RVector/Core/Observation/StageTimer.h"
#include "inc/Core/RVector/Posting/CheckedArithmetic.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <exception>
#include <limits>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <unordered_set>
#include <utility>

namespace SPTAG
{
namespace RVECTOR
{
namespace service_detail
{
// Overflow-checked uint64 add/multiply for host budgets; they throw std::overflow_error.
inline std::uint64_t Add(std::uint64_t a, std::uint64_t b)
{
    return CheckedAddOrThrow<std::overflow_error>(a, b, "QueryCache host budget overflow");
}

inline std::uint64_t Multiply(std::uint64_t a, std::uint64_t b)
{
    return CheckedMultiplyOrThrow<std::overflow_error>(a, b, "QueryCache host budget overflow");
}

// SplitMix64-style 64-bit mixer for the deterministic sampling below.
inline std::uint64_t Mix(std::uint64_t x)
{
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Deterministic Bernoulli draw: depends only on (nonce, rowIndex, seed, salt); different salts
// give independent draws. The top 53 bits form a uniform double in [0, 1).
inline bool Sample(std::uint64_t nonce, int rowIndex, std::uint64_t seed, std::uint64_t salt,
                   double probability)
{
    const std::uint64_t bits = Mix(nonce ^ Mix(static_cast<std::uint64_t>(rowIndex)) ^ seed ^ salt);
    const double uniform = static_cast<double>(bits >> 11) * 0x1.0p-53;
    return uniform < probability;
}

// Throws std::runtime_error naming the operation for any error other than Success.
inline void Contract(TransitionContractError error, const char *operation)
{
    if (error != TransitionContractError::Success)
        throw std::runtime_error(std::string(operation) + ": " + TransitionContractErrorName(error));
}

// Validates one Top-K branch of at most K entries (padding VID < 0 only at the tail);
// returns the valid entries after the canonical merge check.
inline std::vector<BasicResult> ValidBranch(const std::vector<BasicResult> &input, int k)
{
    if (input.size() > static_cast<std::size_t>(k))
        throw std::runtime_error("CPU/GPU Top-K branch exceeded K");

    std::vector<BasicResult> valid;
    valid.reserve(input.size());
    bool padding = false;

    // A valid VID after padding would make the Top-K shape ambiguous.
    for (const auto &result : input)
    {
        if (result.VID < 0)
        {
            padding = true;
            continue;
        }

        if (padding)
            throw std::runtime_error("Top-K padding appears before a valid candidate");
        valid.push_back(result);
    }

    // Merge with an empty branch: enforces sorted, unique, finite and within K.
    std::vector<BasicResult> checked;
    Contract(MergeCanonicalTopK(
                 valid, {},
                 {static_cast<std::size_t>(k), static_cast<std::size_t>(k) * 2, static_cast<std::size_t>(k) * 2},
                 checked),
             "canonical branch validation");
    return checked;
}

// The notice must carry its epoch's coverage mirror (throws std::runtime_error if not).
inline const GpuCoverage &CheckCoverageMirror(const GpuResidentNotice &notice)
{
    const std::shared_ptr<const GpuCoverage> &mirror = notice.coverage;
    if (!mirror)
        throw std::runtime_error("QueryCache notice has no coverage mirror");
    return *mirror;
}

// O(1) check of one selected row: generation seen by the lookup, active, query inside the
// radius, candidate span in range. Throws std::runtime_error otherwise.
inline void CheckNearSelectedRow(const GpuCoverage &mirror, const GpuNearSelection &selection)
{
    if (std::size_t(selection.row) >= mirror.rows.size())
        throw std::runtime_error("QueryCache notice has invalid selected row");
    const auto &descriptor = mirror.rows[selection.row];

    // Candidate and segment offsets are row-local, so a selected row needs its own row data.
    if (std::size_t(selection.row) >= mirror.rowData.size() || !mirror.rowData[selection.row])
        throw std::runtime_error("Missing selected row-local coverage");
    const GpuCacheRowData &local = *mirror.rowData[selection.row];
    const std::vector<GpuResidentCandidate> &candidates = local.candidates;

    if (descriptor.generation != selection.generation || !descriptor.active ||
        selection.distance > descriptor.radiusSquared || descriptor.firstCandidate > candidates.size() ||
        descriptor.candidateCount > candidates.size() - descriptor.firstCandidate)
        throw std::runtime_error("QueryCache notice selected identity/gate mismatch");
}

// Checks that row `rowIndex` of a notice refers to still-valid selected cache rows.
// O(selected rows) <= Top-M, so every hit row can afford it; throws on a mismatch.
inline void ValidateGpuCoverageIdentity(const GpuResidentNotice &notice, int rowIndex)
{
    const GpuCoverage &mirror = CheckCoverageMirror(notice);
    for (const auto &selection : NearSelectedCacheRows(notice, rowIndex))
        CheckNearSelectedRow(mirror, selection);
}

// The owning Impl on a service worker/dispatcher thread, else nullptr; Stop() uses it to
// refuse draining from the service's own threads.
inline thread_local const void *activeQueryCacheWorker = nullptr;
} // namespace service_detail
} // namespace RVECTOR
} // namespace SPTAG
