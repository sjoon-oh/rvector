// Admission control for promotion work: a shared budget of rows, jobs and bytes, as RAII leases.
#ifndef SPTAG_QUERY_CACHE_PROMOTION_BUDGET_H
#define SPTAG_QUERY_CACHE_PROMOTION_BUDGET_H

#include <cstddef>
#include <cstdint>
#include <memory>

namespace SPTAG
{
namespace RVECTOR
{

// Normalization input. cacheRows 0 disables promotion; preparedRows, captureJobs or
// backgroundJobs <= 0 and candidateRows -1 mean automatic.
struct PromotionLimitRequest
{
    std::size_t cacheRows = 0;

    // Fraction of cacheRows that may be promoted in one window, in (0, 1].
    double ratio = 0.2;

    // workers * activePerWorker is the number of CPU preparation slots.
    std::size_t workers = 1;
    std::size_t activePerWorker = 1;

    std::int64_t preparedRows = 0;
    std::int64_t captureJobs = 0;
    std::int64_t backgroundJobs = 0;
    std::int64_t candidateRows = -1;
};

// Normalized limits; windowRows, captureJobs and backgroundJobs are each at most 4096.
struct PromotionLimits
{
    // Rows requested by ratio before the 4096 clamp.
    std::uint64_t requestedRows = 0;

    // Rows allowed in flight in one promotion window.
    std::size_t windowRows = 0;
    std::size_t captureJobs = 0;
    std::size_t backgroundJobs = 0;
    std::size_t candidateRows = 0;

    // workers * activePerWorker.
    std::size_t cpuSearchSlots = 0;

    // True when windowRows was reduced below requestedRows.
    bool clamped = false;
};

// A zero cache gives all-zero limits. Throws on invalid options or overflow, before allocating.
PromotionLimits NormalizeQueryCachePromotionLimits(const PromotionLimitRequest &request);

// Outcome of TryAcquire: Acquired, or why the request was denied.

enum class PromotionAdmission
{
    Acquired,
    Disabled,
    WindowLimit,
    CaptureLimit,
    BackgroundLimit,
    ByteLimit,
    TooLarge,
    Contention,
    InvalidInput
};

// Absolute limits enforced by PromotionBudget.

struct PromotionBudgetConfig
{
    std::size_t windowRows = 0;
    std::size_t captureJobs = 0;
    std::size_t backgroundJobs = 0;
    std::uint64_t segmentBytes = 0;
};

// Budget counters: current usage, peak* high-water marks, granted (Demand Push) admissions and
// busy-gate denials. Other denials are only returned by TryAcquire, not counted.

struct PromotionBudgetStats
{
    std::uint64_t windowRows = 0;
    std::uint64_t captureJobs = 0;
    std::uint64_t backgroundJobs = 0;
    std::uint64_t segmentBytes = 0;

    std::uint64_t peakWindowRows = 0;
    std::uint64_t peakCaptureJobs = 0;
    std::uint64_t peakSegmentBytes = 0;

    std::uint64_t acquiredBackground = 0;
    std::uint64_t deniedContention = 0;
};

struct PromotionBudgetState;

// Move-only RAII holder of TryAcquire credits. Each can be returned alone; Complete() or the
// destructor returns the rest. The shared state outlives the budget handle.

class PromotionLease
{
  public:
    PromotionLease() noexcept = default;
    ~PromotionLease();
    PromotionLease(PromotionLease &&other) noexcept;
    PromotionLease &operator=(PromotionLease &&other) noexcept;

    PromotionLease(const PromotionLease &) = delete;
    PromotionLease &operator=(const PromotionLease &) = delete;

    // True when the lease holds credits.
    explicit operator bool() const noexcept;

    // Methods need exclusive ownership (idempotent, not thread-safe). A worker returns credits
    // before its release-store completion; Control acquires that state before settling.
    void ReleaseCapture() noexcept;
    void ReleaseWindow() noexcept;

    // Returns every remaining credit; bytes split off to buffers stay with their owners.
    void Complete() noexcept;

    // Moves `bytes` to a shared owner whose last copy returns them, even after the lease or
    // Service is gone. Allocation failure leaves this lease's reservation unchanged.
    std::shared_ptr<const void> SplitBytes(std::uint64_t bytes);

  private:
    friend class PromotionBudget;

    std::shared_ptr<PromotionBudgetState> m_state;

    // Segment bytes not yet split off to buffer owners.
    std::uint64_t m_unsplitBytes = 0;

    bool m_window = false;

    bool m_capture = false;
    bool m_background = false;
};

// Thread-safe multi-resource admission gate; every lease comes from TryAcquire.

class PromotionBudget
{
  public:
    explicit PromotionBudget(PromotionBudgetConfig config);

    // Nonblocking; one atomic gate makes the whole check indivisible (no allocation or I/O inside).
    PromotionAdmission TryAcquire(std::uint64_t bytes, PromotionLease &out) noexcept;

    PromotionBudgetStats Snapshot() const noexcept;

    // Overrides the segment byte limit for later admissions (0 restores it). Only for snapshot
    // restore, which runs with no search admitted; bytes already charged stay charged.
    void SetSegmentByteLimit(std::uint64_t bytes) noexcept;

  private:
    std::shared_ptr<PromotionBudgetState> m_state;
};

} // namespace RVECTOR
} // namespace SPTAG

#endif // SPTAG_QUERY_CACHE_PROMOTION_BUDGET_H
