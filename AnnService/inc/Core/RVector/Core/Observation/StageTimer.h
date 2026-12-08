#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>

namespace SPTAG::RVECTOR
{
// Monotonic steady-clock time in nanoseconds.
inline std::uint64_t QueryCacheSteadyNowNs() noexcept
{
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

// Defined in ObservationCounters.h.
struct ObservationCollector;

// Scope guard that, when enabled, adds its elapsed steady-clock ns to `sum` and one sample to
// `count` on destruction (also on exception unwind). A disabled timer reads no clock and updates
// nothing. Overlapping scopes make sums neither latency nor exclusive CPU time. The counters must
// outlive the timer.
class StageTimer
{
  public:
    // Times into the caller's counters `sum` and `count` when `enabled` is true.
    StageTimer(bool enabled, std::atomic<std::uint64_t> &sum, std::atomic<std::uint64_t> &count) noexcept
        : sum_(enabled ? &sum : nullptr), count_(&count)
    {
        if (sum_)
            start_ = Clock::now();
    }

    // Times into one (Ns, Count) pair of the non-null collector when its timingEnabled is set.
    // Defined in ObservationCounters.h.
    StageTimer(const std::shared_ptr<ObservationCollector> &observation,
                         std::atomic<std::uint64_t> ObservationCollector::*sum,
                         std::atomic<std::uint64_t> ObservationCollector::*count) noexcept;

    // An enabled timer adds the elapsed nanoseconds (when positive) and one sample.
    ~StageTimer()
    {
        if (!sum_)
            return;

        const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start_).count();
        if (elapsed > 0)
            sum_->fetch_add(static_cast<std::uint64_t>(elapsed), std::memory_order_relaxed);
        count_->fetch_add(1, std::memory_order_relaxed);
    }

    StageTimer(const StageTimer &) = delete;
    StageTimer &operator=(const StageTimer &) = delete;

  private:
    using Clock = std::chrono::steady_clock;

    // A null sum_ marks a disabled timer; count_ is used only when sum_ is set.
    std::atomic<std::uint64_t> *sum_ = nullptr;
    std::atomic<std::uint64_t> *count_ = nullptr;
    Clock::time_point start_;
};
} // namespace SPTAG::RVECTOR
