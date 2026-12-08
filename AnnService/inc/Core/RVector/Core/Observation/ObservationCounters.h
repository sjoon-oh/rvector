// Runtime-wide query cache counters (relaxed atomics) and optional stage timers.
#pragma once

#include "inc/Core/RVector/Core/Observation/StageTimer.h"

#include <memory>
#include <sstream>

namespace SPTAG::RVECTOR
{
// Lifetime counters of one runtime; relaxed atomics, never used for synchronization.
// Stage durations may overlap or nest and are not end-to-end latency.
struct ObservationCollector
{
    // Enables stage timers (counters are always on); set before workers start, never after.
    bool timingEnabled = false;

    // One zero-initialised atomic per ObservationCounters.def entry; name = diagnostics key.
#define QUERY_CACHE_OBSERVATION_COUNTER(field, unit, summary, description)                        \
    std::atomic<std::uint64_t> field{0};
#include "inc/Core/RVector/Core/Observation/ObservationCounters.def"
#undef QUERY_CACHE_OBSERVATION_COUNTER

    // One-line key=value dump: timing_enabled, then every counter in .def order.
    std::string Diagnostics() const
    {
        std::ostringstream output;
        output << "timing_enabled=" << timingEnabled;
#define QUERY_CACHE_OBSERVATION_COUNTER(field, unit, summary, description)                        \
    output << " " #field "=" << field.load(std::memory_order_relaxed);
#include "inc/Core/RVector/Core/Observation/ObservationCounters.def"
#undef QUERY_CACHE_OBSERVATION_COUNTER
        return output.str();
    }
};

// Pointer to one counter member of the collector.
using QueryCacheObservationCounter = std::atomic<std::uint64_t> ObservationCollector::*;

// Every QueryCache part requires a non-null collector at construction and keeps a reference to
// it, so the helpers below update it without a null check.

// Adds value to a cumulative counter.
inline void Observe(const std::shared_ptr<ObservationCollector> &observation, QueryCacheObservationCounter counter,
                    std::uint64_t value = 1) noexcept
{
    (observation.get()->*counter).fetch_add(value, std::memory_order_relaxed);
}

// Overwrites a latest-value field (not a cumulative counter).
inline void ObserveLatest(const std::shared_ptr<ObservationCollector> &observation,
                          QueryCacheObservationCounter field, std::uint64_t value) noexcept
{
    (observation.get()->*field).store(value, std::memory_order_relaxed);
}

// Times into the (Ns, Count) pair `sum`, `count` only when timingEnabled is set; otherwise it
// reads no clock. Keeps raw counter pointers, so the collector must outlive the timer.
inline StageTimer::StageTimer(
    const std::shared_ptr<ObservationCollector> &observation, QueryCacheObservationCounter sum,
    QueryCacheObservationCounter count) noexcept
    : sum_(observation->timingEnabled ? &(observation.get()->*sum) : nullptr),
      count_(&(observation.get()->*count))
{
    if (sum_)
        start_ = Clock::now();
}

// RAII attempt record: counts an attempt now, then on destruction a completion if Complete()
// was called, otherwise a failure (also when an exception unwinds).
class ObservationAttempt
{
  public:
    ObservationAttempt(std::shared_ptr<ObservationCollector> observation,
                                 QueryCacheObservationCounter attempts, QueryCacheObservationCounter completed,
                                 QueryCacheObservationCounter failed)
        : observation_(std::move(observation)), completed_(completed), failed_(failed)
    {
        Observe(observation_, attempts);
    }

    ~ObservationAttempt()
    {
        Observe(observation_, complete_ ? completed_ : failed_);
    }

    void Complete() noexcept
    {
        complete_ = true;
    }

    ObservationAttempt(const ObservationAttempt &) = delete;
    ObservationAttempt &operator=(const ObservationAttempt &) = delete;

  private:
    std::shared_ptr<ObservationCollector> observation_;
    QueryCacheObservationCounter completed_, failed_;
    bool complete_ = false;
};
} // namespace SPTAG::RVECTOR
