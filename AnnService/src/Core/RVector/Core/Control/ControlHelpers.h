// Control helpers without Control state: checked byte arithmetic, atomic maximum, config check.
#pragma once

#include "inc/Core/RVector/Posting/CheckedArithmetic.h"
#include "inc/Core/RVector/Core/Control.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace SPTAG
{
namespace RVECTOR
{

namespace control_detail
{

// Overflow-checked uint64 addition for byte accounting; throws std::invalid_argument.
inline std::uint64_t Add(std::uint64_t left, std::uint64_t right)
{
    return CheckedAddOrThrow<std::invalid_argument>(left, right, "QueryCache control byte overflow");
}

// Overflow-checked uint64 multiplication for byte accounting (throws on overflow).
inline std::uint64_t Multiply(std::uint64_t left, std::uint64_t right)
{
    return CheckedMultiplyOrThrow<std::invalid_argument>(left, right, "QueryCache control byte overflow");
}

// Lock-free running maximum (relaxed order) for peak gauges updated by several threads.
inline void MaxAtomic(std::atomic<std::uint64_t> &target, std::uint64_t value) noexcept
{
    std::uint64_t previous = target.load(std::memory_order_relaxed);
    while (value > previous && !target.compare_exchange_weak(previous, value, std::memory_order_relaxed))
    {
    }
}

// Throws std::invalid_argument on out-of-range limits or a missing channel or collector;
// passes the collector on to the residency configuration.
inline ControlConfig Validate(ControlConfig config)
{
    if (!IsValidQueryCacheRadiusPolicy(config.radiusPolicy) ||
        !std::isfinite(config.fixedRadiusSquared) ||
        config.fixedRadiusSquared < 0 ||
        config.publishRows < 1 ||
        config.snapshotRestoreGroupRows < 1 || config.snapshotRestoreGroupRows > 65534 ||

        // Demand Push is always on: it needs its channel and bounded limits.
        !config.demandChannel || !config.demandPushQueueCapacity || config.demandPushQueueCapacity > 1048576 ||
        config.demandPushCandidateCapacity > 1048576 ||
        config.publishRows > config.residency.maxRows)
        throw std::invalid_argument("Invalid QueryCache control capacities or quality policy");

    // Required: Control and its residency update the shared collector without a null check.
    if (!config.observation)
        throw std::invalid_argument("QueryCache control: observation collector required");

    config.residency.observation = config.observation;
    return config;
}

} // namespace control_detail

} // namespace RVECTOR
} // namespace SPTAG
