// Dispatcher time accounting records of the QueryCache service: sections, names and sums.
#pragma once

#include <cstddef>
#include <cstdint>

namespace SPTAG
{
namespace RVECTOR
{
namespace service_detail
{

enum class ServiceDispatchSection : std::size_t
{
    Pass,       // One loop pass without the idle wait (= busy time).
    Wait,       // Idle wait at the end of a pass (at most 100 us).
    PollGpu,    // Draining GPU early notices and final completions.
    Responses,  // RespondRow + PublishResponses of SettleBatch.
    Promotions, // PromoteRow of SettleBatch.
    Retire,     // Retiring finished batches.
    Count
};

constexpr const char *DispatchSectionName(ServiceDispatchSection section) noexcept
{
    // Same order as ServiceDispatchSection.
    constexpr const char *names[] = {
        "Pass",
        "Wait",
        "PollGpu",
        "Responses",
        "Promotions",
        "Retire",
    };

    static_assert(sizeof(names) / sizeof(names[0]) == static_cast<std::size_t>(ServiceDispatchSection::Count),
                  "DispatchSectionName must name every ServiceDispatchSection");
    return names[static_cast<std::size_t>(section)];
}

// Summed nanoseconds and number of measured scopes of one section (dispatcher only).
struct ServiceDispatchTimer
{
    std::uint64_t ns = 0;
    std::uint64_t count = 0;
};

} // namespace service_detail
} // namespace RVECTOR
} // namespace SPTAG
