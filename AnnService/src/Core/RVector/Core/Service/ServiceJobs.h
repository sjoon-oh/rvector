// Job records of the QueryCache service: CPU-pool work units and delayed promotion candidates.
#pragma once

#include "src/Core/RVector/Core/Service/ServiceRow.h"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string_view>
#include <type_traits>
#include <variant>
#include <vector>

namespace SPTAG
{
namespace RVECTOR
{
namespace service_detail
{

// The three kinds of CPU-pool work are namespace-level so std::variant sees their default member
// initializers as complete.

// Route and evaluation of one row. The job retains the batch, so the row outlives completion;
// the row's mode is written once in Lookup, before any CPU job of the row is queued.
struct ServiceCpuRowJob
{
    std::shared_ptr<ServiceBatch> batch;
    int rowIndex = 0;
};

// A Demand Push preparation. `backgroundDebt` is the selecting worker's background-window counter
// (null until selected); the worker keeps it alive until its window drains.
struct ServiceCpuDemandJob
{
    std::shared_ptr<DemandPreparationTicket> ticket;
    std::size_t *backgroundDebt = nullptr;
};

// One router call for every row of `batch`; the worker fills `packet` before posting completion.
struct ServiceCpuBatchRouteJob
{
    std::shared_ptr<ServiceBatch> batch;
    std::shared_ptr<const GpuRoutePacket> packet;
};

// One unit of CPU-pool work: queued on a job ring, run by Worker, posted back on the
// completion ring for PollCpu.
struct ServiceCpuJob
{
    using Row = ServiceCpuRowJob;
    using Demand = ServiceCpuDemandJob;
    using BatchRoute = ServiceCpuBatchRouteJob;

    // Row comes first, so a default-constructed job is an empty row job.
    std::variant<Row, Demand, BatchRoute> work;

    ServiceCpuJob() = default;
    template <typename Kind> explicit ServiceCpuJob(Kind kind) : work(std::move(kind))
    {
    }

    ServiceCpuJob(const ServiceCpuJob &) = default;
    ServiceCpuJob(ServiceCpuJob &&) noexcept = default;
    ServiceCpuJob &operator=(ServiceCpuJob &&) noexcept = default;

    // The job rings require a nothrow copy; std::variant's copy assignment is not declared
    // noexcept here, so the job declares it (every kind is checked below).
    ServiceCpuJob &operator=(const ServiceCpuJob &other) noexcept
    {
        static_assert(std::is_nothrow_copy_constructible<Row>::value &&
                          std::is_nothrow_copy_constructible<Demand>::value &&
                          std::is_nothrow_copy_constructible<BatchRoute>::value &&
                          std::is_nothrow_copy_assignable<Row>::value &&
                          std::is_nothrow_copy_assignable<Demand>::value &&
                          std::is_nothrow_copy_assignable<BatchRoute>::value,
                      "Every CPU job kind must copy without throwing");

        work = other.work;
        return *this;
    }
};

// A completed DemandMiss waiting in the dispatcher's bounded, deduplicated TTL queue before it
// is offered to Control. sourceBatch is the batch nonce for the per-batch quota.
struct ServiceCandidate
{
    std::shared_ptr<const ServiceRowQuery> rowQuery;
    std::shared_ptr<const PostingSearchData> searchData;
    std::uint64_t nonce = 0;
    std::chrono::steady_clock::time_point offered;
    std::uint64_t sourceBatch = 0;
};

// Duplicate key of a waiting candidate: head capacity, k, value type, dimension and query bytes.
struct ServiceCandidateKeyHash
{
    std::size_t operator()(const std::shared_ptr<const ServiceRowQuery> &rowQuery) const noexcept
    {
        const SearchSettings &settings = rowQuery->settings;
        const QueryBlock &query = *rowQuery->query;

        // Boost-style combine of the field hashes.
        std::size_t seed = std::hash<std::string_view>{}(std::string_view(
            reinterpret_cast<const char *>(query.values.data()), query.values.size()));
        const auto mix = [&seed](std::uint64_t value) {
            seed ^= std::hash<std::uint64_t>{}(value) + 0x9e3779b97f4a7c15ULL + (seed << 6) +
                    (seed >> 2);
        };

        mix(static_cast<std::uint64_t>(query.valueType));
        mix(static_cast<std::uint64_t>(query.dimension));
        mix(static_cast<std::uint64_t>(settings.headCapacity));
        mix(static_cast<std::uint64_t>(settings.k));
        return seed;
    }
};

struct ServiceCandidateKeyEqual
{
    bool operator()(const std::shared_ptr<const ServiceRowQuery> &left,
                    const std::shared_ptr<const ServiceRowQuery> &right) const noexcept
    {
        const SearchSettings &a = left->settings;
        const SearchSettings &b = right->settings;
        const QueryBlock &x = *left->query;
        const QueryBlock &y = *right->query;
        return a.headCapacity == b.headCapacity && a.k == b.k &&
               x.valueType == y.valueType && x.dimension == y.dimension && x.values == y.values;
    }
};

} // namespace service_detail
} // namespace RVECTOR
} // namespace SPTAG
