// Internal declarations of the QueryCache runtime (Core/Runtime.h). Impl members are defined in
// Runtime.cpp, RuntimeBudget.cpp, RuntimeStart.cpp and RuntimeObservation.cpp; only those files,
// RuntimeConfigDump.cpp and RuntimeConfigBuilder.cpp include this header.
#pragma once

#include "inc/Core/RVector/Core/Runtime.h"
#include "inc/Core/RVector/HeadMatrix/HeadMatrixRouter.h"
#include "inc/Core/RVector/Posting/CheckedArithmetic.h"
#include "inc/Core/RVector/Posting/PostingSource.h"
#include "inc/Core/RVector/Core/BatchWindow.h"
#include "inc/Helper/Logging.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <shared_mutex>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <utility>

namespace SPTAG
{
namespace RVECTOR
{
namespace runtime_detail
{

// Overflow-checked uint64 add and multiply for budget arithmetic; throw std::overflow_error.
inline std::uint64_t Add(std::uint64_t left, std::uint64_t right)
{
    return CheckedAddOrThrow<std::overflow_error>(left, right, "QueryCache runtime byte budget overflow");
}

inline std::uint64_t Multiply(std::uint64_t left, std::uint64_t right)
{
    return CheckedMultiplyOrThrow<std::overflow_error>(left, right, "QueryCache runtime byte budget overflow");
}

// Cancels accepted siblings on any unsuccessful exit. The token is private to the call, so a
// failure never mutates a caller-owned token.
class BatchCancellationGuard
{
  public:
    explicit BatchCancellationGuard(std::shared_ptr<std::atomic<bool>> token) : token_(std::move(token))
    {
    }

    ~BatchCancellationGuard()
    {
        if (!committed_)
            token_->store(true, std::memory_order_release);
    }

    // Marks the call successful so the destructor leaves the token untouched.
    void Commit() noexcept
    {
        committed_ = true;
    }

  private:
    std::shared_ptr<std::atomic<bool>> token_;
    bool committed_ = false;
};

} // namespace runtime_detail

// Makes the helpers visible to the runtime sources.
using namespace runtime_detail;

// Effective-configuration lines, one per section, '\n'-separated; Initialize logs them once per
// start. The same options always give the same lines.
std::string FormatQueryCacheEffectiveConfig(const RVectorRuntimeConfig &config);

// Private state of RVectorRuntime: filled by Initialize(), stopped exactly once by Stop().
class RVectorRuntime::Impl
{
  public:
    explicit Impl(RVectorRuntimeConfig options) : config(std::move(options))
    {
    }

    RVectorRuntimeBudget Preflight() const;

    void Initialize(std::shared_ptr<VectorIndex> head,
                    std::shared_ptr<const IPostingSource> source);

    void StartService();

    PostingShutdownReport Stop() noexcept;

    // Complete configuration and the device budget from Preflight().
    RVectorRuntimeConfig config;
    RVectorRuntimeBudget budget;
    std::shared_ptr<const IPostingSource> sourceSnapshot;

    // Owned components; the GPU backend is kept until StartService() hands it to the Service.
    std::shared_ptr<CpuEvaluator> cpu;
    std::shared_ptr<Control> control;
    std::shared_ptr<DemandPreparationChannel> demandChannel;
    std::unique_ptr<IGpuResident> deferredBackend;

    // Set once by StartService() during Initialize(); never reset. Readers null-check it as the
    // "Service exists" guard.
    std::unique_ptr<Service> service;

    // Restore gate: held shared per SearchBatch, exclusively by a snapshot restore. A restore is
    // allowed only before the first search (searchServed), so restored and searched rows never
    // mix. searchesWaitedForRestore counts searches that found the gate taken.
    std::shared_mutex searchGate;
    std::atomic<bool> searchServed{false};
    std::atomic<std::uint64_t> searchesWaitedForRestore{0};

    // accepting: admission open; stopped: Stop() finished. The counters feed Stats().
    std::atomic<bool> accepting{true};
    std::atomic<bool> stopped{false};
    std::atomic<std::uint64_t> searchBatchSucceededCount{0}, searchBatchSucceededQueries{0};

    // Guards the one-time shutdown and the recorded report.
    mutable std::mutex shutdownMutex;
    PostingShutdownReport shutdown;
};

} // namespace RVECTOR
} // namespace SPTAG
