// Cooperative CPU search scheduling: a worker keeps a bounded window of search tasks and resumes
// them in turn so one query's I/O wait overlaps another query's CPU work.
#pragma once

#include "inc/Core/Common.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace SPTAG::RVECTOR
{

// CpuSearchTask stages: Route (posting plan), Submitting (issuing I/O), WaitIO, Score, Done.
enum class CpuSearchState
{
    Route,
    Submitting,
    WaitIO,
    Score,
    Done
};

// One resumable query, driven only by its admitting worker's window. Advance must never leave a
// borrowed stack reference or TLS binding alive while another query is resumed.
class CpuSearchTask
{
  public:
    virtual ~CpuSearchTask() = default;

    // Runs one step without blocking; returns true when it made progress.
    virtual bool Advance() noexcept = 0;

    virtual void Cancel() noexcept = 0;

    virtual CpuSearchState State() const noexcept = 0;

    virtual ErrorCode Status() const noexcept = 0;
};

// Counters shared by all windows. resumeNs and idleNs are nanoseconds.
struct CpuSearchPipelineStats
{
    std::atomic<std::uint64_t> active{0}, peakActive{0}, peakPerWorker{0};
    std::atomic<std::uint64_t> admitted{0}, completed{0}, failed{0};
    std::atomic<std::uint64_t> resumeNs{0}, idleNs{0};

    // Formats all counters as ' cpu_pipeline_<name>=<value>' text.
    std::string Diagnostics() const;
};

// Task window of one QueryCache CPU worker; owns no threads.
class CpuSearchWindow
{
  public:
    CpuSearchWindow(std::size_t maximum, std::shared_ptr<CpuSearchPipelineStats> stats);

    ~CpuSearchWindow();

    // True when another task can be admitted.
    bool HasRoom() const noexcept;
    bool Empty() const noexcept;

    // Takes ownership; throws std::logic_error if the window is full or the task is null.
    void Admit(std::unique_ptr<CpuSearchTask> task);

    bool Progress() noexcept;

    void Cancel() noexcept;

    std::size_t Size() const noexcept;

  private:
    std::size_t maximum_;

    // Tasks in admission order.
    std::vector<std::unique_ptr<CpuSearchTask>> tasks_;
    std::shared_ptr<CpuSearchPipelineStats> stats_;
};

} // namespace SPTAG::RVECTOR
