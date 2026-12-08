#include "inc/Core/RVector/Pipeline/CpuSearchPipeline.h"
#include "inc/Core/RVector/Core/Observation/StageTimer.h"

#include <sstream>
#include <stdexcept>
#include <thread>

// Cooperative CPU search: each worker's CpuSearchWindow resumes up to N tasks round-robin, so
// one query's I/O wait overlaps another's CPU work.
namespace SPTAG::RVECTOR
{
namespace
{
// Raises `peak` to `value` if larger (lock-free maximum).
void RaisePeak(std::atomic<std::uint64_t> &peak, std::uint64_t value) noexcept
{
    std::uint64_t previous = peak.load(std::memory_order_relaxed);
    while (previous < value && !peak.compare_exchange_weak(previous, value, std::memory_order_relaxed))
    {
    }
}
} // namespace

// Formats every counter as ` cpu_pipeline_<name>=<value>` for logging.
std::string CpuSearchPipelineStats::Diagnostics() const
{
    std::ostringstream out;
#define FIELD(name) out << " cpu_pipeline_" #name "=" << name.load(std::memory_order_relaxed)
    FIELD(active);
    FIELD(peakActive);
    FIELD(peakPerWorker);
    FIELD(admitted);
    FIELD(completed);
    FIELD(failed);
    FIELD(resumeNs);
    FIELD(idleNs);
#undef FIELD
    return out.str();
}

// Window of at most `maximum` tasks; `stats` is shared by all windows and must not be null.
CpuSearchWindow::CpuSearchWindow(std::size_t maximum, std::shared_ptr<CpuSearchPipelineStats> stats)
    : maximum_(maximum), stats_(std::move(stats))
{
    if (!maximum_ || !stats_)
        throw std::invalid_argument("CPU search window needs a positive per-worker limit");

    tasks_.reserve(maximum_);
}

// Cancels and drains the remaining tasks so accepted I/O finishes before the tasks are destroyed.
CpuSearchWindow::~CpuSearchWindow()
{
    Cancel();
    while (!Empty())
        if (!Progress())
            std::this_thread::sleep_for(std::chrono::microseconds(30));
}

bool CpuSearchWindow::HasRoom() const noexcept
{
    return tasks_.size() < maximum_;
}

bool CpuSearchWindow::Empty() const noexcept
{
    return tasks_.empty();
}

std::size_t CpuSearchWindow::Size() const noexcept
{
    return tasks_.size();
}

// Takes ownership of a task and updates the counters; throws if the window is full.
void CpuSearchWindow::Admit(std::unique_ptr<CpuSearchTask> task)
{
    if (!task || !HasRoom())
        throw std::logic_error("CPU search worker capacity exceeded");

    tasks_.push_back(std::move(task));

    ++stats_->admitted;
    RaisePeak(stats_->peakActive, stats_->active.fetch_add(1) + 1);
    RaisePeak(stats_->peakPerWorker, tasks_.size());
}

// Resumes every task once; true if any advanced or finished. Done tasks are removed and
// counted (as failed if not Success).
bool CpuSearchWindow::Progress() noexcept
{
    bool progressed = false;
    const std::uint64_t started = QueryCacheSteadyNowNs();
    for (std::size_t index = 0; index < tasks_.size();)
    {
        auto &task = tasks_[index];

        // A task waiting for I/O returns at once, so the next task's CPU step overlaps it.
        progressed = task->Advance() || progressed;

        if (task->State() == CpuSearchState::Done)
        {
            ++stats_->completed;
            if (task->Status() != ErrorCode::Success)
                ++stats_->failed;
            --stats_->active;

            // Tasks never migrate between workers; erasing moves only the pointers.
            tasks_.erase(tasks_.begin() + index);
            progressed = true;
        }
        else
            ++index;
    }

    stats_->resumeNs.fetch_add(QueryCacheSteadyNowNs() - started, std::memory_order_relaxed);
    return progressed;
}

// Asks every task to cancel; a task leaves the window only when Progress observes it Done.
void CpuSearchWindow::Cancel() noexcept
{
    for (auto &task : tasks_)
        task->Cancel();
}

} // namespace SPTAG::RVECTOR
