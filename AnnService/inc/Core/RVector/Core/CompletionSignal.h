// Completion signal shared by the chunks of one QueryCache caller: the service bumps a counter
// after settling a chunk's promise, and the caller sleeps until the counter moves past the value
// it read before its last scan of the futures.
#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>

namespace SPTAG::RVECTOR
{

class CompletionSignal
{
  public:
    // Service dispatcher: called right after a chunk's promise was settled.
    void Notify()
    {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            ++settled_;
        }

        changed_.notify_all();
    }

    // Caller: settled chunks so far. Read it BEFORE scanning the futures.
    std::uint64_t Settled() const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        return settled_;
    }

    // Caller: sleeps until more than `seen` chunks settled or `bound` passes.
    void WaitPast(std::uint64_t seen, std::chrono::microseconds bound) const
    {
        std::unique_lock<std::mutex> lock(mutex_);
        changed_.wait_for(lock, bound, [&] { return settled_ > seen; });
    }

  private:
    mutable std::mutex mutex_;
    mutable std::condition_variable changed_;
    std::uint64_t settled_ = 0; // guarded by mutex_
};

} // namespace SPTAG::RVECTOR
