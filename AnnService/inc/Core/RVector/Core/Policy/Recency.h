// LRU recency of query-cache rows: a monotone use clock and one atomic cell per row.
#pragma once

#include <atomic>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

namespace SPTAG::RVECTOR
{

// Use clock of one residency lifetime (incl. retired readers); 0 = promotion not committed.
class RecencyClock
{
  public:
    // maxSequence bounds the clock so it never wraps.
    explicit RecencyClock(std::uint64_t maxSequence = (std::numeric_limits<std::uint64_t>::max)()) noexcept
        : maxSequence_(maxSequence)
    {
    }

    // Reserves the next sequence (from 1); false and sequence = 0 once maxSequence is reached.
    bool TryReserve(std::uint64_t &sequence) noexcept
    {
        std::uint64_t previous = sequence_.load(std::memory_order_relaxed);

        // Relaxed: orders uses only (epochs give visibility). Check before adding: no wrap.
        while (previous < maxSequence_)
        {
            if (sequence_.compare_exchange_weak(previous, previous + 1, std::memory_order_relaxed))
            {
                sequence = previous + 1;
                return true;
            }
        }

        sequence = 0;
        return false;
    }

  private:
    const std::uint64_t maxSequence_;
    std::atomic<std::uint64_t> sequence_{0};
};

// Recency cell of one cache row generation. It owns no segment.
struct RecencyCell
{
    explicit RecencyCell(std::uint64_t generation) noexcept : rowGeneration(generation)
    {
    }

    const std::uint64_t rowGeneration;

    // Latest completed use; 0 = none yet. May outlive its row through old GPU readers.
    std::atomic<std::uint64_t> lastUse{0};
};

// Records a use at `sequence` if it is newer than the stored one.
inline void QueryCacheRecencyTouch(RecencyCell &cell, std::uint64_t sequence) noexcept
{
    std::uint64_t previous = cell.lastUse.load(std::memory_order_relaxed);

    // A delayed writer must never overwrite a more recently observed completion.
    while (previous < sequence &&
           !cell.lastUse.compare_exchange_weak(previous, sequence, std::memory_order_relaxed))
    {
    }
}

// Published through a const shared owner: shape and identities are immutable, lastUse is atomic.
// Cells own no epochs, GPU segments or service state, so retired readers cannot pin them.
struct RecencyView
{
    std::shared_ptr<RecencyClock> clock;
    std::vector<std::shared_ptr<RecencyCell>> rows;
};

} // namespace SPTAG::RVECTOR
