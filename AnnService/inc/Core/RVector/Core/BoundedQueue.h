// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Bounded ring queue used to hand posting work tokens between threads.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>

namespace SPTAG
{
namespace RVECTOR
{

// Bounded MPMC ring; per-entry sequences (acquire/release) publish and recycle the payload.
// Not wait-free: a producer preempted after claiming a position can delay consumers.
template <typename T> class BoundedPostingQueue
{
    static_assert(std::is_nothrow_copy_assignable<T>::value,
                  "Queue publication must not throw after claiming an entry");

    static_assert(std::is_nothrow_move_assignable<T>::value, "Consumed queue payload transfer must not throw");

    // sequence == position: free for that producer; == position + 1: holds a value;
    // a consumer releases it for position + capacity.
    struct alignas(64) Entry
    {
        std::atomic<std::uint64_t> sequence{0};
        T value{};
    };

  public:
    // Rounds capacity up to a power of two (>= 2); throws std::invalid_argument if too large.
    explicit BoundedPostingQueue(std::size_t capacity) : m_capacity(CheckedCapacity(capacity))
    {
        m_entries = std::make_unique<Entry[]>(m_capacity);
        for (std::size_t entry = 0; entry < m_capacity; ++entry)
            m_entries[entry].sequence.store(entry, std::memory_order_relaxed);
    }

    // Checked entry bytes for a capacity, for budget checks before any allocation.
    static std::size_t AllocationBytes(std::size_t requested)
    {
        return CheckedCapacity(requested) * sizeof(Entry);
    }

    // Non-blocking enqueue; false when the ring is full.
    bool bounded_push(const T &value) noexcept
    {
        std::uint64_t position = m_enqueue.load(std::memory_order_relaxed);
        for (;;)
        {
            Entry &entry = m_entries[position % m_capacity];
            const auto sequence = entry.sequence.load(std::memory_order_acquire);
            const auto difference = sequence - position;

            // 0: free, claim it; negative: full; otherwise another producer advanced, reload.
            if (difference == 0)
            {
                if (m_enqueue.compare_exchange_weak(position, position + 1, std::memory_order_relaxed,
                                                    std::memory_order_relaxed))
                {
                    entry.value = value;
                    entry.sequence.store(position + 1, std::memory_order_release);
                    return true;
                }
            }
            else if (Behind(difference))
            {
                return false;
            }
            else
            {
                position = m_enqueue.load(std::memory_order_relaxed);
            }
        }
    }

    // Non-blocking dequeue; false when the ring is empty.
    bool pop(T &value) noexcept
    {
        std::uint64_t position = m_dequeue.load(std::memory_order_relaxed);
        for (;;)
        {
            Entry &entry = m_entries[position % m_capacity];
            const auto sequence = entry.sequence.load(std::memory_order_acquire);
            const auto difference = sequence - (position + 1);

            // 0: a published value waits here; negative: empty.
            if (difference == 0)
            {
                if (m_dequeue.compare_exchange_weak(position, position + 1, std::memory_order_relaxed,
                                                    std::memory_order_relaxed))
                {
                    // Move out before releasing the entry so shared_ptr payloads are not retained.
                    value = std::move(entry.value);
                    entry.sequence.store(position + m_capacity, std::memory_order_release);
                    return true;
                }
            }
            else if (Behind(difference))
            {
                return false;
            }
            else
            {
                position = m_dequeue.load(std::memory_order_relaxed);
            }
        }
    }

    // Entry bytes actually allocated (rounded capacity).
    std::size_t AllocatedBytes() const noexcept
    {
        return m_capacity * sizeof(Entry);
    }

  private:
    static std::size_t CheckedCapacity(std::size_t requested)
    {
        const std::size_t capacity = RoundedCapacity(requested);

        // RoundedCapacity caps at 2^31; only the byte-size overflow remains.
        if (capacity > std::numeric_limits<std::size_t>::max() / sizeof(Entry))
            throw std::invalid_argument("Posting queue capacity overflow");
        return capacity;
    }

    static std::size_t RoundedCapacity(std::size_t requested)
    {
        // A power of two keeps entry order when uint64 sequences wrap.
        if (requested > (std::size_t{1} << 31))
            throw std::invalid_argument("Posting queue capacity overflow");

        std::size_t rounded = 2;
        while (rounded < requested)
            rounded *= 2;
        return rounded;
    }

    static bool Behind(std::uint64_t difference) noexcept
    {
        // Sign bit of the modular difference; distances stay below 2^63.
        return (difference & (std::uint64_t{1} << 63)) != 0;
    }

    // Power-of-two number of entries.
    const std::size_t m_capacity;
    std::unique_ptr<Entry[]> m_entries;

    // Next push position; own cache line against false sharing.
    alignas(64) std::atomic<std::uint64_t> m_enqueue{0};

    // Next pop position.
    alignas(64) std::atomic<std::uint64_t> m_dequeue{0};
};

} // namespace RVECTOR
} // namespace SPTAG
