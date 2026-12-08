#pragma once

#include <atomic>
#include <cstddef>
#include <memory>
#include <optional>
#include <type_traits>
#include <utility>

namespace SPTAG
{
namespace RVECTOR
{

// Growable intrusive MPSC queue with one dispatcher consumer; the Service owns capacity and stop
// credits. Destruction requires publishers and the consumer to have stopped.
template <typename T> class PendingQueue
{
    static_assert(std::is_nothrow_move_assignable<T>::value, "Pending request ownership transfer must not throw");

  public:
    // List cell; next is release-linked after the node is built. The stub holds no value.
    struct Node
    {
        std::atomic<Node *> next{nullptr};
        std::optional<T> value;

        Node() = default;

        explicit Node(T item) : value(std::move(item))
        {
        }
    };

    // Fully built node that is not yet published; owning it makes Publish noexcept.
    using PreparedNode = std::unique_ptr<Node>;

    // Starts with one empty stub node.
    PendingQueue() : head_(new Node()), tail_(head_)
    {
    }

    PendingQueue(const PendingQueue &) = delete;
    PendingQueue &operator=(const PendingQueue &) = delete;

    ~PendingQueue()
    {
        // Everyone has stopped: free the whole chain, stub included.
        while (head_)
        {
            auto *next = head_->next.load(std::memory_order_relaxed);
            delete head_;
            head_ = next;
        }
    }

    // Allocates before taking the caller's value, so Publish is noexcept.
    static PreparedNode Prepare(T value)
    {
        return std::make_unique<Node>(std::move(value));
    }

    // Exchanges tail, then release-links the previous node (two steps). A producer must not touch
    // the request after publishing; only the consumer advances and frees head.
    void Publish(PreparedNode node) noexcept
    {
        auto *current = node.release();
        auto *previous = tail_.exchange(current, std::memory_order_acq_rel);
        previous->next.store(current, std::memory_order_release);
    }

    // Consumer only: pops the oldest value; false when empty or its node is not linked yet.
    bool Pop(T &output) noexcept
    {
        auto *next = head_->next.load(std::memory_order_acquire);

        // Tail exchanged but next not linked yet: empty for this pump.
        if (!next)
            return false;

        output = std::move(*next->value);
        next->value.reset();

        auto *previous = head_;
        head_ = next;

        // next's release proves the producer is done with previous; next becomes the empty stub.
        delete previous;
        return true;
    }

  private:
    // Consumer-owned stub node; the next node holds the oldest pending value.
    alignas(64) Node *head_;

    // Newest published node; exchanged by producers.
    alignas(64) std::atomic<Node *> tail_;
};

} // namespace RVECTOR
} // namespace SPTAG
