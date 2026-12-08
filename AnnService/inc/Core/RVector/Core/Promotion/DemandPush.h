// Demand preparation hand-off: Control publishes tickets, the Service dispatcher takes them and
// CPU workers prepare the postings.
#pragma once

#include "inc/Core/RVector/Core/BoundedQueue.h"
#include "inc/Core/RVector/Core/Promotion/PostingPreparation.h"
#include "inc/Core/RVector/Core/Promotion/PromotionBudget.h"
#include "inc/Core/RVector/Core/RouteData.h"
#include "inc/Core/RVector/Core/SearchSettings.h"
#include "inc/Core/RVector/Core/ServiceRowQuery.h"
#include "inc/Core/RVector/Core/TransitionContract.h"
#include "inc/Core/RVector/Gpu/PostingTypes.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace SPTAG::RVECTOR
{

enum class ControlCandidateAdmission
{
    Accepted,
    Busy,
    Invalid,
    Stopped
};

// Queued -> Running -> terminal (Ready, Failed or Stopped) -> Consumed.
enum class DemandPreparationState : unsigned
{
    Queued,
    Running,
    Ready,
    Failed,
    Stopped,
    Consumed
};

// Data-only ticket (Control -> dispatcher -> CPU worker). Completion lives in the ticket, so a
// full return queue cannot discard prepared data.
struct DemandPreparationTicket
{
    // Nonce of the requesting Demand record; Control tracks the ticket by its shared pointer.
    std::uint64_t nonce = 0;

    // Query row this preparation serves (shared, read-only).
    std::shared_ptr<const ServiceRowQuery> rowQuery;
    std::shared_ptr<const PostingSearchData> searchData;

    std::vector<SizeType> wantedPostings;

    // The worker stores a terminal state with release semantics.
    std::atomic<DemandPreparationState> preparationState{DemandPreparationState::Queued};

    std::atomic<bool> byteBudgetBlocked{false};

    PostingPreparationResult prepared;
    std::shared_ptr<const PostingPreparationResult> sharedPrepared;

    PromotionLease lease;

    // Return the backing and working byte credits when the last reference goes.
    std::shared_ptr<const void> backingOwner;
    std::shared_ptr<const void> workingOwner;

    // Control-only: the immutable prepared result for followers. Throws std::logic_error unless
    // the ticket is Ready or Consumed and carries the shared result.
    std::shared_ptr<const PostingPreparationResult> SharePreparedResult() const
    {
        // Never inspect worker output before the acquire load observes completion.
        const DemandPreparationState completed = preparationState.load(std::memory_order_acquire);
        if (completed != DemandPreparationState::Ready &&
            completed != DemandPreparationState::Consumed)
        {
            throw std::logic_error("Demand preparation result is not ready to share");
        }

        // The Service publishes this owner before its Ready release-store.
        if (!sharedPrepared)
            throw std::logic_error("Demand preparation result was not shared before Ready");

        return sharedPrepared;
    }
};

// Bounded SPSC queue (Control -> dispatcher). Once stopped it refuses new tickets; queued ones
// can still be taken.
class DemandPreparationChannel
{
  public:
    explicit DemandPreparationChannel(std::size_t capacity) : capacity_(capacity), work_(capacity)
    {
        if (!capacity || capacity > 1048576)
            throw std::invalid_argument("Invalid demand preparation queue capacity");
    }

    // Single producer (Control); false when stopped or full.
    bool TryPublish(const std::shared_ptr<DemandPreparationTicket> &ticket)
    {
        if (!ticket || closed_.load(std::memory_order_acquire))
            return false;
        return work_.bounded_push(ticket);
    }

    // Single consumer (dispatcher, also at shutdown); empty pointer when none is queued.
    std::shared_ptr<DemandPreparationTicket> TryTake()
    {
        std::shared_ptr<DemandPreparationTicket> ticket;
        work_.pop(ticket);
        return ticket;
    }

    void StopAdmission() noexcept
    {
        closed_.store(true, std::memory_order_release);
    }

    std::size_t Capacity() const noexcept
    {
        return capacity_;
    }

  private:
    std::size_t capacity_;
    BoundedPostingQueue<std::shared_ptr<DemandPreparationTicket>> work_;
    std::atomic<bool> closed_{false};
};

} // namespace SPTAG::RVECTOR
