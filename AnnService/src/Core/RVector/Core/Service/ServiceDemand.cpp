// Service: Demand Push preparation jobs (completion, pumping and the preparation job).
#include "src/Core/RVector/Core/Service/ServiceImpl.h"
#include "src/Core/RVector/Core/Service/ServiceCpuTasks.h"

namespace SPTAG
{
namespace RVECTOR
{

// Publishes a preparation's terminal state: freezes a Ready result into a shared owner, returns
// lease credits, release-stores the state for Control and posts to cpuCompletions. No ticket
// payload is touched after the store.
void Service::Impl::FinishDemandPreparation(const ServiceCpuJob::Demand &job,
                                            DemandPreparationState result) noexcept
{
    DemandPreparationTicket &ticket = *job.ticket;

    if (result == DemandPreparationState::Ready)
    {
        try
        {
            // Freeze the output once so matching Demand records share it without another
            // decode. Set before the release-store; Control acquires Ready before reading it.
            ticket.sharedPrepared =
                std::make_shared<const PostingPreparationResult>(std::move(ticket.prepared));
        }
        catch (...)
        {
            // Allocation can still fail: settle as Failed, never Ready without an owner.
            result = DemandPreparationState::Failed;
        }
    }

    // Native read/decode has retired before either credit returns. READY data is bounded by its
    // queue and retained bytes, not by the execution window.
    ticket.lease.ReleaseCapture();
    if (result == DemandPreparationState::Ready)
    {
        ticket.lease.ReleaseWindow();
        ++demandPreparationCompleted;
    }
    else
    {
        // Failed/stopped: return remaining credits before exposing completion; shared byte
        // owners still protect retained buffers.
        ticket.lease.Complete();
        ++demandPreparationFailed;
    }

    ticket.preparationState.store(result, std::memory_order_release);

    // Control may consume the data now; the completion carries execution ownership only.
    if (!cpuCompletions.bounded_push(ServiceCpuJob{job}))
        std::terminate();
    dispatchWake.notify_one();
}

// Dispatcher: starts tickets from the control channel as background CPU jobs (Queued ->
// Running -> terminal). Each start runs a metadata preflight and takes byte budget; a budget
// denial returns the ticket to Queued for a later retry.
void Service::Impl::PumpDemandPreparations()
{
    if (stopRequested.load(std::memory_order_acquire))
        links.demandChannel->StopAdmission();

    // Phase 1: take new tickets into the local pending list (bounded by channel capacity).
    while (pendingDemand.size() < links.demandChannel->Capacity())
    {
        std::shared_ptr<DemandPreparationTicket> ticket = links.demandChannel->TryTake();
        if (!ticket)
            break;

        try
        {
            // Strong guarantee: on a throw `ticket` still owns the ticket for the catch below.
            pendingDemand.push_back(std::move(ticket));
        }
        catch (...)
        {
            // The ticket still has its Control owner: report a failed admission, never lose it.
            DemandPreparationState expected = DemandPreparationState::Queued;
            if (ticket->preparationState.compare_exchange_strong(
                    expected, DemandPreparationState::Failed, std::memory_order_acq_rel))
                ++demandPreparationFailed;
        }
    }

    // Phase 2: start tickets in order while background jobs are below promotionBackgroundJobs.
    while (!pendingDemand.empty())
    {
        std::shared_ptr<DemandPreparationTicket> ticket = pendingDemand.front();
        if (ticket->preparationState.load(std::memory_order_acquire) !=
            DemandPreparationState::Queued)
        {
            // Control withdrew or consumed it; never resurrect it or touch its lease.
            pendingDemand.pop_front();
            continue;
        }

        if (stopRequested.load(std::memory_order_acquire))
        {
            DemandPreparationState expected = DemandPreparationState::Queued;
            ticket->preparationState.compare_exchange_strong(
                expected, DemandPreparationState::Stopped, std::memory_order_acq_rel);
            pendingDemand.pop_front();
            continue;
        }

        if (demandPreparationActive >= config.promotionBackgroundJobs)
            break;

        DemandPreparationState expected = DemandPreparationState::Queued;
        if (!ticket->preparationState.compare_exchange_strong(
                expected, DemandPreparationState::Running, std::memory_order_acq_rel))
        {
            pendingDemand.pop_front();
            continue;
        }

        // The CAS gives Service exclusive lease ownership before the first write; Control waits
        // for a terminal release-store to reclaim it.
        ticket->byteBudgetBlocked.store(false, std::memory_order_release);
        try
        {
            if (!ticket->rowQuery || !ticket->searchData || ticket->wantedPostings.empty())
                throw std::runtime_error("Incomplete Demand Push preparation ticket");

            // Preflight the exact byte need of the wanted postings, then budget admission.
            const PromotionPreflight preflight =
                links.cpu->PreflightPreparePostings(*ticket, config.promotionCaptureByteLimit);

            // Count the refusal reason (over the limit, or other) before failing; both also
            // count in demandPreparationFailed.
            const bool tooLarge =
                preflight.status == PromotionPreflightStatus::TooLarge ||
                (preflight.status == PromotionPreflightStatus::Ready &&
                 preflight.reservedBytes > config.promotionCaptureByteLimit);
            if (tooLarge)
                ++demandPreparationFailedTooLarge;
            else if (preflight.status != PromotionPreflightStatus::Ready ||
                     !preflight.reservedBytes)
                ++demandPreparationFailedPreflight;
            if (preflight.status != PromotionPreflightStatus::Ready || !preflight.reservedBytes ||
                preflight.reservedBytes > config.promotionCaptureByteLimit)
                throw std::runtime_error("Demand Push preparation exceeded its certified byte limit");

            // A byte-limit denial is published to Control through byteBudgetBlocked.
            const PromotionAdmission admission = promotionBudget->TryAcquire(preflight.reservedBytes, ticket->lease);
            ticket->byteBudgetBlocked.store(admission == PromotionAdmission::ByteLimit,
                                            std::memory_order_release);
            if (admission != PromotionAdmission::Acquired)
            {
                if (admission == PromotionAdmission::TooLarge ||
                    admission == PromotionAdmission::Disabled ||
                    admission == PromotionAdmission::InvalidInput)
                {
                    // Waiting cannot cure this (over the whole budget, or budget off): fail.
                    ++demandPreparationFailedBudget;
                    throw std::runtime_error("Demand Push preparation cannot fit the configured budget");
                }

                ++demandPreparationBudgetWait;

                // No lease attached; hand ownership back last so Control may cancel the retry.
                ticket->preparationState.store(DemandPreparationState::Queued,
                                               std::memory_order_release);
                break; // No ticket payload access follows the release-store.
            }

            // Split the grant into backing (matrix/VID) and working owners for the native
            // child, then queue the job on the background ring.
            ticket->backingOwner = ticket->lease.SplitBytes(preflight.backingBytes);
            ticket->workingOwner = ticket->lease.SplitBytes(preflight.persistentBytes);

            ServiceCpuJob job{ServiceCpuJob::Demand{ticket, nullptr}};
            ++demandPreparationActive;
            ++demandPreparationStarted;
            ++activeCpuJobs;

            if (!backgroundJobs.bounded_push(std::move(job)))
                std::terminate();
            pendingDemand.pop_front();
            workerWake.notify_one();
        }
        catch (...)
        {
            ticket->lease.Complete();
            ticket->backingOwner.reset();
            ticket->workingOwner.reset();
            ticket->preparationState.store(DemandPreparationState::Failed,
                                           std::memory_order_release);
            ++demandPreparationFailed;
            pendingDemand.pop_front();
        }
    }

    demandPreparationPending.store(pendingDemand.size(), std::memory_order_relaxed);
}

Service::Impl::DemandPreparationJob::DemandPreparationJob(Impl &owner, ServiceCpuJob::Demand job)
    : service(owner), work(std::move(job))
{
    if (work.backgroundDebt)
        *work.backgroundDebt = 0; // Preparation already owns a complete resource grant.
}

// Starts the native child that reads and decodes the wanted postings; it borrows only
// ticket.prepared, which this job keeps alive.
std::unique_ptr<CpuSearchTask> Service::Impl::DemandPreparationJob::Start()
{
    DemandPreparationTicket &ticket = *work.ticket;
    std::unique_ptr<CpuSearchTask> child = service.links.cpu->BeginPreparePostings(
        ticket, service.config.promotionCaptureByteLimit, ticket.prepared);
    if (!child)
        throw std::runtime_error("Demand preparation returned no native task");
    return child;
}

// Publishes once: Ready only if the child succeeded (it fails itself if it scored a row),
// Stopped on cancel, otherwise Failed.
void Service::Impl::DemandPreparationJob::OnEnd(ChildTaskEnd end) noexcept
{
    service.FinishDemandPreparation(
        work, end == ChildTaskEnd::Succeeded  ? DemandPreparationState::Ready
              : end == ChildTaskEnd::Canceled ? DemandPreparationState::Stopped
                                              : DemandPreparationState::Failed);
}

} // namespace RVECTOR
} // namespace SPTAG
