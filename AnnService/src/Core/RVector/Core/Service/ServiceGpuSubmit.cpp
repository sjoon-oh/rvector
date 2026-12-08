// Service: GPU group formation and submission, and the batch route of batches that skip the
// GPU lookup.
#include "src/Core/RVector/Core/Service/ServiceImpl.h"

namespace SPTAG
{
namespace RVECTOR
{

// Builds the next GPU group around `first`: appends ready compatible batches (if coalescing)
// up to maxBatch rows and concatenates their queries in group->batches order.
std::shared_ptr<ServiceBatchGroup> Service::Impl::MakeServiceBatchGroup(
    const std::shared_ptr<ServiceBatch> &first)
{
    auto group = std::make_shared<ServiceBatchGroup>();
    group->submission = std::make_shared<GpuSubmission>();
    
    auto &submission = *group->submission;
    submission.token = first->nonce;
    submission.k = first->settings.k;

    group->batches.reserve(config.maxBatch);
    group->batches.push_back(first);

    // Rows gathered so far; also the group row of the next batch's first query.
    int count = first->queries->count;
    if (config.coalesceReadyRequests)
    {
        // Only ready compatible batches that fit; never wait to fill maxBatch.
        for (const auto &next : active)
        {
            if (next == first || !Compatible(*first, *next) || next->queries->count > config.maxBatch - count)
                continue;
            group->batches.push_back(next);
            count += next->queries->count;
        }
    }

    if (group->batches.size() == 1)
        submission.queries = first->queries; // No concat copy for a single request.
    else
    {
        auto queries = std::make_shared<QueryBlock>();
        queries->count = count;
        queries->dimension = first->queries->dimension;
        queries->valueType = first->queries->valueType;

        // Dense [query, dimension] buffer, reserved once so addresses never move during enqueue.
        const std::size_t rowBytes = GpuVectorBytes(queries->valueType, queries->dimension);
        queries->values.reserve(Multiply(count, rowBytes));
        for (const auto &batch : group->batches)
            queries->values.insert(queries->values.end(), batch->queries->values.begin(),
                                   batch->queries->values.end());

        submission.queries = std::move(queries);
    }

    return group;
}

// Submits ready batches to free GPU slots without waiting for a full batch; Busy leaves them
// ready for a later pump.
void Service::Impl::SubmitGpuBatchGroups()
{
    // Published epoch, read once per pass; the submitted epoch comes from FreezeAdmission.
    std::shared_ptr<const GpuEpoch> epoch;
    bool epochRead = false;

    // Pass 1: prepare ready batches; without an epoch, resolve a CPU bypass instead.
    for (const auto &batch : active)
    {
        if (batch->gpuSubmitted || batch->gpuDone)
            continue;

        if (!epochRead)
        {
            epoch = links.control->CurrentEpoch();
            epochRead = true;
        }

        if (epoch)
            CheckEpoch(*batch, *epoch);
        Prepare(*batch);
        if (!epoch)
        {
            BeginBatchRoute(batch);
            Lookup(batch, nullptr);
            batch->gpuDone = true;
        }
    }

    // Second pass: build and submit groups while GPU slots are free.
    for (const auto &batch : active)
    {
        if (batch->gpuSubmitted || batch->gpuDone)
            continue;

        // Slot saturation delays only GPU submission; later pumps still poll older work.
        if (gpuGroups.size() == config.gpuSlots)
            break;

        std::shared_ptr<ServiceBatchGroup> group = MakeServiceBatchGroup(batch);

        // gpuGroups is reserved at construction, so the push below never allocates.
        // Freeze the epoch just before admission (Control validates the frozen view); failure
        // gives every member a CPU-bypass lookup. Batch rows take consecutive nonces, so maxNonce
        // is the group's largest query nonce.
        std::uint64_t maxNonce = 0;
        for (const auto &member : group->batches)
            maxNonce = (std::max)(maxNonce, member->nonce + member->rows.size() - 1);

        auto &submission = *group->submission;
        
        const ControlAdmissionView admission = links.control->FreezeAdmission(maxNonce);
        submission.epoch = admission.epoch;

        if (!submission.epoch)
        {
            // No published view: a safe CPU bypass, not a reset.
            for (const auto &member : group->batches)
            {
                BeginBatchRoute(member);
                Lookup(member, nullptr);
                member->gpuDone = true;
            }

            continue;
        }

        // The epoch must carry the host recency view used by completion LRU.
        const GpuEpochInput &input = submission.epoch->Input();
        if (!input.recencyView || !input.recencyView->clock || input.recencyView->rows.size() != input.rows.size())
            throw std::runtime_error("Submitted QueryCache epoch lacks a valid recency view");

        gpuGroups.push_back(group);

        // The device routes every miss query after Gate.
        submission.routeHeads = (std::max)(submission.k, config.deviceRouteMinHeads);

        // Busy returns the group to the ready pool; any other refusal is an error.
        // The GPU returns exactly K results per query.
        std::string error;
        const GpuSubmitStatus status = gpu->Submit(group->submission, error);
        if (status == GpuSubmitStatus::Busy)
        {
            gpuGroups.pop_back();
            ++gpuLookupSubmitBusy;
            break; // Release scratch/epoch; regroup on the next pump.
        }

        if (status != GpuSubmitStatus::Accepted)
            throw std::runtime_error("Resident grouped submission rejected: " + error);

        // Accepted: the GPU slot is held until the final completion is consumed.
        group->submitted = true;
        group->submittedNs = QueryCacheSteadyNowNs();
        for (const auto &member : group->batches)
            member->gpuSubmitted = true;

        // Every submitted group routes on the device, so this is also the submitted-group count.
        ++deviceRouteGroups;
        gpuSubmittedQueries.fetch_add(submission.queries->count);
        
        if (group->batches.size() > 1)
            ++gpuCoalescedGroups;
        activeGpuSlots.store(gpuGroups.size());
    }
}

// Before Lookup(state, nullptr) of a batch that skips the GPU lookup: one batch-route job routes
// every row with one router call; Lookup parks the misses until DeliverRouteToRows.
// Reached once per batch (never submitted).
void Service::Impl::BeginBatchRoute(const std::shared_ptr<ServiceBatch> &batch)
{
    // A batch always has at least one row.
    if (batch->rows.empty())
        return;

    batch->deviceRouteDelivered = false;
    ServiceCpuJob job{ServiceCpuJob::BatchRoute{batch, nullptr}};
    ++activeCpuJobs;
    ++batchRouteJobs;
    if (!jobs.bounded_push(std::move(job)))
        std::terminate(); // The ring holds one job per row; a batch route replaces those jobs.
    workerWake.notify_one();
}

} // namespace RVECTOR
} // namespace SPTAG
