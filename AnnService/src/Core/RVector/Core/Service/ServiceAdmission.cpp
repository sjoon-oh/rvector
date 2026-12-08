// Service request admission: pending-slot accounting, state creation, Submit and Prepare.
#include "src/Core/RVector/Core/Service/ServiceImpl.h"

namespace SPTAG
{
namespace RVECTOR
{

// Producer-side gate for Submit: publisherGate counts publishing producers in its low bits, with
// admissionClosed as the top bit. False once closed; StopAndDrain waits for a zero count.
bool Service::Impl::EnterPublisher() noexcept
{
    std::uint64_t value = publisherGate.load(std::memory_order_acquire);

    // Reserve a publisher count while open; Stop sets the high bit and waits for the count.
    for (;;)
    {
        if ((value & admissionClosed) || !accepting.load(std::memory_order_acquire))
            return false;

        // Never let the count overflow into the closed bit.
        if (value == admissionClosed - 1)
            return false;
        if (publisherGate.compare_exchange_weak(value, value + 1, std::memory_order_acq_rel))
            return true;
    }
}

// Reserves one pending (not yet admitted) slot; false at the pendingSlots limit.
bool Service::Impl::ReservePending()
{
    std::uint64_t value = pendingBatches.load(std::memory_order_acquire);

    // CAS keeps concurrent producers within the limit; execution slots are counted after the pop.
    for (;;)
    {
        if (!config.unlimitedPendingQueue && value >= config.pendingSlots)
            return false;
        if (value == (std::numeric_limits<std::uint64_t>::max)())
            throw std::overflow_error("QueryCache pending count exhausted");
        if (pendingBatches.compare_exchange_weak(value, value + 1, std::memory_order_acq_rel))
            break;
    }

    return true;
}

// Blocks until a pending slot is free, admission closes or `cancellation` is set (reserves
// nothing). True only if the caller may try to submit.
bool Service::Impl::WaitForPendingSlot(const std::shared_ptr<std::atomic<bool>> &cancellation)
{
    std::unique_lock<std::mutex> lock(pendingWaitMutex);
    auto ready = [&] {
        return !accepting.load(std::memory_order_acquire) ||
               (cancellation && cancellation->load(std::memory_order_acquire)) ||
               config.unlimitedPendingQueue || pendingBatches.load() < config.pendingSlots;
    };

    if (!ready())
    {
        ++admissionWaiters;
        if (cancellation)
        {
            // A plain atomic cancellation has no notification hook: poll every 10 ms.
            while (!ready())
                pendingSlotFreed.wait_for(lock, std::chrono::milliseconds(10));
        }
        else
            pendingSlotFreed.wait(lock, ready);
        --admissionWaiters;
    }

    return accepting.load(std::memory_order_acquire) &&
           (!cancellation || !cancellation->load(std::memory_order_acquire));
}

// Creates the ServiceBatch of an accepted request (nonce range, settings, cancellation,
// completion signal); Submit moves the query rows in afterwards.
std::shared_ptr<ServiceBatch> Service::Impl::MakeServiceBatch(const BatchRequest &request)
{
    const int count = request.queries->count;
    auto batch = std::make_shared<ServiceBatch>();

    batch->nonce = nextNonce.fetch_add(count);
    if (batch->nonce == 0 ||
        batch->nonce > (std::numeric_limits<std::uint64_t>::max)() - std::uint64_t(count))
        throw std::overflow_error("QueryCache request nonce exhausted");

    batch->settings = request.settings;
    batch->canceled =
        request.cancellation ? request.cancellation : std::make_shared<std::atomic<bool>>(false);
    batch->completionSignal = request.completionSignal;

    // No execution rows, epoch or GPU scratch yet; the dispatcher allocates them in a slot.
    return batch;
}

// Producer entry point (thread-safe): validates, reserves a pending slot and publishes the batch
// to ingress. On rejection the caller keeps its query bytes; on acceptance they move.
ServiceSubmission Service::Impl::Submit(BatchRequest &request)
{
    ServiceSubmission submission;

    // Phase 1: validate the shape (GPU numeric contract, K/head capacity, source owner) before
    // moving caller bytes or reserving credit.
    const SearchSettings &settings = request.settings;
    const QueryBlock *queries = request.queries.get();
    const bool numeric =
        queries && MakeGpuNumericContract(queries->valueType, queries->dimension).supported;
    if (!numeric || queries->count < 1 || queries->count > config.maxBatch || settings.k < 1 ||
        settings.k > config.maxK || settings.headCapacity < settings.k ||
        settings.headCapacity > config.maxHeadCapacity || !settings.sourceOwner ||
        queries->values.size() !=
            Multiply(queries->count, GpuVectorBytes(queries->valueType, queries->dimension)))
    {
        return submission;
    }

    // Phase 2: refuse when already cancelled or when admission is closed.
    if ((request.cancellation && request.cancellation->load(std::memory_order_acquire)) || !EnterPublisher())
    {
        submission.status = SubmitStatus::Stopped;
        return submission;
    }

    // Phase 3: reserve capacity, build the ServiceBatch and publish it to the dispatcher.
    bool pendingReserved = false;
    try
    {
        // Reserve the queue slot first; the catch below returns it on failure.
        pendingReserved = ReservePending();
        if (!pendingReserved)
            submission.status = SubmitStatus::RequestLimit;
        else
        {
            std::shared_ptr<ServiceBatch> batch = MakeServiceBatch(request);
            PendingQueue<std::shared_ptr<ServiceBatch>>::PreparedNode publication =
                PendingQueue<std::shared_ptr<ServiceBatch>>::Prepare(batch);
            
            submission.handle.future = batch->promise.get_future();
            submission.handle.canceled = batch->canceled;
            
            // Nothing below throws. Move the query rows in just before publication; the
            // publisher gate keeps stop/drain from passing this gap.
            batch->queries = std::move(request.queries);
            
            ++activeRequests;
            ++accepted;
            
            ingress.Publish(std::move(publication));
            submission.status = SubmitStatus::Accepted;
        }
    }
    catch (...)
    {
        submission.status = SubmitStatus::InternalError;

        // Roll back only the pending slot; the query bytes have not moved yet.
        if (pendingReserved)
            ReleasePending();
        submission.handle = {};
    }

    // Phase 4: leave the publisher gate and wake the dispatcher.
    LeavePublisher();
    dispatchWake.notify_one();
    return submission;
}

// Section: dispatcher admission of batches into execution slots, epoch acquisition and Prepare.

// Dispatcher: moves whole batches from ingress into `active` while an execution slot is free.
// The slot stays held until the batch retires; a batch that cannot start fails at once.
void Service::Impl::AdmitPending()
{
    // `active` is never an overflow queue: pop only while an execution slot is free.
    std::shared_ptr<ServiceBatch> incoming;
    while (activeExecutionSlots < ExecutionSlots(config) && ingress.Pop(incoming))
    {
        ++activeExecutionSlots;
        ReleasePending();

        try
        {
            if (gpuFailed)
                throw std::runtime_error("Pending request cannot start on a failed backend");
            if (active.size() >= StateCapacity(config))
                throw std::logic_error("QueryCache execution slot invariant failed");

            ActivateBatch(*incoming);

            // `active` was reserved to StateCapacity; copying keeps `incoming` for the catch.
            active.push_back(incoming);
            incoming.reset();
        }
        catch (...)
        {
            incoming->promise.set_value({ErrorCode::Fail, {}, {}});
            NotifySettled(*incoming);

            ++settled;
            ++failed;
            --activeRequests;
            --activeExecutionSlots;
            incoming.reset();
        }
    }
}

// Recomputes the executing gauge: serving batches that have not published a result yet.
void Service::Impl::UpdateExecutionSlotCounts() noexcept
{
    std::uint64_t executing = 0;

    // Completed batches still draining children are not executing.
    for (const auto &batch : active)
    {
        if (!batch->publicDone)
            ++executing;
    }

    executingBatches.store(executing, std::memory_order_release);
}

// The epoch of this pass must match the batch's dimension and value type.
void Service::Impl::CheckEpoch(const ServiceBatch &batch, const GpuEpoch &epoch) const
{
    const GpuEpochInput &identity = epoch.Input();
    if (identity.dimension != batch.queries->dimension ||
        identity.valueType != batch.queries->valueType)
        throw std::runtime_error("Current QueryCache epoch does not match the request shape");
}

// Resets every row's response join before GPU submission (once per batch); the caller acquires
// the epoch first.
void Service::Impl::Prepare(ServiceBatch &batch)
{
    if (batch.prepared)
        return;

    for (auto &row : batch.rows)
        row.join = QueryResponseJoinState();
    batch.prepared = true;
}

} // namespace RVECTOR
} // namespace SPTAG
