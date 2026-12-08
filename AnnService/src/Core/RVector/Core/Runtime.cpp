// Public runtime of the GPU QueryCache: construction, SearchBatch (shards a caller batch into
// owned service requests) and shutdown (Impl::Stop).
#include "src/Core/RVector/Core/Runtime/RuntimeImpl.h"

namespace SPTAG
{
namespace RVECTOR
{

// Idempotent shutdown: closes admission, drains the Service (or Control and CPU I/O if it never
// started) and records whether the drain was proven.
PostingShutdownReport RVectorRuntime::Impl::Stop() noexcept
{
    // Signal CPU preparation before taking the guard; accepted I/O and DMA must retire before
    // any evaluator/control owner stops.
    accepting.store(false, std::memory_order_release);
    std::lock_guard<std::mutex> lock(shutdownMutex);
    if (stopped.load(std::memory_order_acquire))
    {
        return shutdown;
    }

    shutdown.device = config.service.device;
    shutdown.admissionStopped = true;
    try
    {
        if (service)
        {
            shutdown = service->StopAndDrain();
        }
        else
        {
            // Constructor failure: no request was admitted; drain the owners created so far.
            bool controlProof = true;
            if (control)
            {
                control->StopAdmission();
                controlProof = control->StopAndDrain();
            }

            // No CPU job was admitted, so stopping I/O settles the evaluator.
            if (cpu)
                cpu->StopIO();

            shutdown.cpuDrained = true;
            shutdown.ioDrained = true;
            shutdown.computeDrainProven = controlProof;
            shutdown.uploadDrainProven = controlProof;
            shutdown.restartRequired = !controlProof;
            shutdown.ownershipRetained = !controlProof;
        }
    }
    catch (const std::exception &error)
    {
        shutdown.restartRequired = true;
        shutdown.ownershipRetained = true;
        SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "QueryCache runtime shutdown failed: %s\n", error.what());
    }
    catch (...)
    {
        shutdown.restartRequired = true;
        shutdown.ownershipRetained = true;
        SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "QueryCache runtime shutdown failed\n");
    }

    if (PostingDeviceRestartRequired(config.service.device))
    {
        shutdown.restartRequired = true;
        shutdown.ownershipRetained = true;
    }

    stopped.store(true, std::memory_order_release);
    return shutdown;
}

// Reserves a quarantine entry, then initializes Impl. After a failure with an unproven drain the
// owner tree is retained for a restart instead of destroyed.
RVectorRuntime::RVectorRuntime(std::shared_ptr<VectorIndex> head, std::shared_ptr<const IPostingSource> source,
                                     RVectorRuntimeConfig config)
{
    if (!ReservePostingOwner(config.service.device, quarantine_))
    {
        throw std::runtime_error("QueryCache runtime quarantine capacity unavailable");
    }

    m_impl = std::make_unique<Impl>(std::move(config));
    try
    {
        m_impl->Initialize(std::move(head), std::move(source));
    }
    catch (...)
    {
        const PostingShutdownReport report = m_impl->Stop();
        if (!report.SafeToDestroy())
        {
            RetainPostingOwner(quarantine_, m_impl.get());
            m_impl.release();
        }

        throw;
    }
}

// Stops and drains; an unproven drain retains the owner tree in quarantine (leaked on purpose).
RVectorRuntime::~RVectorRuntime()
{
    if (!m_impl)
    {
        return;
    }

    const PostingShutdownReport report = m_impl->Stop();
    if (!report.SafeToDestroy())
    {
        // An error or cancel does not prove accepted DMA/I/O completed: retain the whole tree.
        RetainPostingOwner(quarantine_, m_impl.get());
        SPTAGLIB_LOG(Helper::LogLevel::LL_Error,
                     "QueryCache runtime owner tree retained after unproven drain\n");
        m_impl.release();
    }
}

// Synchronous batch API over asynchronous owned shards; results keep the original row order.
// Internal jobs never borrow the caller's query buffer.
ErrorCode RVectorRuntime::SearchBatch(const void *queries, VectorValueType valueType, int dimension, int count,
                                         int k, int headCapacity, std::vector<BasicResult> &output,
                                         std::shared_ptr<std::atomic<bool>> cancellation)
{
    RVectorRuntime::Impl &state = *m_impl;
    const auto canceled = [&] { return cancellation && cancellation->load(std::memory_order_acquire); };
    if (canceled())
        return ErrorCode::ExternalAbort;

    // Reject invalid shapes and a closed runtime; an open `accepting` implies a started Service.
    const ResidencyConfig &residency = state.config.control.residency;
    if (!queries || count <= 0 || k <= 0 || k > state.config.service.maxK ||
        headCapacity != state.config.cpu.headCapacity || valueType != residency.valueType ||
        dimension != residency.dimension || !state.accepting.load(std::memory_order_acquire))
    {
        return ErrorCode::LackOfInputs;
    }

    // Searches share the gate for the whole call; while a snapshot restore holds it exclusively,
    // the search waits here (counted).
    std::shared_lock<std::shared_mutex> restoreGate(state.searchGate, std::try_to_lock);
    if (!restoreGate.owns_lock())
    {
        state.searchesWaitedForRestore.fetch_add(1, std::memory_order_relaxed);
        restoreGate.lock();
    }

    state.searchServed.store(true, std::memory_order_release);

    try
    {
        // Results: count x k entries; one query row is dimension x element size bytes.
        const std::uint64_t resultCount = Multiply(count, k);
        const std::size_t rowBytes = GpuVectorBytes(valueType, dimension);

        // Private result buffer: no partial output is visible. childGuard sets chunkCancellation
        // on any unsuccessful exit so accepted shards stop.
        std::vector<BasicResult> results(static_cast<std::size_t>(resultCount));
        const auto *input = static_cast<const unsigned char *>(queries);
        auto chunkCancellation = std::make_shared<std::atomic<bool>>(false);
        BatchCancellationGuard childGuard(chunkCancellation);

        // One shared signal: the window wakes on whichever chunk settles first.
        auto completionSignal = std::make_shared<CompletionSignal>();
        ErrorCode failure = ErrorCode::ExternalAbort;

        SearchSettings settings;
        settings.sourceOwner = state.cpu;
        settings.k = k;
        settings.headCapacity = headCapacity;

        // Submits rows [first, first+rows) as an owned request. An empty future means canceled,
        // stopped or failed admission (then `failure` holds the reason).
        const auto submit = [&](int first, int rows) -> std::future<ServiceResult> {
            BatchRequest request;
            request.settings = settings;
            request.cancellation = chunkCancellation;
            request.completionSignal = completionSignal;

            // Owned copy of this shard's rows; service work never uses the caller's buffer.
            const std::uint64_t firstByte = Multiply(first, rowBytes);
            const std::uint64_t bytes = Multiply(rows, rowBytes);

            auto block = std::make_shared<QueryBlock>();
            block->valueType = valueType;
            block->dimension = dimension;
            block->count = rows;
            block->values.assign(input + firstByte, input + Add(firstByte, bytes));
            request.queries = std::move(block);

            // Retry only queue saturation; WaitForPendingSlot is a hint, another producer may
            // take the slot first.
            for (;;)
            {
                if (canceled() || !state.accepting.load(std::memory_order_acquire))
                    return {};

                ServiceSubmission submission = state.service->TrySubmit(request);
                if (submission.status == SubmitStatus::Accepted)
                    return std::move(submission.handle.future);
                if (submission.status == SubmitStatus::Stopped)
                    return {};
                if (submission.status != SubmitStatus::RequestLimit)
                {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error,
                                 "QueryCache request admission failed: status=%d row=%d batch=%d\n",
                                 static_cast<int>(submission.status), first, rows);
                    failure = ErrorCode::Fail;
                    return {};
                }

                // Accepted sibling chunks keep progressing while this producer waits.
                if (!state.service->WaitForPendingSlot(cancellation))
                    return {};
            }
        };

        // Shards may finish out of order; place each at its first-row offset.
        const auto consume = [&](int first, int rows, ServiceResult completion) {
            if (completion.status != ErrorCode::Success || completion.results.size() != Multiply(rows, k))
            {
                SPTAGLIB_LOG(Helper::LogLevel::LL_Error,
                             "QueryCache request failed after admission: row=%d batch=%d status=%d\n", first, rows,
                             static_cast<int>(completion.status));
                failure = completion.status == ErrorCode::Success ? ErrorCode::Fail : completion.status;
                return false;
            }

            std::move(completion.results.begin(), completion.results.end(), results.begin() + Multiply(first, k));
            return true;
        };

        // Bounded window of owned shards, so CPU misses do not block later GPU batches. The 1 ms
        // bound keeps cancellation checks running when nothing settles.
        if (!RunQueryCacheBatchWindow<ServiceResult>(count, state.config.service.maxBatch,
                                                               state.config.batchWindow, submit, consume, canceled,
                                                               completionSignal, std::chrono::milliseconds(1)))
            return failure;

        // Last cancellation check: a token set after it does not revoke the result.
        if (canceled())
            return ErrorCode::ExternalAbort;

        output = std::move(results);
        childGuard.Commit();

        // Count successful public queries only, not internal shards.
        ++state.searchBatchSucceededCount;
        state.searchBatchSucceededQueries.fetch_add(count, std::memory_order_relaxed);
        return ErrorCode::Success;
    }
    catch (const std::exception &error)
    {
        SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "QueryCache batch failed: %s\n", error.what());
        return ErrorCode::Fail;
    }
    catch (...)
    {
        SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "QueryCache batch failed with unknown error\n");
        return ErrorCode::Fail;
    }
}

// Seals this generation for good; after a proven drain the parent may build a fresh runtime.
PostingShutdownReport RVectorRuntime::StopAndDrain() noexcept
{
    return m_impl->Stop();
}

} // namespace RVECTOR
} // namespace SPTAG
