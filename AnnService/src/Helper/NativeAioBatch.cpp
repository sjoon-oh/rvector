// Implementation of NativeAioBatch: a non-blocking, step-driven wrapper around one batch of
// Linux native AIO (io_submit / io_getevents / io_cancel) block reads. The caller repeatedly
// calls Progress() until Done(), then checks Success() and scores the read buffers itself.
// Compiled only for Linux without URING.
#include "inc/Helper/NativeAioBatch.h"

#include <atomic>
#include <cerrno>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace SPTAG::Helper
{

namespace
{

// Submit counters owned by one thread. Only the owning thread writes them (plain load
// + store, no locked instruction) and any thread may read them. The cache-line alignment keeps
// two threads' counters apart, so counting never makes the workers contend with each other.
struct alignas(64) ThreadAioCounters
{
    std::atomic<std::uint64_t> requests{0};
    std::atomic<std::uint64_t> bytes{0};
};

// All per-thread counters ever created. The structures are intentionally never freed: a thread
// may exit before the totals are read, and the number of threads of a process is small.
std::mutex &AioCounterRegistryMutex()
{
    static std::mutex mutex;
    return mutex;
}

std::vector<ThreadAioCounters *> &AioCounterRegistry()
{
    static std::vector<ThreadAioCounters *> registry;
    return registry;
}

// Counters of the calling thread, registered on first use.
ThreadAioCounters &LocalAioCounters()
{
    thread_local ThreadAioCounters *local = [] {
        auto *created = new ThreadAioCounters();
        std::lock_guard<std::mutex> guard(AioCounterRegistryMutex());
        AioCounterRegistry().push_back(created);
        return created;
    }();
    return *local;
}

// Adds `amount` to a counter that only the calling thread writes.
void Count(std::atomic<std::uint64_t> &counter, std::uint64_t amount = 1) noexcept
{
    counter.store(counter.load(std::memory_order_relaxed) + amount, std::memory_order_relaxed);
}

} // namespace

bool AioRingMayHaveEvents(const void *ring) noexcept
{
    if (ring == nullptr)
        return true;

    // A header that does not look like the layout assumed here is not trusted: let the kernel
    // answer through the system call.
    const auto *header = static_cast<const AioRingHeader *>(ring);
    if (header->magic != kAioRingMagic || header->incompatFeatures != 0 ||
        header->headerLength != sizeof(AioRingHeader))
        return true;

    // The kernel stores an event first and advances tail afterwards, so the acquire load of tail
    // guarantees that every event below it is visible. head is only advanced by the kernel inside
    // io_getevents, which this consumer calls itself, so a relaxed load is enough.
    const unsigned tail = __atomic_load_n(&header->tail, __ATOMIC_ACQUIRE);
    const unsigned head = __atomic_load_n(&header->head, __ATOMIC_RELAXED);
    return head != tail;
}

NativeAioSubmitCounters ReadNativeAioSubmitCounters() noexcept
{
    NativeAioSubmitCounters total;
    std::lock_guard<std::mutex> guard(AioCounterRegistryMutex());
    for (const auto *counters : AioCounterRegistry())
    {
        total.requests += counters->requests.load(std::memory_order_relaxed);
        total.bytes += counters->bytes.load(std::memory_order_relaxed);
    }
    return total;
}

// Private state of one batch. All per-request arrays are sized once in the constructor and
// never resized afterwards, because the kernel holds raw pointers into `controls` while I/O is
// in flight. Used from one thread at a time (no internal locking).
class NativeAioBatch::Impl
{
  public:
    // Borrowed AIO contexts and file descriptors, indexed by file number (m_status >> 16).
    std::vector<NativeAioFile> files;

    // Caller-owned request array of `count` entries; must outlive the batch (see header).
    AsyncReadRequest *requests;

    // One iocb per request, at the same index as `requests`; `byFile` groups pointers into it.
    std::vector<iocb> controls;
    std::vector<std::vector<iocb *>> byFile;

    // Per file: iocbs accepted by the kernel so far (a prefix of byFile[file]) and completions
    // retired so far. In flight = submitted - retired.
    std::vector<int> submitted, retired;

    // Per request flags: accepted by io_submit / its completion event was consumed.
    std::vector<unsigned char> accepted, completed;
    std::vector<io_event> events;

    // Batch totals over all files. The batch is drained when retired == submitted.
    int totalSubmitted = 0, totalRetired = 0;

    // `stopping`: stop submitting and only drain (set by an error or Cancel()). `exact`: stays
    // true while every completion was valid and a full-size successful read.
    bool stopping = false, exact = true;

    // Validates the request spans and prepares one PREAD iocb per request (nothing is submitted
    // here). Throws std::invalid_argument on a bad argument or file/request combination, before any
    // I/O can be in flight. Takes ownership of the NativeAioFile list but not of the requests.
    Impl(std::vector<NativeAioFile> ownedFiles, AsyncReadRequest *reads, int count)
        : files(std::move(ownedFiles)), requests(reads)
    {
        if (count < 0 || (count && !requests))
            throw std::invalid_argument("Invalid native AIO batch");
        // Allocate everything before any IOCB can become kernel-owned. These
        // arrays never resize while asynchronous I/O can reference their bytes.
        controls.resize(count);
        byFile.resize(files.size());
        submitted.resize(files.size());
        retired.resize(files.size());
        accepted.resize(count);
        completed.resize(count);
        events.resize(count);
        
        const auto maximum = std::uint64_t((std::numeric_limits<std::int64_t>::max)());

        // For every request: check file index, descriptor, context, buffer and that offset+size fits
        // in a signed 64-bit offset; then fill its iocb. aio_data points back at the request.
        for (int index = 0; index < count; ++index)
        {
            auto &read = requests[index];
            const int file = read.m_status >> 16;

            if (read.m_status < 0 || std::size_t(file) >= files.size() || files[file].descriptor < 0 ||
                !files[file].context || (read.m_readSize && !read.m_buffer) || read.m_readSize > maximum ||
                read.m_offset > maximum - read.m_readSize)
                throw std::invalid_argument("Invalid native AIO request/file span");
            read.m_success = false;

            auto &control = controls[index];
            control = {};
            control.aio_data = reinterpret_cast<std::uintptr_t>(&read);
            control.aio_lio_opcode = IOCB_CMD_PREAD;
            control.aio_fildes = files[file].descriptor;
            control.aio_buf = reinterpret_cast<std::uintptr_t>(read.m_buffer);
            control.aio_nbytes = read.m_readSize;
            control.aio_offset = read.m_offset;

            byFile[file].push_back(&control);
        }
    }

    // Consumes one completion event that came from `file`'s context. The event must refer to one of
    // this batch's iocbs (matched by address), that was accepted, belongs to this file and was not
    // retired before; otherwise the batch is marked inexact and stops submitting. A completion
    // counts as success only for a full-size read with res2 == 0. Never throws.
    void Collect(const io_event &event, std::size_t file) noexcept
    {
        const auto base = reinterpret_cast<std::uintptr_t>(controls.data());
        const auto object = static_cast<std::uintptr_t>(event.obj);
        if (object < base || (object - base) % sizeof(iocb) || (object - base) / sizeof(iocb) >= controls.size())
        {
            stopping = true;
            exact = false;
            return;
        }
        const auto index = (object - base) / sizeof(iocb);
        auto &read = requests[index];
        if (!accepted[index] || completed[index] || std::size_t(read.m_status >> 16) != file ||
            event.data != reinterpret_cast<std::uintptr_t>(&read))
        {
            stopping = true;
            exact = false;
            return;
        }
        completed[index] = 1;
        ++retired[file];
        ++totalRetired;
        const auto bytes = static_cast<std::int64_t>(event.res);
        read.m_success = event.res2 == 0 && bytes >= 0 && std::uint64_t(bytes) == read.m_readSize;
        if (!read.m_success)
        {
            exact = false;
            stopping = true;
        }
    }

    // One bounded step for every file: (1) submit the remaining iocbs unless stopping, (2) poll
    // completions without blocking, (3) when stopping, cancel what is still in flight. Returns
    // true if anything was submitted or retired, so callers can back off when it returns false.
    bool Progress() noexcept
    {
        bool progress = false;
        for (std::size_t file = 0; file < files.size(); ++file)
        {
            if (!stopping && std::size_t(submitted[file]) < byFile[file].size())
            {
                // io_submit may accept only a prefix of the offered iocbs; `count` is the number
                // taken. A return larger than `remaining` is treated as a protocol error below.
                // The error branch below reads errno right after this call, so it sees io_submit's.
                const auto remaining = byFile[file].size() - submitted[file];
                auto **next = byFile[file].data() + submitted[file];
                const auto count = syscall(__NR_io_submit, files[file].context, remaining, next);

                // Mark the accepted prefix of this file's iocbs.
                if (count > 0 && std::size_t(count) <= remaining)
                {
                    std::uint64_t acceptedBytes = 0;
                    for (long offset = 0; offset < count; ++offset)
                    {
                        const auto index = byFile[file][submitted[file] + offset] - controls.data();
                        accepted[index] = 1;
                        acceptedBytes += controls[index].aio_nbytes;
                    }

                    // Per-thread totals for the benchmark driver and tests.
                    Count(LocalAioCounters().requests, std::uint64_t(count));
                    Count(LocalAioCounters().bytes, acceptedBytes);
                    submitted[file] += count;
                    totalSubmitted += count;
                    progress = true;
                }

                // Hard submit error (not EAGAIN/EINTR): stop submitting and drain; EAGAIN/EINTR just
                // retry on the next Progress() call.
                else if ((count < 0 && errno != EAGAIN && errno != EINTR) ||
                         (count > 0 && std::size_t(count) > remaining))
                {
                    exact = false;
                    stopping = true;
                }
            }

            // Poll step: reap up to `pending` completions of this file. min_nr is 0 and the timeout
            // is zero, so io_getevents returns immediately.
            const auto pending = submitted[file] - retired[file];
            if (!pending)
                continue;

            // Not while cancelling: when this file's completion ring is empty, io_getevents could
            // not return an event, so the call is skipped. A completion shows up in the ring as
            // soon as the kernel finishes it and is collected by a later Progress() call.
            const bool ringCheck = !stopping;
            if (ringCheck && !AioRingMayHaveEvents(reinterpret_cast<const void *>(files[file].context)))
            {
                continue;
            }

            // As for the submit above, the error branch reads errno right after the call, so it
            // sees io_getevents's.
            timespec timeout{};
            const auto count = syscall(__NR_io_getevents, files[file].context, 0, pending, events.data(), &timeout);

            // Normal case: feed each event to Collect().
            if (count > 0 && count <= pending)
            {
                for (long event = 0; event < count; ++event)
                    Collect(events[event], file);
                progress = true;
            }

            // Hard poll error or more events than were pending: stop and drain.
            else if ((count < 0 && errno != EAGAIN && errno != EINTR) || count > pending)
            {
                exact = false;
                stopping = true;
            }

            // A failed query is not a free buffer. Retire every accepted IOCB through completion or
            // successful cancellation before releasing it. Cancel step: ask the kernel to cancel
            // every accepted but unretired iocb of this file. A successful cancel returns the
            // completion event synchronously, which is retired here; if cancel is refused the iocb
            // stays in flight and is retried on the next Progress() call.
            if (stopping)
            {
                for (int index = 0; index < submitted[file]; ++index)
                {
                    auto *control = byFile[file][index];
                    if (completed[control - controls.data()])
                        continue;
                    io_event event{};
                    const auto result = syscall(__NR_io_cancel, files[file].context, control, &event);
                    if (result == 0)
                    {
                        Collect(event, file);
                        progress = true;
                    }
                }
            }
        }
        return progress;
    }
};

// Takes the files and requests, forwards to Impl (which validates and throws on bad input).
NativeAioBatch::NativeAioBatch(std::vector<NativeAioFile> files, AsyncReadRequest *requests, int count)
    : impl_(std::make_unique<Impl>(std::move(files), requests, count))
{
}

NativeAioBatch::~NativeAioBatch()
{
    // Normal scheduler retirement is already drained. Exceptional owner teardown
    // must still preserve kernel buffer ownership; never silently abandon I/O.
    if (!Done())
    {
        Cancel();
        while (!Done())
            if (!Progress())
                std::this_thread::sleep_for(std::chrono::microseconds(30));
    }
}

// Public wrappers over Impl. Cancel() does not touch the kernel itself: it only makes the
// next Progress() calls stop submitting and cancel/drain what is in flight.
bool NativeAioBatch::Progress() noexcept
{
    return impl_->Progress();
}
void NativeAioBatch::Cancel() noexcept
{
    impl_->stopping = true;
    impl_->exact = false;
}

// Done once nothing is in flight and either submission stopped or every request was submitted.
bool NativeAioBatch::Done() const noexcept
{
    return impl_->totalRetired == impl_->totalSubmitted &&
           (impl_->stopping || std::size_t(impl_->totalSubmitted) == impl_->controls.size());
}

// True only when drained and every completion was an exact, successful full read.
bool NativeAioBatch::Success() const noexcept
{
    return Done() && impl_->exact;
}

// True while accepted iocbs have not yet been retired (kernel may still use the buffers).
bool NativeAioBatch::HasPending() const noexcept
{
    return impl_->totalSubmitted != impl_->totalRetired;
}

} // namespace SPTAG::Helper
