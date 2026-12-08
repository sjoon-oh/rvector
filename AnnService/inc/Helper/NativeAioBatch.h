// Non-blocking, step-driven wrapper around one batch of Linux native AIO reads (Linux builds
// without io_uring only).
#pragma once

#include "inc/Helper/AsyncFileReader.h"
// NativeAioBatch implements the common read-batch interface, so
// the asynchronous search can drive it or a remote (kcnet) batch through one pointer type.
#include "inc/Helper/PostingReadBatch.h"

namespace SPTAG::Helper
{

// An exclusive physical context is borrowed from the searcher's channel lease.
// The caller retains the files and destination buffers until Done() is true.
struct NativeAioFile
{
    // File descriptor to read from (borrowed).
    int descriptor = -1;

    // Native AIO context to submit to (borrowed).
    aio_context_t context = 0;
};

// Header of the completion ring that the kernel maps into the process for every native AIO
// context (struct aio_ring in fs/aio.c). The value returned by io_setup is the address of this
// ring, so the consumer and producer indexes can be read without a system call.
struct AioRingHeader
{
    unsigned id;
    unsigned nr;               // number of event slots in the ring
    unsigned head;             // consumer index, advanced by the kernel in io_getevents
    unsigned tail;             // producer index, advanced by the kernel when a request completes
    unsigned magic;            // equals kAioRingMagic for a ring with the layout assumed here
    unsigned compatFeatures;
    unsigned incompatFeatures; // 0 for the layout assumed here
    unsigned headerLength;     // equals sizeof(AioRingHeader)
};

constexpr unsigned kAioRingMagic = 0xa10a10a1;

// Returns false only when the ring proves that no completion event is queued, so an
// io_getevents(min_nr = 0) call could not return anything. Any doubt (null pointer or a header
// that does not look like the assumed layout) returns true and the caller issues the system call.
bool AioRingMayHaveEvents(const void *ring) noexcept;

// Process-wide totals of what the kernel accepted: `requests` counts the read requests (iocbs)
// and `bytes` their total size. One request may cover several 4 KB blocks of a posting.
struct NativeAioSubmitCounters
{
    std::uint64_t requests = 0;
    std::uint64_t bytes = 0;
};

// Sums the submit counters of all threads. Safe to call while searches run; the totals are
// approximate in that case because the threads keep counting.
NativeAioSubmitCounters ReadNativeAioSubmitCounters() noexcept;

// One batch of read requests. Call Progress() until Done(), then check Success() before using the
// read buffers. Use from one thread at a time. The destructor cancels and drains unfinished I/O, so it may
// block briefly.
// Derives from PostingReadBatch.
class NativeAioBatch final : public PostingReadBatch
{
  public:
    // files are borrowed contexts indexed by file number; requests is a caller-owned array of
    // `count` entries that must outlive the batch. Invalid input throws.
    NativeAioBatch(std::vector<NativeAioFile> files, AsyncReadRequest *requests, int count);
    ~NativeAioBatch() override;
    NativeAioBatch(const NativeAioBatch &) = delete;
    NativeAioBatch &operator=(const NativeAioBatch &) = delete;

    // Each call performs bounded submission/poll work; getevents never waits.
    bool Progress() noexcept override;

    // Stops submitting; later Progress() calls cancel and drain what is still in flight.
    void Cancel() noexcept override;

    // True when nothing is in flight and either the batch was cancelled or every request was
    // submitted.
    bool Done() const noexcept override;

    // True when Done() and every completion was an exact, successful full read.
    bool Success() const noexcept override;

    // True while accepted requests have not completed (the kernel may still write the buffers).
    bool HasPending() const noexcept override;

  private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace SPTAG::Helper
