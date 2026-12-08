// Common interface of one batch of posting block reads.
//
// The RVector asynchronous search (ExtraDynamicSearcher::AsyncSearch) fills an array of
// AsyncReadRequest (file offset, byte count, destination inside a page buffer) and then drives a
// batch with Progress() until Done(). Two implementations exist:
//   - NativeAioBatch (NativeAioBatch.h): the local posting file through Linux native AIO, the
//     original path (KcDataMode=file);
//   - the kcnet batch (inc/Kc/KcPostingSource.h, built only with RVECTOR_KC): the same ranges read
//     from kcstore over gRPC (KcDataMode=grpc).
// Both follow the same contract, so the search state machine does not know which one it drives.
#pragma once

namespace SPTAG::Helper
{

class PostingReadBatch
{
  public:
    // The destructor of an unfinished batch must cancel and drain what is in flight before it
    // returns: the caller frees the request array and the destination buffers right afterwards.
    virtual ~PostingReadBatch() = default;

    // One bounded, non-blocking step (submit and/or poll). Returns true when anything was
    // submitted or completed, so a caller with nothing else to do can back off on false.
    virtual bool Progress() noexcept = 0;

    // Stops submitting; later Progress() calls drain (and, where possible, cancel) what is still
    // in flight. A cancelled batch never reports Success().
    virtual void Cancel() noexcept = 0;

    // True when nothing is in flight and either the batch was cancelled or every request was
    // submitted and completed.
    virtual bool Done() const noexcept = 0;

    // True when Done() and every request was read completely and successfully.
    virtual bool Success() const noexcept = 0;

    // True while accepted requests have not completed (their destination buffers may still be
    // written).
    virtual bool HasPending() const noexcept = 0;
};

} // namespace SPTAG::Helper
