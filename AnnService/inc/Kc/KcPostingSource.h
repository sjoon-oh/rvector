// The kcnet implementation of the remote posting data plane.
//
// Built only with RVECTOR_KC (library SPTAGKc, links libkcclient.so). A program that wants the
// remote KcDataMode values calls RegisterKcPostingSource() once at the start of main, before it
// loads an index; the FILEIO store of the index then creates one KcPostingSource through the
// factory (inc/Core/SPANN/RemotePostingSource.h):
//   grpc   opens KcPostingObject (the bytes of the index's posting file) on the store at
//          KcStoreAddress; the asynchronous search reads its block runs with kc_submit and
//          kc_poll (KcReadBatch), the synchronous path with kc_read.
#pragma once

#include <cstdint>
#include <string>

namespace SPTAG::Kc
{

// Puts the kcnet factory into SPANN::RemotePostingSourceFactorySlot(). Idempotent; call before
// the first index load (the slot is read without a lock while an index loads).
void RegisterKcPostingSource();

// Process-wide read counters of every kcnet posting client this process opened (live and closed
// ones), for the drivers' window deltas. The kc_* fields come from kc_client_stats; the batch
// fields are counted by this adapter.
struct KcReadCounters
{
    std::uint64_t calls = 0;  // gRPC calls
    std::uint64_t ranges = 0; // ranges read
    std::uint64_t bytes = 0;  // payload bytes delivered into the search's buffers
    std::uint64_t callNs = 0; // wall time inside gRPC calls, summed over calls
    std::uint64_t copyNs = 0; // client-side copy time, summed

    std::uint64_t batches = 0;         // asynchronous batches submitted (KcReadBatch)
    std::uint64_t failedBatches = 0;   // batches that ended with an error
    std::uint64_t deferredSubmits = 0; // kc_submit calls refused while the ticket table was full
    std::uint64_t syncReads = 0;       // synchronous ReadNow calls (FileIO::MultiGet)
    std::uint64_t clients = 0;         // kcnet clients opened so far
    std::uint64_t requestRanges = 0;   // ranges the searches asked for
    std::uint64_t sentRanges = 0;      // ranges sent after merging neighbours
};

KcReadCounters ReadKcReadCounters();

// One line per data plane opened so far ("mode=grpc address=... object=... bytes=..."), for logs.
std::string DescribeKcDataPlanes();

} // namespace SPTAG::Kc
