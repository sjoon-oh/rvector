// The posting data plane of a FILEIO index.
//
// By default (KcDataMode=file) the search reads posting blocks from the local posting file
// <ssdmapping>_postings with native AIO, as always. The other modes keep only the metadata of
// the index local (block mapping, ssdinfo, checksum, head index, PQ side files) and take the
// posting bytes from a storage service (kcstore of the kcnet framework):
//   grpc     every read batch is one gRPC call, the bytes travel inside the reply;
//   rdma     reserved for the distributed environment; refused.
//
// This header has no kcnet dependency. The core only sees the interface RemotePostingSource;
// the kcnet implementation (inc/Kc/KcPostingSource.h, built with RVECTOR_KC) puts a factory into
// RemotePostingSourceFactorySlot() before an index is loaded. A build or a program without that
// registration refuses every remote mode with a clear error.
#pragma once

#include "inc/Helper/AsyncFileReader.h"
#include "inc/Helper/PostingReadBatch.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>

namespace SPTAG::SPANN
{

// Where the posting bytes come from (parameter KcDataMode).
enum class PostingDataMode
{
    File,   // local posting file, native AIO (the original path)
    Grpc,   // kcstore, bytes inside gRPC replies (baseline gRPC)
    GrpcOpt, // kcstore over kcnet's optimized gRPC path (async calls, raw slices, streams)
    Rdma    // reserved
};

// "file", "grpc", "grpc-opt", "rdma" -> mode; false for any other name.
inline bool ParsePostingDataMode(const std::string &name, PostingDataMode &mode)
{
    if (name == "file")
        mode = PostingDataMode::File;
    else if (name == "grpc")
        mode = PostingDataMode::Grpc;
    else if (name == "grpc-opt")
        mode = PostingDataMode::GrpcOpt;
    else if (name == "rdma")
        mode = PostingDataMode::Rdma;
    else
        return false;
    return true;
}

inline const char *PostingDataModeName(PostingDataMode mode)
{
    switch (mode)
    {
    case PostingDataMode::File:
        return "file";
    case PostingDataMode::Grpc:
        return "grpc";
    case PostingDataMode::GrpcOpt:
        return "grpc-opt";
    case PostingDataMode::Rdma:
        return "rdma";
    }
    return "unknown";
}

// The settings of a remote data plane, copied from the index options (the Kc* parameters).
struct RemotePostingSettings
{
    PostingDataMode mode = PostingDataMode::File;
    std::string address;       // KcStoreAddress: gRPC target, e.g. unix:/run/user/1004/kc.sock
    std::string postingObject; // KcPostingObject: store object holding the posting file bytes
    int workerThreads = 0;     // KcWorkerThreads: client threads of async reads (0 = default)
};

// Remote source of the posting bytes. One instance per FILEIO store (index); every method may be
// called from many search threads at once.
class RemotePostingSource
{
  public:
    virtual ~RemotePostingSource() = default;

    // Starts reading `count` requests, each `m_readSize` bytes at byte `m_offset` of the posting
    // file into `m_buffer` (exactly what a native AIO request of the same entry would read). The
    // caller keeps the array and the buffers alive until the batch is Done() or destroyed; the
    // batch sets every request's m_success. Never returns null (throws on a bad argument).
    virtual std::unique_ptr<Helper::PostingReadBatch> StartBatch(Helper::AsyncReadRequest *requests,
                                                                 int count) = 0;

    // Blocking form of StartBatch for the synchronous search path (FileIO::MultiGet). Returns
    // true when every request was read completely.
    virtual bool ReadNow(Helper::AsyncReadRequest *requests, int count) = 0;

    // Size in bytes of the posting object.
    virtual std::uint64_t PostingObjectBytes() const = 0;

    // One line for the log and the diagnostics: mode, address, objects.
    virtual std::string Describe() const = 0;
};

// Creates the remote source of an index, or returns null and says why in `error`.
using RemotePostingSourceFactory = std::function<std::shared_ptr<RemotePostingSource>(
    const RemotePostingSettings &, std::string &)>;

// The process-wide factory. Empty until a kcnet-enabled program registers one (for example
// SPTAG::Kc::RegisterKcPostingSource() at the start of main); the FILEIO store reads it once
// when an index with a remote KcDataMode is loaded.
inline RemotePostingSourceFactory &RemotePostingSourceFactorySlot()
{
    static RemotePostingSourceFactory factory;
    return factory;
}

} // namespace SPTAG::SPANN
