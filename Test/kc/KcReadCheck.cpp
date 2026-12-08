// rvector_kc_read_check, a correctness check of the remote posting
// data plane without the GPU or the index load.
//
// It reads the same posting block runs twice and compares the bytes:
//   reference  the local posting file through Helper::NativeAioBatch (opened O_RDONLY|O_DIRECT,
//              its own AIO context; the file is never written);
//   remote     kcstore through the kcnet batch (KcPostingSource::StartBatch, KcDataMode=grpc)
//              and through the synchronous path (ReadNow, used by FileIO::MultiGet).
// The requests are built exactly as ExtraDynamicSearcher::AsyncSearch::Submit builds them: the
// posting's block ids from the block mapping, split into runs of at most 32 consecutive blocks,
// offset = first block * 4096, length = run blocks * 4096, destination = the run's first page in
// the posting's page buffer. Several threads run batches at once, as the CPU workers do.
//
// Usage:
//   rvector_kc_read_check --index DIR --store URI [--mode grpc] [--object rvector-postings]
//       [--postings 2000] [--per-batch 56] [--threads 8] [--seed 1]
// Prints one line per path and "READ_CHECK_PASS" when every byte matched.
#include "inc/Core/Common.h"
#include "inc/Core/SPANN/RemotePostingSource.h"
#include "inc/Core/RVector/Pipeline/PostingBlockRuns.h"
#include "inc/Helper/NativeAioBatch.h"
#include "inc/Kc/KcPostingSource.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace
{

using SPTAG::Helper::AsyncReadRequest;
using SPTAG::Helper::PostingReadBatch;

void Require(bool condition, const std::string &message)
{
    if (!condition)
        throw std::runtime_error(message);
}

struct Arguments
{
    std::string index;         // index directory (ssdmapping, the posting file)
    std::string store;         // kcstore address
    std::string mode = "grpc"; // KcDataMode of the remote reads
    std::string object = "rvector-postings";
    int postings = 2000; // postings read in total
    int perBatch = 56;   // postings per batch (one search reads H = 56)
    int threads = 8;     // concurrent batches
    unsigned seed = 1;
};

Arguments Parse(int argc, char **argv)
{
    Arguments a;
    for (int index = 1; index < argc; ++index)
    {
        const std::string name = argv[index];
        Require(index + 1 < argc, "missing value for " + name);
        const std::string value = argv[++index];
        if (name == "--index")
            a.index = value;
        else if (name == "--store")
            a.store = value;
        else if (name == "--mode")
            a.mode = value;
        else if (name == "--object")
            a.object = value;
        else if (name == "--postings")
            a.postings = std::stoi(value);
        else if (name == "--per-batch")
            a.perBatch = std::stoi(value);
        else if (name == "--threads")
            a.threads = std::stoi(value);
        else if (name == "--seed")
            a.seed = static_cast<unsigned>(std::stoul(value));
        else
            throw std::runtime_error("unknown option " + name);
    }
    Require(!a.index.empty() && !a.store.empty(), "--index and --store are required");
    Require(a.postings > 0 && a.perBatch > 0 && a.threads > 0, "counts must be positive");
    return a;
}

// The block mapping (ssdmapping): row p = [posting bytes (< 0 = none), block id 0, ...].
struct Mapping
{
    std::size_t rows = 0;
    std::size_t columns = 0;
    std::vector<std::int64_t> values;

    bool Blocks(std::size_t posting, std::vector<std::int64_t> &blocks) const
    {
        const std::int64_t *row = values.data() + posting * columns;
        if (row[0] <= 0)
            return false;
        const std::size_t count = (static_cast<std::size_t>(row[0]) + 4095) / 4096;
        if (count + 1 > columns)
            return false;
        blocks.assign(row + 1, row + 1 + count);
        return true;
    }
};

Mapping ReadMapping(const std::string &path)
{
    FILE *file = std::fopen(path.c_str(), "rb");
    Require(file != nullptr, "cannot open " + path);
    std::int32_t header[2] = {0, 0};
    Require(std::fread(header, sizeof(header), 1, file) == 1, "cannot read " + path);
    Mapping mapping;
    mapping.rows = static_cast<std::size_t>(header[0]);
    mapping.columns = static_cast<std::size_t>(header[1]);
    mapping.values.resize(mapping.rows * mapping.columns);
    Require(std::fread(mapping.values.data(), sizeof(std::int64_t), mapping.values.size(), file) ==
                mapping.values.size(),
            "truncated " + path);
    std::fclose(file);
    return mapping;
}

// Page buffers of one batch (4 KB aligned, as O_DIRECT needs) and its requests.
struct BatchBuffers
{
    std::vector<std::unique_ptr<char, decltype(&std::free)>> pages;
    std::vector<AsyncReadRequest> requests;
};

// Builds the requests of `postings` into fresh page buffers, as AsyncSearch::Submit does.
BatchBuffers BuildBatch(const Mapping &mapping, const std::vector<std::size_t> &postings)
{
    BatchBuffers batch;
    std::vector<std::int64_t> blocks;
    std::vector<SPTAG::RVECTOR::BlockRun> runs;
    for (const std::size_t posting : postings)
    {
        if (!mapping.Blocks(posting, blocks))
            continue;
        void *memory = nullptr;
        Require(posix_memalign(&memory, 4096, blocks.size() * 4096) == 0, "out of memory");
        std::memset(memory, 0, blocks.size() * 4096);
        batch.pages.emplace_back(static_cast<char *>(memory), &std::free);

        runs.clear();
        SPTAG::RVECTOR::SplitIntoBlockRuns(blocks, SPTAG::RVECTOR::kMaxBlocksPerReadRequest, runs);
        for (const auto &run : runs)
        {
            AsyncReadRequest request;
            request.m_offset = static_cast<std::uint64_t>(blocks[run.firstIndex]) * 4096;
            request.m_readSize = run.blockCount * 4096;
            request.m_buffer = batch.pages.back().get() + run.firstIndex * 4096;
            request.m_status = 0; // file 0
            request.m_success = false;
            batch.requests.push_back(request);
        }
    }
    return batch;
}

// Drives a batch to its end through the common interface (as the CPU pipeline does).
bool Drive(PostingReadBatch &batch)
{
    while (!batch.Done())
    {
        if (!batch.Progress())
            std::this_thread::sleep_for(std::chrono::microseconds(20));
    }
    return batch.Success();
}

// Compares two batches built from the same postings, page by page.
bool SameBytes(const BatchBuffers &left, const BatchBuffers &right)
{
    if (left.requests.size() != right.requests.size())
        return false;
    for (std::size_t i = 0; i < left.requests.size(); ++i)
    {
        if (std::memcmp(left.requests[i].m_buffer, right.requests[i].m_buffer,
                        left.requests[i].m_readSize) != 0)
            return false;
    }
    return true;
}

} // namespace

int main(int argc, char **argv)
{
    try
    {
        const Arguments a = Parse(argc, argv);
        // Only grpc reads remote bytes; File is the value an unknown name leaves in place.
        SPTAG::SPANN::PostingDataMode mode = SPTAG::SPANN::PostingDataMode::File;
        Require(SPTAG::SPANN::ParsePostingDataMode(a.mode, mode) &&
                    (mode == SPTAG::SPANN::PostingDataMode::Grpc ||
                     mode == SPTAG::SPANN::PostingDataMode::GrpcOpt),
                "--mode must be grpc or grpc-opt");

        // ---- Setup: mapping, local file + AIO context, remote source -------------------------
        const Mapping mapping = ReadMapping(a.index + "/ssdmapping");
        const std::string postingPath = a.index + "/ssdmapping_postings";
        const int descriptor = ::open(postingPath.c_str(), O_RDONLY | O_DIRECT);
        Require(descriptor >= 0, "cannot open " + postingPath + " read-only");

        SPTAG::Kc::RegisterKcPostingSource();
        SPTAG::SPANN::RemotePostingSettings settings;
        settings.mode = mode;
        settings.address = a.store;
        settings.postingObject = a.object;
        settings.workerThreads = a.threads;
        std::string error;
        auto remote = SPTAG::SPANN::RemotePostingSourceFactorySlot()(settings, error);
        Require(remote != nullptr, "remote source: " + error);
        std::printf("remote: %s\n", remote->Describe().c_str());

        // Random postings (with a non-empty mapping entry), split into batches.
        std::mt19937_64 random(a.seed);
        std::uniform_int_distribution<std::size_t> pick(0, mapping.rows - 1);
        std::vector<std::vector<std::size_t>> batches(
            static_cast<std::size_t>((a.postings + a.perBatch - 1) / a.perBatch));
        for (int i = 0; i < a.postings; ++i)
            batches[static_cast<std::size_t>(i / a.perBatch)].push_back(pick(random));

        // ---- Threads: each takes the next batch and reads it three ways ---------------------
        std::atomic<std::size_t> nextBatch{0};
        std::atomic<std::uint64_t> asyncBytes{0}, syncBytes{0}, requests{0};
        std::atomic<int> mismatches{0}, failures{0};
        std::mutex errorMutex;
        std::string firstError;

        auto worker = [&]() {
            aio_context_t context = 0;
            Require(syscall(__NR_io_setup, 64, &context) == 0, "io_setup failed");
            try
            {
                for (std::size_t b = nextBatch.fetch_add(1); b < batches.size();
                     b = nextBatch.fetch_add(1))
                {
                    BatchBuffers local = BuildBatch(mapping, batches[b]);
                    BatchBuffers viaBatch = BuildBatch(mapping, batches[b]);
                    BatchBuffers viaSync = BuildBatch(mapping, batches[b]);
                    const int count = static_cast<int>(local.requests.size());

                    SPTAG::Helper::NativeAioBatch native({{descriptor, context}},
                                                         local.requests.data(), count);
                    auto kcBatch = remote->StartBatch(viaBatch.requests.data(), count);
                    const bool nativeOk = Drive(native);
                    const bool kcOk = Drive(*kcBatch);
                    const bool syncOk = remote->ReadNow(viaSync.requests.data(), count);

                    if (!nativeOk || !kcOk || !syncOk)
                    {
                        failures.fetch_add(1);
                        std::lock_guard<std::mutex> lock(errorMutex);
                        if (firstError.empty())
                            firstError = "batch " + std::to_string(b) + " failed (native " +
                                         std::to_string(nativeOk) + ", kc batch " +
                                         std::to_string(kcOk) + ", kc sync " +
                                         std::to_string(syncOk) + ")";
                        continue;
                    }
                    if (!SameBytes(local, viaBatch) || !SameBytes(local, viaSync))
                        mismatches.fetch_add(1);

                    std::uint64_t bytes = 0;
                    for (const auto &request : local.requests)
                        bytes += request.m_readSize;
                    asyncBytes.fetch_add(bytes);
                    syncBytes.fetch_add(bytes);
                    requests.fetch_add(static_cast<std::uint64_t>(count));
                }
            }
            catch (const std::exception &failure)
            {
                failures.fetch_add(1);
                std::lock_guard<std::mutex> lock(errorMutex);
                if (firstError.empty())
                    firstError = failure.what();
            }
            syscall(__NR_io_destroy, context);
        };

        const auto started = std::chrono::steady_clock::now();
        std::vector<std::thread> threads;
        for (int t = 0; t < a.threads; ++t)
            threads.emplace_back(worker);
        for (auto &thread : threads)
            thread.join();
        const double seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        ::close(descriptor);

        // ---- Report ----------------------------------------------------------------------------
        const auto counters = SPTAG::Kc::ReadKcReadCounters();
        std::printf(
            "batches=%zu requests=%llu bytes_per_path=%llu seconds=%.2f mismatched_batches=%d "
            "failed_batches=%d\n",
            batches.size(), static_cast<unsigned long long>(requests.load()),
            static_cast<unsigned long long>(asyncBytes.load()), seconds, mismatches.load(),
            failures.load());
        std::printf("kc_counters calls=%llu ranges=%llu bytes=%llu batches=%llu sync_reads=%llu "
                    "failed=%llu\n",
                    static_cast<unsigned long long>(counters.calls),
                    static_cast<unsigned long long>(counters.ranges),
                    static_cast<unsigned long long>(counters.bytes),
                    static_cast<unsigned long long>(counters.batches),
                    static_cast<unsigned long long>(counters.syncReads),
                    static_cast<unsigned long long>(counters.failedBatches));
        if (!firstError.empty())
            std::printf("first error: %s\n", firstError.c_str());

        // The remote bytes delivered must equal both paths' bytes (async + sync).
        const bool bytesMatch = counters.bytes == asyncBytes.load() + syncBytes.load();
        const bool pass = mismatches.load() == 0 && failures.load() == 0 && bytesMatch;
        std::printf("%s\n", pass ? "READ_CHECK_PASS" : "READ_CHECK_FAIL");
        return pass ? 0 : 1;
    }
    catch (const std::exception &error)
    {
        std::fprintf(stderr, "FAIL %s\n", error.what());
        return 1;
    }
}
