// KcSearchServer, RVector in serve mode on the kcnet request plane.
//
// It loads a FILEIO index exactly like the SkewSearchWorkload driver (Load() below repeats the
// driver's Load() of Test/benchmark/SkewSearchWorkload.cpp line by line, with the same --param
// overrides), starts the request-plane server of libkcserve.so, and then serves query batches:
//   kc_server_next()  ->  Index::SearchIndexBatch()  ->  kc_server_reply() (top-k ids, distances)
// A load client (kcload) sends the batches over gRPC and computes latency, QPS and recall
// itself. The posting data plane is chosen with the same --param KcDataMode/... values as the
// driver (file or grpc).
//
// Threads: the main thread waits for SIGINT/SIGTERM; one serve thread ("kc-serve") runs the
// next/search/reply loop, so the library sees a single search caller like the driver's
// "drv-search" thread. The loop ends when a client sends Shutdown (kc_server_next returns 1;
// kcload --shutdown-at-end), the normal end, or the main thread stops the server after a signal.
// kc_server_stop frees the server and fails the batch being searched, so it must not run while
// the serve thread is between next() and reply(): see ServeGate.
//
// Usage:
//   KcSearchServerFloat --index DIR --listen URI --output NEW_DIR --gpu-target-mb N
//       [--workers 16] [--k 10] [--h 64] [--max-check 1024] [--ratio 2] [--cache-rows 8192]
//       [--radius-squared 1e9] [--max-batch 10000] [--rpc-threads 4] [--server-cpus LIST]
//       [--param Name=Value ...]
#include "inc/Core/Common/CommonUtils.h"
#include "inc/Core/SPANN/Index.h"
#include "inc/Core/SPANN/InMemoryPostingStore.h"
#include "inc/Core/VectorIndex.h"
#include "inc/Helper/NativeAioBatch.h"
#include "inc/Helper/SimpleIniReader.h"
#include "inc/Helper/ThreadName.h"
#include "inc/Kc/KcPostingSource.h"

#include <kc_serve.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <pthread.h>

namespace
{

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using SPTAG::BasicResult;
using SPTAG::ErrorCode;

// Element type of the index and of the query rows (same switch as the driver).
#ifndef RVECTOR_BENCH_VALUE_TYPE
#define RVECTOR_BENCH_VALUE_TYPE std::uint8_t
#endif
using Value = RVECTOR_BENCH_VALUE_TYPE;
constexpr SPTAG::VectorValueType kValueType = SPTAG::GetEnumValueType<Value>();
static_assert(kValueType == SPTAG::VectorValueType::UInt8 ||
                  kValueType == SPTAG::VectorValueType::Int8 ||
                  kValueType == SPTAG::VectorValueType::Float,
              "The server answers uint8, int8 or float32 queries");

// kcnet's element type code of the same rows.
constexpr std::uint32_t kKcDtype = kValueType == SPTAG::VectorValueType::Float   ? KC_DTYPE_FLOAT32
                                   : kValueType == SPTAG::VectorValueType::UInt8 ? KC_DTYPE_UINT8
                                                                                 : KC_DTYPE_INT8;
using Spann = SPTAG::SPANN::Index<Value>;

void Require(bool condition, const std::string &message)
{
    if (!condition)
        throw std::runtime_error(message);
}

void Success(ErrorCode status, const std::string &operation)
{
    Require(status == ErrorCode::Success,
            operation + " failed, code=" + std::to_string(static_cast<int>(status)));
}

std::string Number(double value)
{
    std::ostringstream text;
    text << std::setprecision(17) << value;
    return text.str();
}

std::uint64_t MonotonicNs()
{
    timespec now{};
    clock_gettime(CLOCK_MONOTONIC, &now);
    return static_cast<std::uint64_t>(now.tv_sec) * 1000000000ull +
           static_cast<std::uint64_t>(now.tv_nsec);
}

// ---- Command line ---------------------------------------------------------------------------

// The search fields mirror the driver's Arguments (same names and defaults).
struct Arguments
{
    fs::path index;
    fs::path output;
    std::string listen; // request-plane address: unix:/path or ipv4:0.0.0.0:port

    int workers = 16;
    int k = 10;
    int h = 64;
    int maxCheck = 1024;
    double ratio = 2;
    int cacheRows = 8192;
    int gpuTargetMB = 0;
    double radius = 1e9;

    // Request plane.
    int maxBatch = 10000;   // most queries per Search call (one driver step = 10,000)
    int rpcThreads = 0;     // gRPC handler threads (0 = libkcserve default)
    std::string serverCpus; // pins libkcserve's threads (empty = inherit)

    std::vector<std::pair<std::string, std::string>> parameters; // --param Name=Value
};

std::pair<std::string, std::string> SplitParameter(const std::string &value)
{
    const auto equal = value.find('=');
    Require(equal != std::string::npos && equal > 0, "Expected Name=Value, got " + value);
    return {value.substr(0, equal), value.substr(equal + 1)};
}

Arguments Parse(int argc, char **argv)
{
    Arguments a;
    for (int index = 1; index < argc; ++index)
    {
        const std::string name = argv[index];
        Require(index + 1 < argc, "Missing value for " + name);
        const std::string value = argv[++index];
        if (name == "--index")
            a.index = value;
        else if (name == "--output")
            a.output = value;
        else if (name == "--listen")
            a.listen = value;
        else if (name == "--workers")
            a.workers = std::stoi(value);
        else if (name == "--k")
            a.k = std::stoi(value);
        else if (name == "--h")
            a.h = std::stoi(value);
        else if (name == "--max-check")
            a.maxCheck = std::stoi(value);
        else if (name == "--ratio")
            a.ratio = std::stod(value);
        else if (name == "--cache-rows")
            a.cacheRows = std::stoi(value);
        else if (name == "--gpu-target-mb")
            a.gpuTargetMB = std::stoi(value);
        else if (name == "--radius-squared")
            a.radius = std::stod(value);
        else if (name == "--max-batch")
            a.maxBatch = std::stoi(value);
        else if (name == "--rpc-threads")
            a.rpcThreads = std::stoi(value);
        else if (name == "--server-cpus")
            a.serverCpus = value;
        else if (name == "--param")
            a.parameters.push_back(SplitParameter(value));
        else
            throw std::runtime_error("Unknown option " + name);
    }
    Require(!a.index.empty() && !a.output.empty() && !a.listen.empty(),
            "--index, --listen and --output are required");
    Require(!fs::exists(a.output), "Output " + a.output.string() + " exists");
    Require(a.workers > 0 && a.k > 0 && a.k <= a.h, "--workers must be positive, --k in 1..h");
    Require(a.gpuTargetMB > 0, "--gpu-target-mb is required and must be positive");
    Require(a.maxBatch > 0, "--max-batch must be positive");
    return a;
}

// ---- Index (the driver's Load(), Test/benchmark/SkewSearchWorkload.cpp) -----------------------

void Set(Spann &index, const std::string &name, const std::string &value)
{
    Success(index.SetParameter(name.c_str(), value.c_str(), "BuildSSDIndex"), "set " + name);
}

// As the driver: a known key reads back non-empty once set; an unknown one reads back empty.
void SetExtraParameter(Spann &index, const std::string &name, const std::string &value)
{
    Require(!value.empty(), "--param " + name + " needs a value");
    Set(index, name, value);
    Require(!index.GetParameter(name.c_str(), "BuildSSDIndex").empty(),
            "--param " + name + ": unknown index parameter");
}

// Loads the FILEIO index without SPFresh updates, with the search configuration. Every value and
// its order equal the driver's Load(), so a server and a driver run with the same options search
// the same configured index.
std::shared_ptr<Spann> Load(const Arguments &a)
{
    auto input = SPTAG::f_createIO();
    Require(input && input->Initialize((a.index / "indexloader.ini").c_str(), std::ios::in),
            "Cannot read indexloader.ini");

    SPTAG::Helper::IniReader ini;
    Success(ini.LoadIni(input), "read indexloader.ini");

    auto generic = SPTAG::VectorIndex::CreateInstance(SPTAG::IndexAlgoType::SPANN, kValueType);
    auto index = std::dynamic_pointer_cast<Spann>(generic);
    Require(bool(index), "Cannot create the SPANN index");
    Success(index->LoadConfig(ini), "load config");
    Success(index->SetParameter("IndexDirectory", a.index.c_str(), "Base"), "directory");

    // Search budget and threads: one search thread (the serve thread), as in the driver.
    Set(*index, "NumberOfThreads", std::to_string(a.workers));
    Set(*index, "SearchThreadNum", "1");
    Set(*index, "SearchInternalResultNum", std::to_string(a.h));
    Set(*index, "MaxCheck", std::to_string(a.maxCheck));
    Set(*index, "MaxDistRatio", Number(a.ratio));

    // No SPFresh updates (search only).
    Set(*index, "Update", "false");
    Set(*index, "AsyncMergeInSearch", "false");
    Set(*index, "LatencyLimit", "1000");

    Set(*index, "IOThreadsPerHandler", std::to_string(a.workers * 32 + 1 + 2 * a.workers + 16));

    // GPU QueryCache, same explicit values as the driver.
    Set(*index, "EnableGpuPosting", "true");
    Set(*index, "QueryCacheSize", std::to_string(a.cacheRows));
    Set(*index, "QueryCacheGpuTargetMB", std::to_string(a.gpuTargetMB));
    Set(*index, "QueryCacheCpuWorkers", std::to_string(a.workers));
    Set(*index, "QueryCacheMaxK", std::to_string((std::max)(a.k, a.h)));
    Set(*index, "QueryCacheRadiusSquared", Number(a.radius));
    Set(*index, "QueryCacheCoalesceReadyRequests", "true");
    Set(*index, "QueryCacheBatchWindow", "4");
    Set(*index, "QueryCachePendingQueueCapacity", "64");
    Set(*index, "GpuPostingRouteBatchSize", "1000");
    Set(*index, "QueryCacheCanonicalHostBudgetMB", "16384");
    Set(*index, "CpuSearchMaxActive", "32");

    for (const auto &parameter : a.parameters)
        SetExtraParameter(*index, parameter.first, parameter.second);
    Require(index->GetOptions()->m_storage == SPTAG::Storage::FILEIO,
            "The server needs a FILEIO index");

    std::vector<std::shared_ptr<SPTAG::Helper::DiskIO>> streams;
    const auto fileNames = index->GetIndexFiles();
    for (const auto &name : *fileNames)
    {
        auto stream = SPTAG::f_createIO();
        Require(stream &&
                    stream->Initialize((a.index / name).c_str(), std::ios::binary | std::ios::in),
                "Cannot open index file " + name);
        streams.push_back(std::move(stream));
    }
    Success(index->LoadIndexData(streams), "load FILEIO index");
    index->SetReady(true);

    // The QueryCache runtime is created now, before the first request arrives.
    Success(index->InitializeGpuPosting(), "create the GPU QueryCache runtime");
    return index;
}

// ---- Serving --------------------------------------------------------------------------------

// One served batch (times in ns; CLOCK_MONOTONIC like kc_search_batch::receive_ns).
struct BatchRecord
{
    std::uint64_t id = 0;
    std::uint32_t count = 0;
    std::uint64_t receiveNs = 0;
    std::uint64_t searchBeginNs = 0;
    std::uint64_t searchEndNs = 0;
    std::uint64_t replyEndNs = 0;
    int status = 0; // 0 = searched, else the ErrorCode of SearchIndexBatch
};

// What the serve thread did; read by the main thread after it joined.
struct ServeOutcome
{
    std::vector<BatchRecord> batches;
    std::string failure; // a kcnet error (the loop ended because of it)
    int endCode = 0;     // last kc_server_next return value
};

// Hand-over between the serve thread and the main thread. kc_server_stop (libkcserve) waits for a
// thread blocked in kc_server_next and then frees the server, but it also fails and frees a batch
// that is being searched; the serve thread would then read freed query rows and reply into a
// freed server. So after a signal the main thread first forbids the next round and waits until
// the serve thread is blocked in kc_server_next (or has ended) before it calls kc_server_stop.
struct ServeGate
{
    std::mutex mutex;
    bool stopRequested = false; // main thread: no further kc_server_next call
    bool inNext = false;        // serve thread: entering or blocked in kc_server_next
    std::uint64_t rounds = 0;   // serve thread: kc_server_next calls so far
    bool ended = false;         // serve thread: the loop has returned
};

// The next/search/reply loop of the serve thread (see ServeGate for the stop hand-over).
void ServeLoop(kc_server *server, Spann &index, const Arguments &a, std::uint32_t dim,
               ServeGate &gate, ServeOutcome &outcome)
{
    SPTAG::Helper::SetCurrentThreadName("kc-serve");
    outcome.batches.reserve(4096);

    // Reply arrays, reused: k ids and distances per query (-1 = no result).
    std::vector<std::int32_t> ids;
    std::vector<float> dists;
    std::vector<BasicResult> output;

    while (true)
    {
        // Announce the blocking call, unless a stop was requested.
        {
            std::lock_guard<std::mutex> lock(gate.mutex);
            if (gate.stopRequested)
                break;
            gate.inNext = true;
            ++gate.rounds;
        }
        kc_search_batch batch{};
        const int next = kc_server_next(server, &batch);
        {
            std::lock_guard<std::mutex> lock(gate.mutex);
            gate.inNext = false;
        }
        outcome.endCode = next;
        if (next == 1)
            break; // Shutdown from a client, or the main thread stopped the server
        if (next < 0)
        {
            outcome.failure = "kc_server_next failed (" + std::to_string(next) + ")";
            break;
        }

        BatchRecord record;
        record.id = batch.id;
        record.count = batch.count;
        record.receiveNs = batch.receive_ns;

        // The search itself: the batch's rows are count * dim elements, valid until the reply.
        const std::size_t entries = std::size_t(batch.count) * std::size_t(a.k);
        ids.assign(entries, -1);
        dists.assign(entries, 0.0f);
        record.searchBeginNs = MonotonicNs();
        ErrorCode status = ErrorCode::Success;
        try
        {
            status = index.SearchIndexBatch(batch.queries, kValueType, SPTAG::DimensionType(dim),
                                            int(batch.count), a.k, output);
        }
        catch (const std::exception &error)
        {
            std::cerr << "SearchIndexBatch threw: " << error.what() << std::endl;
            status = ErrorCode::Fail;
        }
        record.searchEndNs = MonotonicNs();
        record.status = static_cast<int>(status);

        // Results are laid out [count, k]; a failed search answers with empty rows (-1).
        if (status == ErrorCode::Success && output.size() == entries)
        {
            for (std::size_t entry = 0; entry < entries; ++entry)
            {
                ids[entry] = static_cast<std::int32_t>(output[entry].VID);
                dists[entry] = output[entry].Dist;
            }
        }

        const int replied = kc_server_reply(server, &batch, ids.data(), dists.data());
        record.replyEndNs = MonotonicNs();
        outcome.batches.push_back(record);
        if (replied < 0)
        {
            outcome.failure = "kc_server_reply failed (" + std::to_string(replied) + ")";
            break;
        }
    }
}

} // namespace

int main(int argc, char **argv)
{
    // SIGINT/SIGTERM are taken by the main thread with sigwait: block them before any thread
    // (library or kcnet) starts, so every thread inherits the mask.
    sigset_t signals;
    sigemptyset(&signals);
    sigaddset(&signals, SIGINT);
    sigaddset(&signals, SIGTERM);
    pthread_sigmask(SIG_BLOCK, &signals, nullptr);

    try
    {
        const Arguments a = Parse(argc, argv);
        SPTAG::Kc::RegisterKcPostingSource();
        fs::create_directories(a.output);
        SPTAG::SetLogger(std::make_shared<SPTAG::Helper::FileLogger>(
            SPTAG::Helper::LogLevel::LL_Info, (a.output / "library.log").c_str()));

        // ---- Phase 1: the index (as the driver) ---------------------------------------------
        const auto loadBegin = Clock::now();
        auto index = Load(a);
        const double loadSeconds = std::chrono::duration<double>(Clock::now() - loadBegin).count();
        const auto dim = static_cast<std::uint32_t>(index->GetFeatureDim());
        std::ofstream(a.output / "diagnostics-start-gpu.txt") << index->GetDiagnostics() << '\n';
        std::cout << "INDEX_LOADED seconds=" << loadSeconds << " dim=" << dim
                  << " data_mode=" << index->GetOptions()->m_kcDataMode << std::endl;

        // ---- Phase 2: the request plane -----------------------------------------------------
        kc_search_info info{};
        info.dtype = kKcDtype;
        info.dim = dim;
        info.k = static_cast<std::uint32_t>(a.k);
        info.max_batch = static_cast<std::uint32_t>(a.maxBatch);
        info.system = "rvector";

        kc_server_options options{};
        options.rpc_threads = static_cast<std::uint32_t>((std::max)(0, a.rpcThreads));
        options.cpu_list = a.serverCpus.empty() ? nullptr : a.serverCpus.c_str();

        kc_server *server = nullptr;
        char error[512] = {0};
        const int started =
            kc_server_start(a.listen.c_str(), &info, &options, &server, error, sizeof(error));
        Require(started == 0 && server != nullptr, "kc_server_start(" + a.listen + ") failed (" +
                                                       std::to_string(started) + "): " + error);
        std::cout << "KCSERVE_READY listen=" << a.listen << std::endl;

        // Counters at the start of serving (the window of this server = all served batches).
        const auto aioAtStart = SPTAG::Helper::ReadNativeAioSubmitCounters();
        const auto memoryAtStart = SPTAG::SPANN::ReadInMemoryPostingReadCounters();
        const auto kcAtStart = SPTAG::Kc::ReadKcReadCounters();

        // ---- Phase 3: serve until Shutdown or a signal ---------------------------------------
        ServeGate gate;
        ServeOutcome outcome;
        std::thread serveThread([&] {
            ServeLoop(server, *index, a, dim, gate, outcome);
            std::lock_guard<std::mutex> lock(gate.mutex);
            gate.ended = true;
        });

        // Wait for a signal, polling every 200 ms whether the serve loop ended by itself.
        bool signalled = false;
        while (true)
        {
            {
                std::lock_guard<std::mutex> lock(gate.mutex);
                if (gate.ended)
                    break;
            }
            timespec wait{0, 200 * 1000 * 1000};
            if (sigtimedwait(&signals, nullptr, &wait) > 0)
            {
                signalled = true;
                break;
            }
        }

        // After a signal: no further round, then wait until the serve thread has finished its
        // current batch, i.e. it is inside kc_server_next (in the same round for 200 ms, so it
        // has passed the announcement and is blocked) or it has ended.
        if (signalled)
        {
            std::uint64_t seenRound = 0;
            bool seenInNext = false;
            while (true)
            {
                {
                    std::lock_guard<std::mutex> lock(gate.mutex);
                    gate.stopRequested = true;
                    if (gate.ended || (seenInNext && gate.inNext && gate.rounds == seenRound))
                        break;
                    seenInNext = gate.inNext;
                    seenRound = gate.rounds;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
            }
        }

        // Exactly one kc_server_stop: it wakes a blocked kc_server_next (which returns 1) and
        // frees the server. After a Shutdown the loop has already ended and it only frees.
        kc_server_stop(server);
        serveThread.join();
        server = nullptr;

        const auto aioAtEnd = SPTAG::Helper::ReadNativeAioSubmitCounters();
        const auto memoryAtEnd = SPTAG::SPANN::ReadInMemoryPostingReadCounters();
        const auto kcAtEnd = SPTAG::Kc::ReadKcReadCounters();
        std::ofstream(a.output / "diagnostics-end-gpu.txt") << index->GetDiagnostics() << '\n';

        // ---- Phase 4: records (after serving) ----------------------------------------------
        std::ofstream batchesCsv(a.output / "batches.csv");
        batchesCsv
            << "batch_id,queries,receive_ns,search_begin_ns,search_end_ns,reply_end_ns,status\n";
        std::uint64_t queries = 0;
        std::uint64_t searchNs = 0;
        std::uint64_t failedBatches = 0;
        for (const auto &record : outcome.batches)
        {
            batchesCsv << record.id << ',' << record.count << ',' << record.receiveNs << ','
                       << record.searchBeginNs << ',' << record.searchEndNs << ','
                       << record.replyEndNs << ',' << record.status << '\n';
            queries += record.count;
            searchNs += record.searchEndNs - record.searchBeginNs;
            failedBatches += record.status != 0 ? 1 : 0;
        }

        std::ostringstream summary;
        summary << std::setprecision(10) << "{\"server\":\"KcSearchServer\",\"listen\":\""
                << a.listen << "\",\"kc_data_mode\":\"" << index->GetOptions()->m_kcDataMode
                << "\",\"posting_storage\":\""
                << (index->GetOptions()->m_postingInMemory ? "memory" : "disk")
                << "\",\"load_s\":" << loadSeconds << ",\"batches\":" << outcome.batches.size()
                << ",\"queries\":" << queries << ",\"failed_batches\":" << failedBatches
                << ",\"search_s\":" << double(searchNs) / 1e9 << ",\"end\":\""
                << (signalled ? "signal" : "shutdown") << "\",\"serve_failure\":\""
                << outcome.failure
                << "\",\"aio_request_bytes\":" << (aioAtEnd.bytes - aioAtStart.bytes)
                << ",\"aio_requests\":" << (aioAtEnd.requests - aioAtStart.requests)
                << ",\"memory_posting_reads\":" << (memoryAtEnd.postings - memoryAtStart.postings)
                << ",\"memory_posting_rows\":" << (memoryAtEnd.rows - memoryAtStart.rows)
                << ",\"kc_calls\":" << (kcAtEnd.calls - kcAtStart.calls)
                << ",\"kc_ranges\":" << (kcAtEnd.ranges - kcAtStart.ranges)
                << ",\"kc_bytes\":" << (kcAtEnd.bytes - kcAtStart.bytes)
                << ",\"kc_call_ns\":" << (kcAtEnd.callNs - kcAtStart.callNs)
                << ",\"kc_copy_ns\":" << (kcAtEnd.copyNs - kcAtStart.copyNs)
                << ",\"kc_batches\":" << (kcAtEnd.batches - kcAtStart.batches)
                << ",\"kc_failed_batches\":" << (kcAtEnd.failedBatches - kcAtStart.failedBatches)
                << ",\"kc_deferred_submits\":"
                << (kcAtEnd.deferredSubmits - kcAtStart.deferredSubmits)
                << ",\"kc_sync_reads\":" << (kcAtEnd.syncReads - kcAtStart.syncReads) << "}";
        std::ofstream(a.output / "server-summary.json") << summary.str() << '\n';
        std::cout << "SERVER_SUMMARY " << summary.str() << std::endl;

        // Stop the GPU runtime before the index is destroyed (as the driver's stopRuntime).
        {
            std::ofstream drain(a.output / "drain-trace.txt");
            index->StopGpuPostingAndDumpTrace(drain);
        }
        Require(outcome.failure.empty(), outcome.failure);
        std::cout << "PASS" << std::endl;
        return 0;
    }
    catch (const std::exception &error)
    {
        std::cerr << "FAIL " << error.what() << std::endl;
        return 1;
    }
}
