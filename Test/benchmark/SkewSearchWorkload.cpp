// SkewSearchWorkload: search benchmark of a FILEIO (SPFresh) SPANN index with the GPU QueryCache on
// similarity-skew workload sets.
//
// The query stream of one set (--search-set, the u0 set) is searched step after step at full
// speed: every query of a step goes to the library in one SearchIndexBatch call. The measured
// window runs from the first search of step --warmup-steps + 1 to the end of the last step.
// Cache warm-up: with --prefill-set the stream of that separate set of the same base is searched
// first, outside every measured region (by default all its steps), the driver waits
// --prefill-settle-seconds, and the QueryCache fills by its own promotions during that stage.
// Without --prefill-set nothing is warmed.
// Cache snapshot: with --cache-snapshot-dir the prefilled cache is saved to a file
// named by its fingerprint, and a later run loads a file of the directory instead of prefilling:
// its own file when one exists, otherwise the newest file whose identity lines (the index and the
// row shape) match (the other differing lines are recorded in
// cache-snapshot-differences.txt). --cache-snapshot-file names the file instead, and
// --cache-snapshot-strict 1 accepts only the run's own file with every line equal. A refused or
// failed load (rolled back to an empty cache) makes the run prefill. Both ways wait
// for the settled cache before the run.
// Accuracy: with --stream-recall 1 the results of every stream query are recorded during the run
// and scored against the stream truth tables after it, outside every timed region
// (stream-recall.csv and the recall fields of summary.json).
//
// Inputs (all options, nothing about the sets is built in):
//   --search-set DIR --stream NAME   similarity-skew set and query stream of the searches
//   --prefill-set DIR                optional set of the same base for the cache prefill
// Both sets must describe the same base set (directory, dtype, dim, size and row hash). Only the
// search part of workload.json is read (SkewWorkload::ParseManifest), so the generator's
// search-only files and the older files with update schedules both work.
//

#include "inc/Core/Common/CommonUtils.h"
#include "inc/Core/SPANN/Index.h"
#include "inc/Core/SPANN/InMemoryPostingStore.h"
#include "inc/Core/RVector/Core/Snapshot/QueryCacheSnapshot.h"
#include "inc/Core/VectorIndex.h"
#include "inc/Helper/NativeAioBatch.h"
#include "inc/Helper/SimpleIniReader.h"
#include "inc/Helper/ThreadName.h"

#include "SkewWorkload.h"

// kcnet posting source (KcDataMode=grpc), its counters,
// and the FBSTRM01 result file (--stream-results-out). Only in RVECTOR_KC builds.
#ifdef RVECTOR_KC
#include "inc/Kc/KcPostingSource.h"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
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
#include <type_traits>
#include <vector>

namespace
{

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using SkewWorkload::Matrix;
using SPTAG::BasicResult;
using SPTAG::ErrorCode;
using SPTAG::SizeType;

// Element type of the index and of every vector file.
#ifndef RVECTOR_BENCH_VALUE_TYPE
#define RVECTOR_BENCH_VALUE_TYPE std::uint8_t
#endif
using Value = RVECTOR_BENCH_VALUE_TYPE;
constexpr SPTAG::VectorValueType kValueType = SPTAG::GetEnumValueType<Value>();
static_assert(kValueType == SPTAG::VectorValueType::UInt8 ||
                  kValueType == SPTAG::VectorValueType::Int8 ||
                  kValueType == SPTAG::VectorValueType::Float,
              "The driver reads uint8, int8 or float32 sets");

// The generator's dtype name of the sets this build reads (workload.json base_set.dtype).
constexpr const char *kDtypeName = kValueType == SPTAG::VectorValueType::UInt8  ? "uint8"
                                   : kValueType == SPTAG::VectorValueType::Int8 ? "int8"
                                                                                : "float32";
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

std::uint64_t Nanoseconds(Clock::time_point begin, Clock::time_point end)
{
    return end > begin
               ? static_cast<std::uint64_t>(
                     std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count())
               : 0;
}

std::string Number(double value)
{
    std::ostringstream text;
    text << std::setprecision(17) << value;
    return text.str();
}

// Command line

struct Arguments
{
    fs::path index;      // FILEIO index directory with indexloader.ini (a disposable copy)
    fs::path searchSet;  // similarity-skew set of the searches
    std::string stream;  // query stream of the search set, e.g. stream_zipf_0.9
    fs::path output;     // new output directory
    
    int steps = 0;       // search steps to run (0 = all)
    int warmupSteps = 0; // leading search steps outside the measured window

    // Search configuration of the GPU QueryCache run. Every query of a step goes to the library in
    // one SearchIndexBatch call. The default h is the SIFT budget of Scripts/run_sift.sh and the
    // default cacheRows that of Scripts/Common/run_benchmark.sh (the scripts always pass both).
    int workers = 16;
    int k = 10;
    int h = 64;
    int maxCheck = 1024;
    double ratio = 2;
    int cacheRows = 8192;

    // Total device memory the QueryCache may use (QueryCacheGpuTargetMB); required.
    int gpuTargetMB = 0;
    double radius = 1e9;

    // Record every stream result and score it after the run.
    bool streamRecall = false;

    // Cache prefill stage: a separate set of the same base whose stream is searched before the
    // run, outside every measured region. Empty prefillSet = no stage.
    fs::path prefillSet;
    std::string prefillStream;          // empty = the same name as --stream
    int prefillMaxSteps = 0;            // stop after this many steps (0 = off)
    double prefillMaxSeconds = 0;       // stop after this long (0 = off)
    double prefillSettleSeconds = 5;    // idle wait between the stage and the run
    bool prefillOptionGiven = false;    // a --prefill-* option other than --prefill-set was given

    // Cache snapshot (needs a prefill set).
    fs::path snapshotDir;
    bool snapshotRefresh = false;
    int quietPolls = 3;
    double quietMaxSeconds = 300;

    std::vector<std::string> snapshotNotes;
    bool snapshotOptionGiven = false;   // a --cache-* option other than the snapshot place
    fs::path snapshotRoot;
    std::string snapshotOnly;
    fs::path snapshotFile;
    bool snapshotStrict = false;
    std::vector<std::pair<std::string, std::string>> parameters;     // --param Name=Value

#ifdef RVECTOR_KC
    // FBSTRM01 file of the recorded stream result ids (needs
    // --stream-recall 1), written after the run, for an id comparison with kcload runs.
    // TEST-ONLY: kc/functional_checks.sh and kc/compare_results.py (validation-only output).
    fs::path streamResultsOut;
#endif
};

void PrintUsage()
{
    std::cout
        << "SkewSearchWorkload --index DIR --search-set DIR --stream NAME --output NEW_DIR "
           "[options]\n"
           "  --steps N                 search steps to run, 0 = all (default 0)\n"
           "  --warmup-steps N          search steps before the measured window (default 0)\n"
           "  --workers N               QueryCache CPU workers (default 16)\n"
           "  --k N --h N               results per query and head budget (defaults 10, 64)\n"
           "  --max-check N --ratio X   native search budget (defaults 1024, 2)\n"
           "  --cache-rows N            QueryCache rows (default 8192)\n"
           "  --gpu-target-mb N         total GPU memory in MiB the QueryCache may use (required)\n"
           "  --radius-squared X        squared radius of the fixed radius policy (default 1e9)\n"
           "  --stream-recall 0|1       1 = recall of every stream query, scored after the run\n"
           "                            against the set's stream truth tables (stream-recall.csv;\n"
           "                            default 0)\n"
           "  --prefill-set DIR         set of the same base whose stream is searched\n"
           "                            before the run to warm the caches (not measured); without\n"
           "                            it nothing is warmed\n"
           "  --prefill-stream NAME     stream of the prefill set (default: the --stream name)\n"
           "  --prefill-max-steps N     stop the prefill after N steps (default 0 = off)\n"
           "  --prefill-max-seconds S   stop the prefill after S seconds (default 0 = off)\n"
           "  --prefill-settle-seconds S  idle wait after the prefill (default 5)\n"
           "  --cache-snapshot-dir DIR  snapshot files of the prefilled cache (needs\n"
           "                            --prefill-set): the run's own file, otherwise the newest\n"
           "                            file of the same index and row shape, is loaded instead\n"
           "                            of the prefill; without one the run prefills and saves\n"
           "                            its own file\n"
           "  --cache-snapshot-root DIR snapshot files in a readable directory below DIR:\n"
           "                            <index>/<pool>_<stream>_prefill<queries>/\n"
           "                            rows<R>_H<H>_P<auto|n>_pq<m>_gpu<MB>\n"
           "                            (needs --prefill-set; not with --cache-snapshot-dir)\n"
           "  --cache-snapshot-only prefill|check  end after the snapshot step, no search:\n"
           "                            prefill = prefill and save when no valid file exists,\n"
           "                            check = only check that a valid file exists\n"
           "  --cache-snapshot-refresh 0|1  1 = ignore an existing file, prefill and save again\n"
           "  --cache-snapshot-file FILE  load (or check) this file instead of choosing one; its\n"
           "                            index and row shape must match\n"
           "  --cache-snapshot-strict 0|1  1 = use only the run's own file, and only when every\n"
           "                            fingerprint line matches (default 0)\n"
           "  --cache-quiet-polls N     settled cache = N quiet polls in a row, 1 s apart\n"
           "                            (default 3)\n"
           "  --cache-quiet-max-seconds S  longest settle wait (default 300)\n"
           "  --cache-snapshot-note KEY=VALUE  note recorded in a saved file (repeatable)\n"
           "  --param Name=Value        extra index parameter for [BuildSSDIndex] (repeatable;\n"
           "                            an unknown name stops the run)\n"
#ifdef RVECTOR_KC
           "  --stream-results-out FILE FBSTRM01 file of the stream result ids (needs\n"
           "                            --stream-recall 1; RVECTOR_KC build only)\n"
#endif
        ;
}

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
        if (name == "--help")
        {
            PrintUsage();
            std::exit(0);
        }
        Require(index + 1 < argc, "Missing value for " + name);
        const std::string value = argv[++index];
        if (name == "--index")
            a.index = value;
        else if (name == "--search-set")
            a.searchSet = value;
        else if (name == "--stream")
            a.stream = value;
        else if (name == "--output")
            a.output = value;
        else if (name == "--steps")
            a.steps = std::stoi(value);
        else if (name == "--warmup-steps")
            a.warmupSteps = std::stoi(value);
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
        else if (name == "--stream-recall")
            a.streamRecall = std::stoi(value) != 0;
        else if (name == "--prefill-set")
            a.prefillSet = value;
        else if (name == "--prefill-stream")
        {
            a.prefillStream = value;
            a.prefillOptionGiven = true;
        }
        else if (name == "--prefill-max-steps")
        {
            a.prefillMaxSteps = std::stoi(value);
            a.prefillOptionGiven = true;
        }
        else if (name == "--prefill-max-seconds")
        {
            a.prefillMaxSeconds = std::stod(value);
            a.prefillOptionGiven = true;
        }
        else if (name == "--prefill-settle-seconds")
        {
            a.prefillSettleSeconds = std::stod(value);
            a.prefillOptionGiven = true;
        }
        else if (name == "--cache-snapshot-dir")
            a.snapshotDir = value;
        else if (name == "--cache-snapshot-root")
            a.snapshotRoot = value;
        else if (name == "--cache-snapshot-only")
        {
            a.snapshotOnly = value;
            a.snapshotOptionGiven = true;
        }
        else if (name == "--cache-snapshot-refresh")
        {
            a.snapshotRefresh = std::stoi(value) != 0;
            a.snapshotOptionGiven = true;
        }
        else if (name == "--cache-snapshot-file")
        {
            a.snapshotFile = value;
            a.snapshotOptionGiven = true;
        }
        else if (name == "--cache-snapshot-strict")
        {
            a.snapshotStrict = std::stoi(value) != 0;
            a.snapshotOptionGiven = true;
        }
        else if (name == "--cache-quiet-polls")
        {
            a.quietPolls = std::stoi(value);
            a.snapshotOptionGiven = true;
        }
        else if (name == "--cache-quiet-max-seconds")
        {
            a.quietMaxSeconds = std::stod(value);
            a.snapshotOptionGiven = true;
        }
        else if (name == "--cache-snapshot-note")
        {
            // Notes are KEY=VALUE lines of the file; SplitParameter checks the shape.
            SplitParameter(value);
            a.snapshotNotes.push_back(value);
            a.snapshotOptionGiven = true;
        }
        else if (name == "--param")
            a.parameters.push_back(SplitParameter(value));
#ifdef RVECTOR_KC
        else if (name == "--stream-results-out")
            a.streamResultsOut = value;
#endif
        else
            throw std::runtime_error("Unknown option " + name);
    }
    Require(!a.index.empty() && !a.searchSet.empty() && !a.stream.empty() && !a.output.empty(),
            "--index, --search-set, --stream and --output are required");
    Require(!fs::exists(a.output), "Output " + a.output.string() + " exists");
    Require(a.workers > 0 && a.steps >= 0 && a.warmupSteps >= 0,
            "--workers must be positive, step counts not negative");
    Require(a.k > 0 && a.k <= a.h, "--k must be in 1..h");
    Require(a.gpuTargetMB > 0, "--gpu-target-mb is required and must be positive");

    // Prefill stage. The other --prefill-* options only shape the stage, so they are
    // refused without a prefill set.
    Require(!a.prefillSet.empty() || !a.prefillOptionGiven, "The --prefill-* options need --prefill-set");
    Require(a.prefillMaxSteps >= 0 && a.prefillMaxSeconds >= 0 && a.prefillSettleSeconds >= 0,
            "--prefill-max-steps, --prefill-max-seconds and --prefill-settle-seconds must not be negative");
    if (!a.prefillSet.empty())
    {
        if (a.prefillStream.empty())
            a.prefillStream = a.stream;
    }

    // Cache snapshot: it stands for a prefilled cache, so it needs the prefill set; the other
    // --cache-* options only shape it. Its place is one flat directory or a root with readable
    // subdirectories, never both.
    const bool snapshotPlace = !a.snapshotDir.empty() || !a.snapshotRoot.empty();
    Require(a.snapshotDir.empty() || a.snapshotRoot.empty(),
            "--cache-snapshot-dir and --cache-snapshot-root exclude each other");
    Require(!snapshotPlace || !a.prefillSet.empty(),
            "--cache-snapshot-dir and --cache-snapshot-root need --prefill-set");
    Require(snapshotPlace || !a.snapshotOptionGiven,
            "The --cache-* snapshot options need --cache-snapshot-dir or --cache-snapshot-root");

    // A snapshot-only run searches nothing after the snapshot step, so it has no
    // stream recall to score.
    Require(a.snapshotOnly.empty() || a.snapshotOnly == "prefill" || a.snapshotOnly == "check",
            "--cache-snapshot-only must be prefill or check");
    Require(a.snapshotOnly.empty() || !a.streamRecall,
            "--cache-snapshot-only runs no search; drop --stream-recall");
    Require(a.snapshotOnly != "check" || !a.snapshotRefresh,
            "--cache-snapshot-only check never makes a file; drop --cache-snapshot-refresh");
    // A named file must exist; refresh ignores every file, so it cannot name one.
    Require(a.snapshotFile.empty() || fs::is_regular_file(a.snapshotFile),
            "--cache-snapshot-file " + a.snapshotFile.string() + " is not a file");
    Require(a.snapshotFile.empty() || !a.snapshotRefresh,
            "--cache-snapshot-refresh ignores every file; drop --cache-snapshot-file");
    Require(a.quietPolls >= 1 && a.quietMaxSeconds >= 0,
            "--cache-quiet-polls must be positive and --cache-quiet-max-seconds not negative");
#ifdef RVECTOR_KC
    Require(a.streamResultsOut.empty() || a.streamRecall,
            "--stream-results-out needs --stream-recall 1");
#endif
    return a;
}

// ---- Sets ------------------------------------------------------------------------------------

// One similarity-skew set: its manifest and the identity of its base set (the fields that must
// match between the search set and the prefill set).
struct SkewSet
{
    SkewWorkload::Manifest manifest;
    std::string baseRowIdsSha256;
};

SkewSet ReadSet(const fs::path &directory)
{
    std::ifstream file(directory / "workload.json");
    Require(file.good(), "Cannot read " + (directory / "workload.json").string());
    const std::string text((std::istreambuf_iterator<char>(file)),
                           std::istreambuf_iterator<char>());
    SkewSet set;
    set.manifest = SkewWorkload::ParseManifest(text);
    // The row hash identifies which rows of the source data form the base.
    const SkewWorkload::Json root = SkewWorkload::ParseJson(text);
    const SkewWorkload::Json &base = root.At("base_set");
    set.baseRowIdsSha256 = base.At("base_row_ids_sha256").AsString("base_row_ids_sha256");
    return set;
}

bool SameBaseSet(const SkewSet &other, const SkewSet &reference)
{
    const auto &left = other.manifest;
    const auto &right = reference.manifest;
    return left.baseSetDirectory == right.baseSetDirectory && left.numBase == right.numBase &&
           left.dim == right.dim && left.dtype == right.dtype &&
           other.baseRowIdsSha256 == reference.baseRowIdsSha256;
}

// Index 
void Set(Spann &index, const std::string &name, const std::string &value)
{
    Success(index.SetParameter(name.c_str(), value.c_str(), "BuildSSDIndex"), "set " + name);
}

// Sets one --param value and checks that the library knows the name. SetParameter accepts any
// name (an unknown one is ignored silently), so the value is read back: a known key reads back as
// a non-empty string once it holds a non-empty value; an unknown or removed key reads back empty.
void SetExtraParameter(Spann &index, const std::string &name, const std::string &value)
{
    Require(!value.empty(), "--param " + name + " needs a value");
    Set(index, name, value);
    Require(!index.GetParameter(name.c_str(), "BuildSSDIndex").empty(),
            "--param " + name + ": unknown index parameter");
}

// Loads the FILEIO index without SPFresh updates, with the search configuration.
std::shared_ptr<Spann> Load(const Arguments &a)
{
    auto input = SPTAG::f_createIO();
    Require(input && input->Initialize((a.index / "indexloader.ini").c_str(), std::ios::in),
            "Cannot read indexloader.ini");

    SPTAG::Helper::IniReader ini;
    Success(ini.LoadIni(input), "read indexloader.ini");

    auto generic = SPTAG::VectorIndex::CreateInstance(SPTAG::IndexAlgoType::SPANN, kValueType);
    auto index = std::dynamic_pointer_cast<Spann>(generic);

    Require(bool(index), std::string("Cannot create ") + kDtypeName + " SPANN index");
    Success(index->LoadConfig(ini), "load config");
    Success(index->SetParameter("IndexDirectory", a.index.c_str(), "Base"), "directory");

    // Search budget and threads. One search thread: each step is a single SearchIndexBatch call
    // from the driver's search thread (the library default of SearchThreadNum is 2).
    Set(*index, "NumberOfThreads", std::to_string(a.workers));
    Set(*index, "SearchThreadNum", "1");
    Set(*index, "SearchInternalResultNum", std::to_string(a.h));
    Set(*index, "MaxCheck", std::to_string(a.maxCheck));
    Set(*index, "MaxDistRatio", Number(a.ratio));

    // No SPFresh updates: the index is searched only, so no split/merge thread pool is created
    // at load, and a search never starts a merge of a small posting. LatencyLimit is the native
    // search's hard latency limit in ms (the library default of 10 ms would cut searches short).
    Set(*index, "Update", "false");
    Set(*index, "AsyncMergeInSearch", "false");
    Set(*index, "LatencyLimit", "1000");

    Set(*index, "IOThreadsPerHandler", std::to_string(a.workers * 32 + 1 + 2 * a.workers + 16));

    // GPU QueryCache. Several values equal the library defaults; they stay explicit so that every
    // run's library.log records them. The route batch size is a fixed value (1000).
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
            "The workload needs a FILEIO index");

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

    // The GPU QueryCache requires its GPU head router; create the runtime now so that
    // a router or workspace problem stops the run at start (the library logs the reason).
    // The parameters above must be final before this call.
    Success(index->InitializeGpuPosting(), "create the GPU QueryCache runtime");

    return index;
}

// Records

// One search call (times are nanoseconds since the run start).
struct SearchCall
{
    int step = 0;
    std::uint32_t queries = 0;
    std::uint64_t beginNs = 0;
    std::uint64_t endNs = 0;
};

double Percentile(const std::vector<double> &sorted, double fraction)
{
    if (sorted.empty())
        return 0;
    return sorted[std::size_t(fraction * double(sorted.size() - 1))];
}

// Stream recall scoring

// Scores steps 1..stepsDone after the run (stream recall): `threads` scorer threads
// ("drv-score-NN") take the next step from a shared counter and call scoreStep(step), which writes
// only that step's own entries. A failing step is recorded (a later failure replaces an earlier
// one) and reported as "<failurePrefix>: <message>" once every thread has joined.
template <typename ScoreStep>
void ScoreStepsInParallel(int stepsDone, int threads, const std::string &failurePrefix, const ScoreStep &scoreStep)
{
    std::atomic<int> nextStep{1};
    std::mutex failureMutex;
    std::string failure;
    std::vector<std::thread> scorers;

    for (int thread = 0; thread < threads; ++thread)
    {
        scorers.emplace_back([&, thread] {
            SPTAG::Helper::SetCurrentThreadName("drv-score", thread);
            try
            {
                // Steps are taken one at a time from the shared counter.
                for (int step = nextStep.fetch_add(1); step <= stepsDone; step = nextStep.fetch_add(1))
                    scoreStep(step);
            }
            catch (const std::exception &error)
            {
                std::lock_guard<std::mutex> lock(failureMutex);
                failure = error.what();
            }
        });
    }

    for (auto &scorer : scorers)
        scorer.join();

    Require(failure.empty(), failurePrefix + ": " + failure);
}

// Prefill stage
void SearchStepUntimed(Spann &index, const Matrix &queries, const Arguments &a, std::uint32_t dim)
{
    // An empty step has nothing to search.
    if (queries.rows == 0)
        return;

    std::vector<BasicResult> output;
    Success(index.SearchIndexBatch(queries.Row(0), kValueType, SPTAG::DimensionType(dim),
                                   int(queries.rows), a.k, output),
            "Prefill search: SearchIndexBatch");
}

// Outcome of the prefill stage, for the summary (all zero / "off" without a stage).
struct PrefillStageReport
{
    int steps = 0;
    std::uint64_t queries = 0;
    double seconds = 0;
    std::string stop = "off";
};

// Cache snapshot
long long DiagnosticValue(const std::string &text, const std::string &key)
{
    std::istringstream tokens(text);
    std::string token;
    const std::string prefix = key + "=";

    while (tokens >> token)
        if (token.compare(0, prefix.size(), prefix) == 0)
            return std::stoll(token.substr(prefix.size()));

    return -1;
}

// Outcome of WaitCacheQuiet.
struct QuietWait
{
    bool reached = false;
    double seconds = 0;
    // The first busy key of the last poll when the wait ran out ("key=value").
    std::string lastBusy;
};

// Waits for the settled cache: Control has no accepted work (active_commands: Demand
// Push records, terminal removals, a pending transaction), no registered preparation job and no
// accepted promotion candidate, in `polls` polls in a row taken 1 s apart. Without searches
// nothing new arrives, so the counters only fall. Gives up after `maxSeconds` (reached = false).
QuietWait WaitCacheQuiet(const Spann &index, int polls, double maxSeconds)
{
    static const char *const kBusyKeys[] = {"active_commands", "demand_push_prepared_jobs",
                                            "demand_push_candidate_pending"};
    QuietWait wait;
    const auto begin = Clock::now();
    int quietInARow = 0;
    for (;;)
    {
        // One poll: every key must be present and 0; a missing key counts as busy, so a renamed
        // key cannot pass the wait unnoticed.
        const std::string text = index.GetDiagnostics();
        std::string busy;
        for (const char *key : kBusyKeys)
        {
            const long long value = DiagnosticValue(text, key);
            if (value != 0)
            {
                busy = std::string(key) + "=" + (value < 0 ? "missing" : std::to_string(value));
                break;
            }
        }

        quietInARow = busy.empty() ? quietInARow + 1 : 0;
        wait.seconds = double(Nanoseconds(begin, Clock::now())) / 1e9;

        if (quietInARow >= polls)
        {
            wait.reached = true;
            return wait;
        }

        if (wait.seconds >= maxSeconds)
        {
            wait.lastBusy = busy;
            return wait;
        }

        std::this_thread::sleep_for(std::chrono::seconds(1));
    }
}

// How the cache of a snapshot was filled, as "key=value" lines; they are part of the snapshot's
// fingerprint, so a snapshot is reused only for the same prefill. The prefill searches with the
// run's k; the index and the QueryCache settings are in the fingerprint already.
std::string PrefillProvenance(const Arguments &a, int prefillStepCount)
{
    std::ostringstream lines;
    lines << "set=" << fs::weakly_canonical(a.prefillSet).string() << '\n'
          << "stream=" << a.prefillStream << '\n'
          << "set_steps=" << prefillStepCount << '\n'
          << "max_steps=" << a.prefillMaxSteps << '\n'
          << "max_seconds=" << Number(a.prefillMaxSeconds) << '\n'
          << "k=" << a.k << '\n';
    return lines.str();
}

// Outcome of the cache snapshot steps, for the summary and the CACHE_SNAPSHOT line.
struct CacheSnapshotStage
{
    bool on = false;
    fs::path file;
    std::string fingerprint;

    // none | loaded | refused | failed (a load that started and failed was rolled back, so the
    // cache is empty and the run prefills).
    std::string load = "none";

    // none | saved | failed (only a cache that this run prefilled is saved).
    std::string save = "none";

    // Why a load was refused or failed, or why the save failed.
    std::string reason;
    std::uint64_t rows = 0;
    std::uint64_t published = 0;

    // Restore mode work of a load: groups (one transaction each), read tickets, prepared bytes,
    // the host budget of a group and the searches that waited for the restore (none from this
    // driver, which searches only after the load).
    std::uint64_t groups = 0;
    std::uint64_t tickets = 0;
    std::uint64_t preparedBytes = 0;
    std::uint64_t hostBudgetBytes = 0;

    bool hostBudgetAutomatic = false;
    std::uint64_t searchesWaited = 0;

    double readSeconds = 0;
    double planSeconds = 0;
    double restoreSeconds = 0;
    double saveSeconds = 0;

    QuietWait quiet;

    // The directory of the file (the flat --cache-snapshot-dir or the readable
    // directory below --cache-snapshot-root), its label (empty with the flat directory), the
    // run's fingerprint text, and the description file next to the snapshot ("written", "kept"
    // when one existed, or "failed").
    fs::path directory;
    std::string label;
    std::string fingerprintText;
    std::string description = "none";

    // How the file to load or check was chosen (see SnapshotChoice), that file, the
    // files of the run's stream the directory scan read and matched, and the fingerprint lines
    // (other than the identity ones) where the used file differs from the run.
    std::string choice = "none";
    fs::path source;

    std::size_t scanned = 0;
    std::size_t matched = 0;
    std::vector<SPTAG::RVECTOR::QueryCacheSnapshotDifference> differences;
};

// `text` as the inside of a JSON string: quotes and backslashes escaped, control characters as
// spaces (paths and refusal reasons go into summary.json).
std::string JsonText(const std::string &text)
{
    std::string out;
    for (const char value : text)
    {
        if (value == '"' || value == '\\')
            out += '\\';
        out += static_cast<unsigned char>(value) < 0x20 ? ' ' : value;
    }

    return out;
}

// The differing fingerprint keys of the used snapshot joined by ',' (summary.json).
std::string DifferenceKeys(const CacheSnapshotStage &snapshot)
{
    std::string keys;
    for (const auto &difference : snapshot.differences)
        keys += (keys.empty() ? "" : ",") + JsonText(difference.key);

    return keys;
}

std::uint64_t VectorFileRows(const fs::path &path)
{
    std::ifstream input(path, std::ios::binary);
    std::uint32_t rows = 0;

    input.read(reinterpret_cast<char *>(&rows), sizeof(rows));
    Require(input.good(), "Cannot read the header of " + path.string());

    return rows;
}

std::string ParameterValue(const Arguments &a, const std::string &name,
                           const std::string &fallback)
{
    std::string value = fallback;
    for (const auto &parameter : a.parameters)
        if (parameter.first == name)
            value = parameter.second;

    return value;
}

std::string SnapshotLabelOf(const Arguments &a, int prefillStepCount, const std::string &suffix)
{
    SkewWorkload::SnapshotLabelInputs inputs;

    // Index: the directory name (a trailing '/' leaves an empty filename, so normalize first).
    fs::path index = a.index.lexically_normal();
    if (index.filename().empty())
        index = index.parent_path();

    inputs.indexName = index.filename().string();

    // Prefill: set, stream and the queries of the steps that will run.
    inputs.prefillSet = fs::weakly_canonical(a.prefillSet);
    inputs.prefillStream = a.prefillStream;
    const int steps = a.prefillMaxSteps > 0 ? (std::min)(a.prefillMaxSteps, prefillStepCount)
                                            : prefillStepCount;

    for (int step = 1; step <= steps; ++step)
        inputs.prefillQueries += VectorFileRows(a.prefillSet / a.prefillStream /
                                                SkewWorkload::StepFile(step, suffix));
    inputs.prefillMaxSeconds = a.prefillMaxSeconds;

    // Cache settings: driver options and the --param values the run passes to the index. P and
    // the PQ subspaces are read as given (0 / absent = automatic P, no PQ side files).
    inputs.cacheRows = a.cacheRows;
    inputs.h = a.h;
    inputs.maxPostingsPerRow = std::stoi(ParameterValue(a, "QueryCacheMaxPostingsPerRow", "0"));

    const bool pqSide = !ParameterValue(a, "PqSideDirectory", "").empty();
    inputs.pqSubspaces = pqSide ? std::stoi(ParameterValue(a, "PqSideSubspaces", "0")) : 0;
    inputs.gpuTargetMB = a.gpuTargetMB;

    return SkewWorkload::SnapshotLabel(inputs);
}

// Local time as 2026-11-26T20:15:04+0900 (description files only).
std::string LocalTimeText()
{
    const std::time_t now = std::time(nullptr);

    std::tm local{};
    localtime_r(&now, &local);

    char text[40];
    std::strftime(text, sizeof(text), "%Y-%m-%dT%H:%M:%S%z", &local);
    return text;
}

// Description file of a snapshot, <name>.txt next to <name>.tqcs, written from the file's own
// contents so that it always describes what the file holds. It is written to a temporary name
// first and then renamed, so a reader never sees half a description. False when it cannot be
// written (the snapshot itself stays valid).
bool WriteSnapshotDescription(const fs::path &file, const std::string &label,
                              const SPTAG::RVECTOR::QueryCacheSnapshot &stored,
                              const std::string &writtenBy, const fs::path &runOutput)
{
    fs::path description = file;
    description.replace_extension(".txt");

    const fs::path temporary = description.string() + ".tmp";
    {
        std::ofstream out(temporary);
        out << "# QueryCache cache snapshot (written by SkewSearchWorkload). A run loads the file\n"
            << "# when the identity lines of [fingerprint] (index, row shape) equal its own; the\n"
            << "# other lines may differ and are recorded by the run.\n"
            << "file=" << file.filename().string() << '\n'
            << "label=" << label << '\n'
            << "rows=" << stored.rows.size() << '\n'
            << "segment_bytes=" << stored.segmentBytes << '\n'
            << "described_at=" << LocalTimeText() << '\n'
            << "described_by=" << writtenBy << '\n'
            << "run_output=" << fs::absolute(runOutput).string() << '\n'
            << "[notes]\n"
            << stored.notes << (stored.notes.empty() || stored.notes.back() == '\n' ? "" : "\n")
            << "[fingerprint]\n"
            << stored.fingerprint
            << (stored.fingerprint.empty() || stored.fingerprint.back() == '\n' ? "" : "\n");

        if (!out.good())
            return false;
    }

    std::error_code error;
    fs::rename(temporary, description, error);
    if (error)
        fs::remove(temporary, error);

    return !error;
}

bool CheckSnapshotFile(const fs::path &file, const std::string &fingerprintText, bool strict,
                       SPTAG::RVECTOR::QueryCacheSnapshot &stored,
                       std::vector<SPTAG::RVECTOR::QueryCacheSnapshotDifference> &differences,
                       std::string &reason)
{
    if (!SPTAG::RVECTOR::ReadQueryCacheSnapshot(file.string(), stored, reason))
        return false;
    if (!SPTAG::RVECTOR::CompareQueryCacheSnapshotFingerprints(stored.fingerprint,
                                                               fingerprintText, differences,
                                                               reason))
        return false;

    if (strict && stored.fingerprint != fingerprintText)
    {
        reason = "the stored fingerprint differs from this run's (strict)";
        return false;
    }

    return true;
}

// Save time of a snapshot from its notes (the saved_unix_time line every save writes); -1 when
// the notes have none.
long long SavedUnixTime(const std::string &notes)
{
    static const std::string kKey = "saved_unix_time=";

    std::istringstream lines(notes);
    std::string line;

    while (std::getline(lines, line))
        if (line.rfind(kKey, 0) == 0)
            return std::atoll(line.c_str() + kKey.size());

    return -1;
}

// The snapshot file a run loads or checks, chosen in this order:
//   named    --cache-snapshot-file;
//   exact    the run's own file (<stream>-<fingerprint>.tqcs) in the snapshot directory;
//   identity otherwise (not with `exactOnly`) the newest file of the run's stream in the
//            directory whose identity lines match the run's (the header is read, not the rows;
//            ties go to the smaller file name, so the choice is fixed);
//   none     no file: the run prefills (and saves its own file).
// The chosen file is still read in full and checked by the load.
struct SnapshotChoice
{
    std::string how = "none";
    fs::path file;
    std::size_t scanned = 0;
    std::size_t matched = 0;
};

SnapshotChoice ChooseSnapshotFile(const Arguments &a, const fs::path &directory,
                                  const fs::path &ownFile, const std::string &fingerprintText,
                                  bool exactOnly)
{
    SnapshotChoice choice;
    if (!a.snapshotFile.empty())
    {
        choice.how = "named";
        choice.file = a.snapshotFile;
        return choice;
    }

    if (fs::exists(ownFile))
    {
        choice.how = "exact";
        choice.file = ownFile;
        return choice;
    }

    if (exactOnly || !fs::is_directory(directory))
        return choice;

    // Directory scan: only the files of the run's prefill stream ("<stream>-<hex>.tqcs"; the
    // dash keeps "zipf_0.9" from matching "zipf_0.95"), newest save first.
    const std::string prefix = a.prefillStream + "-";
    long long newest = -2;
    for (const auto &entry : fs::directory_iterator(directory))
    {
        const fs::path path = entry.path();
        const std::string name = path.filename().string();
        if (!entry.is_regular_file() || path.extension() != ".tqcs" || name.rfind(prefix, 0) != 0)
            continue;

        ++choice.scanned;

        SPTAG::RVECTOR::QueryCacheSnapshot header;
        std::vector<SPTAG::RVECTOR::QueryCacheSnapshotDifference> differences;
        std::string reason;

        if (!SPTAG::RVECTOR::ReadQueryCacheSnapshotHeader(path.string(), header, reason) ||
            !SPTAG::RVECTOR::CompareQueryCacheSnapshotFingerprints(header.fingerprint,
                                                                   fingerprintText, differences,
                                                                   reason))
            continue;

        ++choice.matched;

        const long long saved = SavedUnixTime(header.notes);
        if (saved > newest || (saved == newest && name < choice.file.filename().string()))
        {
            newest = saved;
            choice.file = path;
        }
    }

    if (choice.matched > 0)
        choice.how = "identity";

    return choice;
}

// Writes the differing fingerprint lines of the used file to `path` (one line "key saved=...
// current=..." each; an empty file for an exact match) and prints their count and first keys.
void RecordSnapshotDifferences(
    const std::vector<SPTAG::RVECTOR::QueryCacheSnapshotDifference> &differences,
    const fs::path &path)
{
    std::ofstream out(path);
    std::string firstKeys;
    for (std::size_t index = 0; index < differences.size(); ++index)
    {
        const auto &difference = differences[index];
        out << difference.key << " saved=" << difference.saved
            << " current=" << difference.current << '\n';

        // The console shows the first five keys; the file has all of them.
        if (index < 5)
            firstKeys += (firstKeys.empty() ? "" : ",") + difference.key;
    }

    std::cout << "CACHE_SNAPSHOT_DIFFERENCES count=" << differences.size()
              << " first=" << firstKeys << std::endl;
}

} // namespace

#ifdef RVECTOR_KC
// Writes the recorded stream ids of steps 1..stepsDone in the FBSTRM01
// layout of the comparison drivers and kcload (tools/toucann_bench stream_results.hpp):
//   char[8] "FBSTRM01", uint32 k, first_step (1), last_step, reserved (0),
//   uint32 rows[steps], uint32 ids[rows * k] (UINT32_MAX = empty), uint8 recorded[rows].
// Runs after the measurement, outside every timed region.
void WriteStreamResultsFile(const fs::path &file, const SkewWorkload::StreamResults &results,
                            int stepsDone)
{
    std::ofstream out(file, std::ios::binary);
    Require(out.good(), "Cannot create " + file.string());

    const std::uint32_t k = static_cast<std::uint32_t>(results.k);
    const std::uint32_t header[4] = {k, 1u, static_cast<std::uint32_t>(stepsDone), 0u};
    out.write("FBSTRM01", 8);
    out.write(reinterpret_cast<const char *>(header), sizeof(header));

    // Rows of every step (k ids per row).
    std::uint64_t totalRows = 0;
    for (int step = 1; step <= stepsDone; ++step)
    {
        const auto rows = static_cast<std::uint32_t>(results.ids[step].size() / k);
        out.write(reinterpret_cast<const char *>(&rows), sizeof(rows));
        totalRows += rows;
    }

    // Ids: the driver records -1 for an empty slot; FBSTRM01 uses UINT32_MAX.
    for (int step = 1; step <= stepsDone; ++step)
    {
        std::vector<std::uint32_t> ids(results.ids[step].size());
        for (std::size_t entry = 0; entry < ids.size(); ++entry)
        {
            const std::int32_t id = results.ids[step][entry];
            ids[entry] = id < 0 ? 0xFFFFFFFFu : static_cast<std::uint32_t>(id);
        }
        out.write(reinterpret_cast<const char *>(ids.data()),
                  static_cast<std::streamsize>(ids.size() * sizeof(std::uint32_t)));
    }

    // Every row of a finished step was recorded by its search call.
    const std::vector<std::uint8_t> recorded(static_cast<std::size_t>(totalRows), 1);
    out.write(reinterpret_cast<const char *>(recorded.data()),
              static_cast<std::streamsize>(recorded.size()));
    Require(out.good(), "Cannot write " + file.string());
}
#endif

int main(int argc, char **argv)
{
    try
    {
        const auto a = Parse(argc, argv);
#ifdef RVECTOR_KC
        // Makes KcDataMode=grpc available to Load().
        SPTAG::Kc::RegisterKcPostingSource();
#endif
        fs::create_directories(a.output);
        SPTAG::SetLogger(std::make_shared<SPTAG::Helper::FileLogger>(
            SPTAG::Helper::LogLevel::LL_Info, (a.output / "library.log").c_str()));

        // ---- Phase 1: read the inputs (outside every measured region) ----
        const SkewSet searchSet = ReadSet(a.searchSet);
        const SkewWorkload::Manifest &schedule = searchSet.manifest;

        Require(schedule.dtype == kDtypeName, std::string("This executable reads ") + kDtypeName +
                                                  " vectors but the set holds " + schedule.dtype);
        Require(std::find(schedule.streamNames.begin(), schedule.streamNames.end(), a.stream) !=
                    schedule.streamNames.end(),
                "The search set has no stream " + a.stream);

        const std::string suffix = SkewWorkload::VectorSuffix(schedule.dtype);
        int stepCount = schedule.stepCount;
        if (a.steps > 0)
            stepCount = (std::min)(stepCount, a.steps);

        // A snapshot-only run (--cache-snapshot-only) ends after the snapshot step,
        // so it reads no search step file (it has no truth tables to check either: it refuses
        // --stream-recall).
        const bool searchRun = a.snapshotOnly.empty();
        Require(!searchRun || stepCount > a.warmupSteps,
                "The run needs more search steps than warm-up steps");

        std::vector<Matrix> searchSteps(std::size_t(stepCount) + 1);

        for (int step = 1; searchRun && step <= stepCount; ++step)
        {
            searchSteps[step] = SkewWorkload::ReadMatrix(a.searchSet / a.stream /
                                                         SkewWorkload::StepFile(step, suffix));
            Require(searchSteps[step].dim == schedule.dim,
                    "Query file of step " + std::to_string(step) + " has the wrong dimension");
        }

        const std::uint64_t baseCount = schedule.numBase;
        const std::uint32_t dim = schedule.dim;

        // --stream-recall: the stream truth tables (the generator's stream ground-truth stage) must
        // exist; check the first and last step now so a run does not fail after the measurement.
        if (a.streamRecall)
        {
            for (int step : {1, stepCount})
                Require(fs::exists(a.searchSet / "groundtruth" / a.stream /
                                   SkewWorkload::StepFile(step, ".bin")),
                        "Missing stream truth " + a.stream + "/" +
                            SkewWorkload::StepFile(step, ".bin"));
        }

        // Prefill set: same base set as the search set, read-only, with the requested stream. Its
        // step files are read during the stage; the first and the last are checked now so that a
        // missing file stops the run early.
        const bool prefillOn = !a.prefillSet.empty();
        int prefillStepCount = 0;

        if (prefillOn)
        {
            const SkewSet prefillSet = ReadSet(a.prefillSet);
            const auto &other = prefillSet.manifest;

            Require(SameBaseSet(prefillSet, searchSet),
                    "--search-set and --prefill-set describe different base sets");
            Require(std::find(other.streamNames.begin(), other.streamNames.end(),
                              a.prefillStream) != other.streamNames.end(),
                    "The prefill set has no stream " + a.prefillStream);

            prefillStepCount = other.stepCount;
            for (int step : {1, prefillStepCount})
                Require(fs::exists(a.prefillSet / a.prefillStream /
                                   SkewWorkload::StepFile(step, suffix)),
                        "Missing prefill step " + a.prefillStream + "/" +
                            SkewWorkload::StepFile(step, suffix));
        }
        
        // Snapshot place: the flat --cache-snapshot-dir, or below --cache-snapshot-root the
        // readable directory of this run's settings. The file name inside is the
        // same either way (<prefill stream>-<fingerprint>.tqcs).
        fs::path snapshotDirectory = a.snapshotDir;
        std::string snapshotLabel;
        if (prefillOn && !a.snapshotRoot.empty())
        {
            snapshotLabel = SnapshotLabelOf(a, prefillStepCount, suffix);
            snapshotDirectory = a.snapshotRoot / snapshotLabel;
            std::cout << "CACHE_SNAPSHOT_DIR label=" << snapshotLabel
                      << " dir=" << snapshotDirectory.string() << std::endl;
        }

        std::cout << "WORKLOAD search_set=" << a.searchSet << " stream=" << a.stream
                  << " search_steps=" << (searchRun ? stepCount : 0) << std::endl;
        if (prefillOn)
            std::cout << "PREFILL_SET prefill_set=" << a.prefillSet << " stream=" << a.prefillStream
                      << " steps=" << prefillStepCount << " warmup_steps=" << a.warmupSteps
                      << std::endl;

        // ---- Phase 2: the index ----
        auto index = Load(a);
        Require(index->GetFeatureDim() == int(dim) && index->GetQuantizer() == nullptr,
                "The driver needs a raw index of the set's dimension");
        // The index holds exactly the base set, so a vector id is its base row number.
        Require(std::uint64_t(index->GetNumSamples()) == baseCount,
                "Index vector count does not match the base set");

        const bool dotIndex = index->GetDistCalcMethod() != SPTAG::DistCalcMethod::L2;
        Require(dotIndex == (schedule.metric == "ip"),
                "The set's truth metric " + schedule.metric + " does not match the index");

        const int valueBase = SPTAG::COMMON::Utils::GetBase<Value>();
        const float truthShift = dotIndex ? float(valueBase) * float(valueBase) : 0.0f;

        // With --cache-snapshot-dir, a snapshot of the same fingerprint (index, search and
        // QueryCache settings, this prefill) replaces the prefill stage. A refused file (another
        // version, damaged, other settings, a row that does not match the index) changed nothing,
        // so the run prefills as usual. 
        CacheSnapshotStage snapshot;
        std::string provenance;
        bool prefillNeeded = prefillOn;
        if (prefillOn && !snapshotDirectory.empty())
        {
            snapshot.on = true;
            snapshot.directory = snapshotDirectory;
            snapshot.label = snapshotLabel;
            provenance = PrefillProvenance(a, prefillStepCount);
            Success(index->QueryCacheSnapshotFingerprint(provenance, snapshot.fingerprintText,
                                                         snapshot.fingerprint),
                    "cache snapshot fingerprint");
            std::ofstream(a.output / "cache-snapshot-fingerprint.txt") << snapshot.fingerprintText;

            // The run's own file: where a save goes, and the exact match of the choice below.
            snapshot.file =
                snapshotDirectory / (a.prefillStream + "-" + snapshot.fingerprint + ".tqcs");

            const bool exactOnly = a.snapshotStrict || a.snapshotOnly == "prefill";
            const SnapshotChoice choice =
                a.snapshotRefresh ? SnapshotChoice{}
                                  : ChooseSnapshotFile(a, snapshotDirectory, snapshot.file,
                                                       snapshot.fingerprintText, exactOnly);
            snapshot.choice = choice.how;
            snapshot.source = choice.file;
            snapshot.scanned = choice.scanned;
            snapshot.matched = choice.matched;
            std::cout << "CACHE_SNAPSHOT_CHOICE how=" << choice.how
                      << " file=" << choice.file.string() << " scanned=" << choice.scanned
                      << " matched=" << choice.matched << " strict=" << a.snapshotStrict
                      << std::endl;

            if (choice.how != "none" && !searchRun)
            {
                SPTAG::RVECTOR::QueryCacheSnapshot stored;
                if (CheckSnapshotFile(snapshot.source, snapshot.fingerprintText, a.snapshotStrict,
                                      stored, snapshot.differences, snapshot.reason))
                {
                    snapshot.load = "checked";
                    snapshot.rows = stored.rows.size();
                    prefillNeeded = false;

                    std::ofstream(a.output / "cache-snapshot-saved-notes.txt") << stored.notes;
                    RecordSnapshotDifferences(snapshot.differences,
                                              a.output / "cache-snapshot-differences.txt");

                    fs::path description = snapshot.source;
                    description.replace_extension(".txt");

                    if (fs::exists(description))
                        snapshot.description = "kept";
                    else
                        snapshot.description =
                            WriteSnapshotDescription(snapshot.source, snapshot.label, stored,
                                                     "check", a.output)
                                ? "written"
                                : "failed";
                }
                else
                {
                    // Damaged, of another version or of another identity: a "prefill" run makes
                    // a new file (the save replaces it), a "check" run fails below.
                    snapshot.load = "refused";
                    snapshot.differences.clear();
                }

                std::cout << "CACHE_SNAPSHOT_CHECK result=" << snapshot.load
                          << " rows=" << snapshot.rows << " description=" << snapshot.description
                          << " reason=" << snapshot.reason << std::endl;
            }
            else if (choice.how != "none")
            {
                SPTAG::RVECTOR::QueryCacheSnapshotLoadReport load;
                index->LoadQueryCacheSnapshot(snapshot.source.string(), provenance, load,
                                              a.snapshotStrict);
                snapshot.reason = load.reason;
                snapshot.rows = load.rows;
                snapshot.published = load.published;
                snapshot.groups = load.groups;
                snapshot.tickets = load.tickets;
                snapshot.preparedBytes = load.preparedBytes;
                snapshot.hostBudgetBytes = load.hostBudgetBytes;
                snapshot.hostBudgetAutomatic = load.hostBudgetAutomatic;
                snapshot.searchesWaited = load.searchesWaited;
                snapshot.readSeconds = load.readSeconds;
                snapshot.planSeconds = load.planSeconds;
                snapshot.restoreSeconds = load.restoreSeconds;

                std::ofstream(a.output / "cache-snapshot-saved-notes.txt") << load.savedNotes;
                if (load.status == SPTAG::RVECTOR::QueryCacheSnapshotLoadStatus::Loaded)
                {
                    snapshot.load = "loaded";
                    prefillNeeded = false;

                    // The lines where the loaded file differs from this run.
                    snapshot.differences = load.differences;
                    RecordSnapshotDifferences(snapshot.differences,
                                              a.output / "cache-snapshot-differences.txt");
                }
                else
                {
                    // Refused (nothing changed) or failed (rolled back): the cache is empty.
                    snapshot.load =
                        load.status == SPTAG::RVECTOR::QueryCacheSnapshotLoadStatus::Refused
                            ? "refused"
                            : "failed";
                }
                std::cout << "CACHE_SNAPSHOT_LOAD result=" << snapshot.load
                          << " rows=" << snapshot.rows << " published=" << snapshot.published
                          << " groups=" << snapshot.groups << " tickets=" << snapshot.tickets
                          << " restore_s=" << snapshot.restoreSeconds
                          << " reason=" << snapshot.reason << std::endl;
            }
        }

        // A check-only run never prefills: it fails here when no fitting file exists.
        Require(a.snapshotOnly != "check" || snapshot.load == "checked",
                "No fitting cache snapshot in " + snapshot.directory.string() +
                    (snapshot.reason.empty()
                         ? std::string(" (no file of this identity)")
                         : " (" + snapshot.source.string() + ": " + snapshot.reason + ")"));

        PrefillStageReport prefillStage;
        if (prefillNeeded)
        {
            const SkewWorkload::PrefillLimits limits{a.prefillMaxSteps, a.prefillMaxSeconds};
            std::ofstream prefillCsv(a.output / "prefill-steps.csv");
            prefillCsv << "step,queries,wall_ns\n";

            const auto stageBegin = Clock::now();
            auto stop = SkewWorkload::PrefillStop::Continue;
            for (int step = 1; stop == SkewWorkload::PrefillStop::Continue; ++step)
            {
                // The step file is read here, between searches (the stage is not timed).
                const Matrix queries =
                    SkewWorkload::ReadMatrix(a.prefillSet / a.prefillStream / SkewWorkload::StepFile(step, suffix));
                Require(queries.dim == dim, "Prefill step " + std::to_string(step) + " has the wrong dimension");

                const auto stepBegin = Clock::now();
                SearchStepUntimed(*index, queries, a, dim);
                const std::uint64_t wallNs = Nanoseconds(stepBegin, Clock::now());

                prefillStage.steps = step;
                prefillStage.queries += queries.rows;
                prefillCsv << step << ',' << queries.rows << ',' << wallNs << '\n';
                const double elapsed = double(Nanoseconds(stageBegin, Clock::now())) / 1e9;
                stop = SkewWorkload::DecidePrefillStop(limits, step, prefillStepCount, elapsed);
            }
            prefillStage.seconds = double(Nanoseconds(stageBegin, Clock::now())) / 1e9;
            prefillStage.stop = SkewWorkload::PrefillStopName(stop);

            // State at the end of the stage (before the idle wait), in the same kind of file as the
            // window boundaries of the run write.
            std::ofstream(a.output / "diagnostics-prefill-end-gpu.txt")
                << index->GetDiagnostics() << '\n';
            std::cout << "PREFILL_STAGE steps=" << prefillStage.steps << " queries=" << prefillStage.queries
                      << " seconds=" << prefillStage.seconds << " stop=" << prefillStage.stop << std::endl;
        }

        const bool cacheFilled = snapshot.load != "checked";
        if (prefillOn && cacheFilled)
            std::this_thread::sleep_for(std::chrono::duration<double>(a.prefillSettleSeconds));

        if (snapshot.on)
        {
            if (cacheFilled)
            {
                snapshot.quiet = WaitCacheQuiet(*index, a.quietPolls, a.quietMaxSeconds);
                std::ofstream(a.output / "diagnostics-cache-ready-gpu.txt")
                    << index->GetDiagnostics() << '\n';
            }
            if (prefillNeeded)
            {
                // Notes are recorded only: the producing driver and how this prefill went.
                std::ostringstream notes;
                notes << "driver=SkewSearchWorkload\nelement_type=" << kDtypeName
                      << "\ndriver_build=" << __DATE__ << ' ' << __TIME__
                      << "\ndriver_path=" << argv[0] << "\nprefill_stage_steps="
                      << prefillStage.steps << "\nprefill_stage_queries=" << prefillStage.queries
                      << "\nprefill_stage_s=" << Number(prefillStage.seconds)
                      << "\nquiet_reached=" << (snapshot.quiet.reached ? 1 : 0)
                      << "\nquiet_s=" << Number(snapshot.quiet.seconds) << '\n';

                for (const auto &note : a.snapshotNotes)
                    notes << note << '\n';

                fs::create_directories(snapshotDirectory);
                SPTAG::RVECTOR::QueryCacheSnapshotSaveReport save;
                if (index->SaveQueryCacheSnapshot(snapshot.file.string(), provenance, notes.str(),
                                                  a.quietMaxSeconds, save) == ErrorCode::Success)
                {
                    snapshot.save = "saved";
                    snapshot.rows = save.rows;

                    SPTAG::RVECTOR::QueryCacheSnapshot stored;
                    std::vector<SPTAG::RVECTOR::QueryCacheSnapshotDifference> unused;
                    std::string readReason;

                    if (CheckSnapshotFile(snapshot.file, snapshot.fingerprintText, true, stored,
                                          unused, readReason))
                    {
                        snapshot.description =
                            WriteSnapshotDescription(snapshot.file, snapshot.label, stored, "save",
                                                     a.output)
                                ? "written"
                                : "failed";
                    }
                    else
                    {
                        snapshot.save = "failed";
                        snapshot.reason = "the saved file does not read back: " + readReason;
                    }
                }
                else
                {
                    snapshot.save = "failed";
                    snapshot.reason = save.reason;
                }
                snapshot.saveSeconds = save.seconds;
            }
            std::cout << "CACHE_SNAPSHOT file=" << snapshot.file.string()
                      << " load=" << snapshot.load << " save=" << snapshot.save
                      << " rows=" << snapshot.rows << " description=" << snapshot.description
                      << " quiet_reached=" << snapshot.quiet.reached
                      << " quiet_s=" << snapshot.quiet.seconds << " reason=" << snapshot.reason
                      << std::endl;
        }

        const auto writeSetupFields = [&](std::ostream &summary) {
            summary << "{\"driver\":\"SkewSearchWorkload\""
                    << ",\"search_set\":\"" << a.searchSet.string() << "\",\"stream\":\""
                    << a.stream << "\",\"element_type\":\"" << kDtypeName
                    << "\",\"posting_storage\":\""
                    << (index->GetOptions()->m_postingInMemory ? "memory" : "disk")
                    << "\",\"workers\":" << a.workers << ",\"k\":" << a.k << ",\"h\":" << a.h
                    << ",\"max_check\":" << a.maxCheck << ",\"ratio\":" << a.ratio
                    << ",\"cache_rows\":" << a.cacheRows << ",\"warmup_steps\":" << a.warmupSteps
                    << ",\"prefill_set\":\"" << a.prefillSet.string() << "\",\"prefill_stream\":\""
                    << (prefillOn ? a.prefillStream : std::string())
                    << "\",\"prefill_stage_steps\":" << prefillStage.steps
                    << ",\"prefill_stage_queries\":" << prefillStage.queries
                    << ",\"prefill_stage_s\":" << prefillStage.seconds
                    << ",\"prefill_stage_stop\":\"" << prefillStage.stop
                    << "\",\"prefill_settle_s\":" << (prefillOn ? a.prefillSettleSeconds : 0.0)
                    << ",\"cache_snapshot\":" << (snapshot.on ? 1 : 0)
                    << ",\"cache_snapshot_file\":\"" << JsonText(snapshot.file.string())
                    << "\",\"cache_snapshot_fingerprint\":\"" << snapshot.fingerprint
                    << "\",\"cache_snapshot_version\":"
                    << SPTAG::RVECTOR::kQueryCacheSnapshotVersion
                    << ",\"cache_snapshot_load\":\"" << snapshot.load
                    << "\",\"cache_snapshot_save\":\"" << snapshot.save
                    << "\",\"cache_snapshot_reason\":\"" << JsonText(snapshot.reason)
                    << "\",\"cache_snapshot_rows\":" << snapshot.rows
                    << ",\"cache_snapshot_published\":" << snapshot.published
                    << ",\"cache_snapshot_groups\":" << snapshot.groups
                    << ",\"cache_snapshot_tickets\":" << snapshot.tickets
                    << ",\"cache_snapshot_prepared_bytes\":" << snapshot.preparedBytes
                    << ",\"cache_snapshot_host_budget_bytes\":" << snapshot.hostBudgetBytes
                    << ",\"cache_snapshot_host_budget_automatic\":"
                    << (snapshot.hostBudgetAutomatic ? 1 : 0)
                    << ",\"cache_snapshot_searches_waited\":" << snapshot.searchesWaited
                    << ",\"cache_snapshot_read_s\":" << snapshot.readSeconds
                    << ",\"cache_snapshot_plan_s\":" << snapshot.planSeconds
                    << ",\"cache_snapshot_restore_s\":" << snapshot.restoreSeconds
                    << ",\"cache_snapshot_save_s\":" << snapshot.saveSeconds
                    << ",\"cache_quiet_reached\":" << (snapshot.quiet.reached ? 1 : 0)
                    << ",\"cache_quiet_s\":" << snapshot.quiet.seconds
                    << ",\"cache_quiet_last_busy\":\"" << snapshot.quiet.lastBusy << "\""
                    << ",\"cache_snapshot_only\":\"" << a.snapshotOnly
                    << "\",\"cache_snapshot_dir\":\"" << JsonText(snapshot.directory.string())
                    << "\",\"cache_snapshot_label\":\"" << JsonText(snapshot.label)
                    << "\",\"cache_snapshot_description\":\"" << snapshot.description << "\""
                    << ",\"cache_snapshot_choice\":\"" << snapshot.choice
                    << "\",\"cache_snapshot_source\":\"" << JsonText(snapshot.source.string())
                    << "\",\"cache_snapshot_strict\":" << (a.snapshotStrict ? 1 : 0)
                    << ",\"cache_snapshot_scanned\":" << snapshot.scanned
                    << ",\"cache_snapshot_matched\":" << snapshot.matched
                    << ",\"cache_snapshot_differences\":" << snapshot.differences.size()
                    << ",\"cache_snapshot_difference_keys\":\"" << DifferenceKeys(snapshot)
                    << "\"";
        };

        const auto stopRuntime = [&] {
            std::ofstream drain(a.output / "drain-trace.txt");
            index->StopGpuPostingAndDumpTrace(drain);
        };

        if (!searchRun)
        {
            Require(snapshot.load == "checked" || snapshot.save == "saved",
                    "No cache snapshot was made: " + snapshot.file.string() + " (" +
                        snapshot.reason + ")");
            
            std::ostringstream summary;
            summary << std::setprecision(10);

            writeSetupFields(summary);
            summary << ",\"search_steps\":0,\"search_steps_done\":0}";

            std::ofstream(a.output / "summary.json") << summary.str() << '\n';
            std::cout << "SUMMARY " << summary.str() << std::endl;

            stopRuntime();
            std::cout << "PASS" << std::endl;

            return 0;
        }

        // ---- Phase 3: the run ----
        // Records are preallocated, so the timed region writes no file and allocates only in the
        // search call record vector (reserved below).
        std::atomic<bool> failed{false};
        std::string failure;
        std::mutex failureMutex;

        auto Fail = [&](const std::string &message) {
            std::lock_guard<std::mutex> lock(failureMutex);
            if (!failed.exchange(true))
                failure = message;
        };

        const auto runBegin = Clock::now();
        auto SinceRun = [&](Clock::time_point when) { return Nanoseconds(runBegin, when); };

        std::atomic<std::uint64_t> windowStartNs{0};
        std::atomic<int> searchStepsDone{0};

        // --stream-recall: one result entry per (query, rank) of every step, allocated here, before
        // the run, so the search calls below only copy their results into it.
        SkewWorkload::StreamResults streamResults;
        if (a.streamRecall)
        {
            std::vector<std::uint32_t> rowsPerStep(std::size_t(stepCount) + 1, 0);
            for (int step = 1; step <= stepCount; ++step)
                rowsPerStep[step] = searchSteps[step].rows;

            streamResults.Reserve(rowsPerStep, a.k);
        }

        std::vector<SearchCall> searchCalls;
        std::vector<std::uint64_t> searchStepWallNs(std::size_t(stepCount) + 1, 0);

        SPTAG::Helper::NativeAioSubmitCounters submitAtWindowStart, submitAtEnd;
        // PostingInMemory: posting rows served from RAM in the window (all zero on disk).
        SPTAG::SPANN::InMemoryPostingReadCounters memoryAtWindowStart, memoryAtEnd;
#ifdef RVECTOR_KC
        // kcnet read counters (all zero with KcDataMode=file).
        SPTAG::Kc::KcReadCounters kcAtWindowStart, kcAtEnd;
#endif

        std::thread searchKind([&] {
            // The search thread drives the steps: every query of a step goes to the library in one
            // SearchIndexBatch call from this thread.
            SPTAG::Helper::SetCurrentThreadName("drv-search");
            try
            {
                searchCalls.reserve(std::size_t(stepCount) + 16);
                for (int step = 1; step <= stepCount; ++step)
                {
                    if (failed.load())
                        break;
                    if (step == a.warmupSteps + 1)
                    {
                        std::ofstream(a.output / "diagnostics-window-start-gpu.txt")
                            << index->GetDiagnostics() << '\n';
                        
                        submitAtWindowStart = SPTAG::Helper::ReadNativeAioSubmitCounters();
                        memoryAtWindowStart = SPTAG::SPANN::ReadInMemoryPostingReadCounters();
#ifdef RVECTOR_KC
                        kcAtWindowStart = SPTAG::Kc::ReadKcReadCounters();
#endif
                        windowStartNs.store(SinceRun(Clock::now()));
                    }
                    
                    const auto stepBegin = Clock::now();
                    const Matrix &queries = searchSteps[step];
                    const auto count = std::uint32_t(queries.rows);
                    
                    try
                    {
                        std::vector<BasicResult> output;
                        const auto begin = Clock::now();
                        Success(index->SearchIndexBatch(queries.Row(0), kValueType,
                                                        SPTAG::DimensionType(dim), int(count), a.k,
                                                        output),
                                "SearchIndexBatch");
                    
                        const auto end = Clock::now();

                        // Recall: copy the results into the step's rows; they are scored after
                        // the run. The call timing above excludes this.
                        if (a.streamRecall)
                            streamResults.Record(step, 0, count, output);

                        searchCalls.push_back(
                            SearchCall{step, count, SinceRun(begin), SinceRun(end)});
                    }
                    catch (const std::exception &error)
                    {
                        Fail(error.what());
                    }
                
                    searchStepWallNs[step] = Nanoseconds(stepBegin, Clock::now());
                    searchStepsDone.store(step);
                }

                submitAtEnd = SPTAG::Helper::ReadNativeAioSubmitCounters();
                memoryAtEnd = SPTAG::SPANN::ReadInMemoryPostingReadCounters();
#ifdef RVECTOR_KC
                kcAtEnd = SPTAG::Kc::ReadKcReadCounters();
#endif
                std::ofstream(a.output / "diagnostics-window-end-gpu.txt")
                    << index->GetDiagnostics() << '\n';
            }
            catch (const std::exception &error)
            {
                Fail(error.what());
            }
        });

        searchKind.join();
        const auto runEnd = Clock::now();
        Require(!failed.load(), "Run failed: " + failure);

        // ---- Phase 4: report (outside the run) ----
        const std::uint64_t windowBegin = windowStartNs.load();
        std::uint64_t windowEnd = windowBegin;
        std::uint64_t windowQueries = 0;

        std::vector<double> callLatencyMs;
        for (const auto &call : searchCalls)
        {
            if (call.beginNs < windowBegin)
                continue;

            windowQueries += call.queries;
            windowEnd = (std::max)(windowEnd, call.endNs);
            callLatencyMs.push_back(double(call.endNs - call.beginNs) / 1e6);
        }

        // Sorted once; the summary reads its percentiles (Percentile expects a sorted list).
        std::sort(callLatencyMs.begin(), callLatencyMs.end());
        
        const double windowSeconds = double(windowEnd - windowBegin) / 1e9;
        std::ofstream searchCsv(a.output / "search-requests.csv");
        searchCsv << "step,queries,begin_ns,end_ns\n";
        
        for (const auto &call : searchCalls)
            searchCsv << call.step << ',' << call.queries << ',' << call.beginNs << ','
                      << call.endNs << '\n';

        std::ofstream stepsCsv(a.output / "steps.csv");
        stepsCsv << "step,search_queries,search_wall_ns\n";
        for (int step = 1; step <= searchStepsDone.load(); ++step)
            stepsCsv << step << ',' << searchSteps[step].rows << ',' << searchStepWallNs[step]
                     << '\n';

        // ---- Stream recall, after every measurement and diagnostics file ----
        const int recallCutoff10 = (std::min)(10, a.k);
        const auto recallOf = [](std::uint64_t hits, std::uint64_t rows, int cutoff) {
            return rows ? double(hits) / (double(rows) * cutoff) : 0.0;
        };
        SkewWorkload::ScoreSums recallWindowK, recallWindow10, recallAllK, recallAll10;
        SkewWorkload::DistanceCheck recallCheck;
        if (a.streamRecall)
        {
            const int stepsDone = searchStepsDone.load();
            std::vector<SkewWorkload::ScoreSums> scoreK(std::size_t(stepsDone) + 1);
            std::vector<SkewWorkload::ScoreSums> score10(std::size_t(stepsDone) + 1);
            std::vector<SkewWorkload::DistanceCheck> checks(std::size_t(stepsDone) + 1);

            // Each step writes only its own entries of the three tables above.
            ScoreStepsInParallel(stepsDone, a.workers, "Stream recall failed", [&](int step) {
                auto truth = SkewWorkload::ReadTruth(a.searchSet / "groundtruth" / a.stream /
                                                     SkewWorkload::StepFile(step, ".bin"));

                // Bring the truth distances to the index's scale (see truthShift).
                for (float &distance : truth.distances)
                    distance += truthShift;
                Require(truth.k >= std::uint32_t(a.k),
                        "Stream truth of step " + std::to_string(step) + " is narrower than k");
                scoreK[step] = SkewWorkload::ScoreStreamStep(streamResults, step, truth, a.k,
                                                             baseCount, &checks[step]);
                score10[step] = SkewWorkload::ScoreStreamStep(streamResults, step, truth,
                                                              recallCutoff10, baseCount, nullptr);
            });

            // Per-step table, then the window and whole-run sums.
            std::ofstream recallCsv(a.output / "stream-recall.csv");
            recallCsv << "step,rows,recall_k,tie_recall_k,recall_" << recallCutoff10
                      << ",tie_recall_" << recallCutoff10 << '\n';
            for (int step = 1; step <= stepsDone; ++step)
            {
                const double rows = double(scoreK[step].rows);
                recallCsv << step << ',' << scoreK[step].rows << ','
                          << double(scoreK[step].hits) / (rows * a.k) << ','
                          << double(scoreK[step].tieHits) / (rows * a.k) << ','
                          << double(score10[step].hits) / (rows * recallCutoff10) << ','
                          << double(score10[step].tieHits) / (rows * recallCutoff10) << '\n';

                recallAllK.Add(scoreK[step]);
                recallAll10.Add(score10[step]);
                recallCheck.Add(checks[step]);

                if (step > a.warmupSteps)
                {
                    recallWindowK.Add(scoreK[step]);
                    recallWindow10.Add(score10[step]);
                }
            }
        }

#ifdef RVECTOR_KC
        // The recorded ids for comparisons with other modes.
        if (!a.streamResultsOut.empty())
            WriteStreamResultsFile(a.streamResultsOut, streamResults, searchStepsDone.load());
#endif

        std::ostringstream summary;

        // Setup fields up to the cache snapshot (writeSetupFields), then the run fields.
        summary << std::setprecision(10);
        writeSetupFields(summary);
        summary << ",\"search_steps\":" << stepCount
                << ",\"search_steps_done\":" << searchStepsDone.load()
                << ",\"run_wall_s\":" << double(Nanoseconds(runBegin, runEnd)) / 1e9
                << ",\"window_begin_s\":" << double(windowBegin) / 1e9
                << ",\"window_end_s\":" << double(windowEnd) / 1e9
                << ",\"window_s\":" << windowSeconds << ",\"window_queries\":" << windowQueries
                << ",\"window_search_qps\":"
                << (windowSeconds > 0 ? double(windowQueries) / windowSeconds : 0)
                << ",\"search_call_ms_p50\":" << Percentile(callLatencyMs, 0.5)
                << ",\"search_call_ms_p99\":" << Percentile(callLatencyMs, 0.99)
                << ",\"aio_request_bytes\":" << (submitAtEnd.bytes - submitAtWindowStart.bytes)
                << ",\"aio_requests\":" << (submitAtEnd.requests - submitAtWindowStart.requests)
                << ",\"memory_posting_reads\":"
                << (memoryAtEnd.postings - memoryAtWindowStart.postings)
                << ",\"memory_posting_rows\":" << (memoryAtEnd.rows - memoryAtWindowStart.rows)
                << ",\"memory_posting_page_bytes\":"
                << (memoryAtEnd.pageBytes - memoryAtWindowStart.pageBytes)
                << ",\"memory_posting_touched_bytes\":"
                << (memoryAtEnd.touchedBytes - memoryAtWindowStart.touchedBytes)
                << ",\"final_vectors\":" << index->GetNumSamples()
                << ",\"stream_recall\":" << (a.streamRecall ? 1 : 0);
#ifdef RVECTOR_KC
        // The data plane and its window counters (kc_total_* = the
        // whole process, prefill included).
        summary << ",\"kc_data_mode\":\"" << index->GetOptions()->m_kcDataMode
                << "\",\"kc_calls\":" << (kcAtEnd.calls - kcAtWindowStart.calls)
                << ",\"kc_ranges\":" << (kcAtEnd.ranges - kcAtWindowStart.ranges)
                << ",\"kc_bytes\":" << (kcAtEnd.bytes - kcAtWindowStart.bytes)
                << ",\"kc_call_ns\":" << (kcAtEnd.callNs - kcAtWindowStart.callNs)
                << ",\"kc_copy_ns\":" << (kcAtEnd.copyNs - kcAtWindowStart.copyNs)
                << ",\"kc_batches\":" << (kcAtEnd.batches - kcAtWindowStart.batches)
                << ",\"kc_failed_batches\":"
                << (kcAtEnd.failedBatches - kcAtWindowStart.failedBatches)
                << ",\"kc_deferred_submits\":"
                << (kcAtEnd.deferredSubmits - kcAtWindowStart.deferredSubmits)
                << ",\"kc_sync_reads\":" << (kcAtEnd.syncReads - kcAtWindowStart.syncReads)
                << ",\"kc_total_calls\":" << kcAtEnd.calls
                << ",\"kc_total_bytes\":" << kcAtEnd.bytes;
#endif

        // Recall fields only when it was measured; see stream-recall.csv per step.
        if (a.streamRecall)
            summary << ",\"window_recall_k\":"
                    << recallOf(recallWindowK.hits, recallWindowK.rows, a.k)
                    << ",\"window_tie_recall_k\":"
                    << recallOf(recallWindowK.tieHits, recallWindowK.rows, a.k)
                    << ",\"window_recall_10\":"
                    << recallOf(recallWindow10.hits, recallWindow10.rows, recallCutoff10)
                    << ",\"window_tie_recall_10\":"
                    << recallOf(recallWindow10.tieHits, recallWindow10.rows, recallCutoff10)
                    << ",\"window_recall_rows\":" << recallWindowK.rows
                    << ",\"all_recall_k\":" << recallOf(recallAllK.hits, recallAllK.rows, a.k)
                    << ",\"all_recall_10\":"
                    << recallOf(recallAll10.hits, recallAll10.rows, recallCutoff10)
                    << ",\"recall_cutoff_10\":" << recallCutoff10
                    << ",\"recall_distance_checked\":" << recallCheck.checked
                    << ",\"recall_distance_mismatched\":" << recallCheck.mismatched;
        summary << "}";

        std::ofstream(a.output / "summary.json") << summary.str() << '\n';
        std::cout << "SUMMARY " << summary.str() << std::endl;

        // Stop the GPU runtime before the index is destroyed (stopRuntime, drain-trace.txt).
        stopRuntime();
        std::cout << "PASS" << std::endl;
        return 0;
    }
    catch (const std::exception &error)
    {
        std::cerr << "FAIL " << error.what() << std::endl;
        return 1;
    }
}