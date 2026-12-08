// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// SPANN index: head-index build/load/save, native SSD posting search, head selection, and the
// prototype additions (GPU QueryCache runtime with its GPU head router and resumable native search).
#include "inc/Core/BKT/Index.h"
#include "inc/Core/SPANN/ExtraDynamicSearcher.h"
#include "inc/Core/SPANN/ExtraStaticSearcher.h"
#include "inc/Core/SPANN/HeadSelection.h"
#include "inc/Core/SPANN/Index.h"
#include "inc/Core/RVector/Gpu/GpuDeviceMemory.h"
#include "inc/Core/RVector/Gpu/PqArena.h"
#include "inc/Core/RVector/Posting/PostingPlan.h"
#include "inc/Core/RVector/PqSide/PqSideIndex.h"
#include "inc/Core/RVector/Core/Observation/DiagnosticsSummary.h"
#include "inc/Core/RVector/Core/Runtime.h"
#include "inc/Core/RVector/Core/RuntimeConfigBuilder.h"
#include "inc/Core/RVector/Core/Snapshot/QueryCacheSnapshot.h"
#include "inc/Helper/VectorSetReaders/MemoryReader.h"
#include <cctype>
#include <chrono>
#include <cmath>
#include <limits>
#include <random>
#include <shared_mutex>
#include <sstream>
#include <stdexcept>

#include "inc/Core/ResultIterator.h"
#include "inc/Core/RVector/Core/Promotion/PromotionBudget.h"
#include "inc/Core/SPANN/SPANNResultIterator.h"

namespace SPTAG
{
template <typename T> thread_local std::unique_ptr<T> COMMON::ThreadLocalWorkSpaceFactory<T>::m_workspace;
namespace SPANN
{
// The RVector additions (namespace RVECTOR, Core/RVector) are used throughout this file.
using namespace RVECTOR;

EdgeCompare Selection::g_edgeComparer;

std::function<std::shared_ptr<Helper::DiskIO>(void)> f_createAsyncIO = []() -> std::shared_ptr<Helper::DiskIO> {
    return std::shared_ptr<Helper::DiskIO>(new Helper::AsyncFileIO());
};

template <typename T> bool Index<T>::CheckHeadIndexType()
{
    SPTAG::VectorValueType v1 = m_index->GetVectorValueType(), v2 = GetEnumValueType<T>();
    if (v1 != v2)
    {
        SPTAGLIB_LOG(
            Helper::LogLevel::LL_Error, "Head index and vectors don't have the same value types, which are %s %s\n",
            SPTAG::Helper::Convert::ConvertToString(v1).c_str(), SPTAG::Helper::Convert::ConvertToString(v2).c_str());
        if (!m_pQuantizer)
            return false;
    }
    return true;
}

template <typename T> void Index<T>::SetQuantizer(std::shared_ptr<SPTAG::COMMON::IQuantizer> quantizer)
{
    // Runtimes built from the previous quantizer/distance function are discarded first.
    ResetGpuPosting();
    m_pQuantizer = quantizer;
    if (m_pQuantizer)
    {
        m_fComputeDistance = m_pQuantizer->DistanceCalcSelector<T>(m_options.m_distCalcMethod);
        m_iBaseSquare = (m_options.m_distCalcMethod == DistCalcMethod::Cosine)
                            ? m_pQuantizer->GetBase() * m_pQuantizer->GetBase()
                            : 1;
    }
    else
    {
        m_fComputeDistance = COMMON::DistanceCalcSelector<T>(m_options.m_distCalcMethod);
        m_iBaseSquare = (m_options.m_distCalcMethod == DistCalcMethod::Cosine)
                            ? COMMON::Utils::GetBase<std::uint8_t>() * COMMON::Utils::GetBase<std::uint8_t>()
                            : 1;
    }
    if (m_index)
    {
        m_index->SetQuantizer(quantizer);
    }
}

template <typename T> ErrorCode Index<T>::LoadPqSide() const
{
    // The member lists describe the rows of FILEIO postings that hold full-precision vectors:
    // other storages, a quantized (PQ-row) index and a load that rewrites postings are refused.
    std::string refused;
    if (m_options.m_storage != Storage::FILEIO)
        refused = "it requires Storage=FILEIO";
    else if (m_pQuantizer)
        refused = "the index stores PQ codes in its postings (QuantizerFilePath)";
    else if (m_options.m_preReassign)
        refused = "PreReassign rewrites postings after the side files were made";
    else if (m_options.m_pqSideSubspaces <= 0)
        refused = "PqSideSubspaces must be positive";
    if (!refused.empty())
    {
        SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "PqSideDirectory=%s refused: %s\n",
                     m_options.m_pqSideDirectory.c_str(), refused.c_str());
        return ErrorCode::Fail;
    }

    // What this index is, for every check of PqSideIndex::Load.
    PqSide::PqSideIndex::Expectations expect;
    expect.directory = m_options.m_pqSideDirectory;
    expect.subspaces = static_cast<std::uint32_t>(m_options.m_pqSideSubspaces);
    expect.dimension = static_cast<std::uint32_t>(m_options.m_dim);
    expect.valueType = GetEnumValueType<T>();
    expect.vectorCount = static_cast<std::uint64_t>(GetNumSamples());
    if (!m_extraSearcher->GetPostingRowCounts(expect.postingRowCounts))
    {
        SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "PqSideDirectory refused: the posting store reports no sizes\n");
        return ErrorCode::Fail;
    }
    expect.indexFiles = PqSide::IndexFilesIn(m_options.m_indexDirectory, m_options.m_ssdMappingFile,
                                             m_options.m_ssdInfoFile, m_options.m_checksumFile);

    std::unique_ptr<PqSide::PqSideIndex> loaded;
    std::string error;
    if (PqSide::PqSideIndex::Load(expect, loaded, error) != ErrorCode::Success)
    {
        SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "PQ side files in %s rejected: %s\n",
                     m_options.m_pqSideDirectory.c_str(), error.c_str());
        return ErrorCode::Fail;
    }
    // The diagnostics text is kept apart from the arrays: GetDiagnostics prints it after a
    // QueryCache start has released the host copy.
    auto diagnostics = std::make_shared<const std::string>(loaded->Diagnostics());
    SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "PQ side files loaded from %s: %s\n", m_options.m_pqSideDirectory.c_str(),
                 diagnostics->c_str());
    std::atomic_store(&m_pqSideDiagnostics,
                      std::shared_ptr<const std::string>(std::move(diagnostics)));
    m_pqSide = std::move(loaded);
    return ErrorCode::Success;
}

template <typename T> ErrorCode Index<T>::LoadConfig(Helper::IniReader &p_reader)
{
    ResetGpuPosting();
    IndexAlgoType algoType = p_reader.GetParameter("Base", "IndexAlgoType", IndexAlgoType::Undefined);
    VectorValueType valueType = p_reader.GetParameter("Base", "ValueType", VectorValueType::Undefined);
    if ((m_index = CreateInstance(algoType, valueType)) == nullptr)
        return ErrorCode::FailedParseValue;

    std::string sections[] = {"Base", "SelectHead", "BuildHead", "BuildSSDIndex"};
    for (int i = 0; i < 4; i++)
    {
        auto parameters = p_reader.GetParameters(sections[i].c_str());
        for (auto iter = parameters.begin(); iter != parameters.end(); iter++)
        {
            SetParameter(iter->first.c_str(), iter->second.c_str(), sections[i].c_str());
        }
    }

    if (m_pQuantizer)
    {
        m_pQuantizer->SetEnableADC(m_options.m_enableADC);
    }

    return ErrorCode::Success;
}

// PostingInMemory: the search load's last step (never part of a build, which calls the searcher's
// LoadIndex itself). Refuses the options under which the search would read or change postings
// another way, then lets the searcher read every posting into RAM.
static ErrorCode LoadPostingsIntoMemory(const Options &p_options, bool p_quantized,
                                        IExtraSearcher &p_searcher)
{
    if (!p_options.m_postingInMemory)
        return ErrorCode::Success;

    // Each refused option names why it does not fit the in-memory read.
    const char *refused = nullptr;
    if (p_options.m_storage != Storage::FILEIO)
        refused = "Storage must be FILEIO";
    else if (p_quantized)
        refused = "a PQ-row index (QuantizerFilePath) is not supported";
    else if (p_options.m_update)
        refused = "Update must be false (postings are not written after load)";
    else if (p_options.m_cacheSize > 0)
        refused = "CacheSizeGB must be 0";
    else if (p_options.m_enableDataCompression)
        refused = "compressed postings are not supported";
    else if (p_options.m_recovery)
        refused = "Recovery must be false";
    else if (p_options.m_preReassign)
        refused = "PreReassign must be false (it rewrites postings after load)";
    if (refused != nullptr)
    {
        SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "PostingInMemory: %s\n", refused);
        return ErrorCode::Fail;
    }
    return p_searcher.LoadPostingStore();
}

template <typename T> ErrorCode Index<T>::LoadIndexDataFromMemory(const std::vector<ByteArray> &p_indexBlobs)
{
    /** Need to modify **/
    // Drop GPU runtimes before the head index and searcher are replaced by the loaded data.
    ResetGpuPosting();
    m_index->SetQuantizer(m_pQuantizer);
    if (!m_options.m_persistentBufferPath.empty() && !direxists(m_options.m_persistentBufferPath.c_str()))
        mkdir(m_options.m_persistentBufferPath.c_str());

    if (m_index->LoadIndexDataFromMemory(p_indexBlobs) != ErrorCode::Success)
        return ErrorCode::Fail;

    m_index->SetParameter("NumberOfThreads", std::to_string(m_options.m_iSSDNumberOfThreads));
    // m_index->SetParameter("MaxCheck", std::to_string(m_options.m_maxCheck));
    // m_index->SetParameter("HashTableExponent", std::to_string(m_options.m_hashExp));
    m_index->UpdateIndex();
    m_index->SetReady(true);

    if (m_options.m_storage == Storage::STATIC)
    {
        if (m_pQuantizer)
            m_extraSearcher.reset(new ExtraStaticSearcher<std::uint8_t>());
        else
            m_extraSearcher.reset(new ExtraStaticSearcher<T>());
    }
    else
    {
        if (m_pQuantizer)
            m_extraSearcher.reset(new ExtraDynamicSearcher<std::uint8_t>(m_options));
        else
            m_extraSearcher.reset(new ExtraDynamicSearcher<T>(m_options));
    }

    if (!m_extraSearcher->LoadIndex(m_options, m_versionMap, m_vectorTranslateMap, m_index))
        return ErrorCode::Fail;

    m_vectorTranslateMap.Initialize(m_index->GetNumSamples(), 1, m_index->m_iDataBlockSize, m_index->m_iDataCapacity,
                                    p_indexBlobs.back().Data(), false);

    // PQ side files: loaded as written and checked against this index.
    if (!m_options.m_pqSideDirectory.empty() && LoadPqSide() != ErrorCode::Success)
        return ErrorCode::Fail;

    // PostingInMemory: posting rows into RAM, after everything else of the load.
    const bool quantized = m_pQuantizer != nullptr;
    if (LoadPostingsIntoMemory(m_options, quantized, *m_extraSearcher) != ErrorCode::Success)
        return ErrorCode::Fail;

    return ErrorCode::Success;
}

template <typename T>
ErrorCode Index<T>::LoadIndexData(const std::vector<std::shared_ptr<Helper::DiskIO>> &p_indexStreams)
{
    ResetGpuPosting();
    m_index->SetQuantizer(m_pQuantizer);
    if (!m_options.m_persistentBufferPath.empty() && !direxists(m_options.m_persistentBufferPath.c_str()))
        mkdir(m_options.m_persistentBufferPath.c_str());

    auto headfiles = m_index->GetIndexFiles();
    if (m_options.m_recovery)
    {
        std::shared_ptr<std::vector<std::string>> files(new std::vector<std::string>);
        auto headfiles = m_index->GetIndexFiles();
        SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Recovery: Loading another in-memory index\n");
        std::string filename = m_options.m_persistentBufferPath + FolderSep + m_options.m_headIndexFolder;
        for (auto file : *headfiles)
        {
            files->push_back(filename + FolderSep + file);
        }
        std::vector<std::shared_ptr<Helper::DiskIO>> handles;
        for (std::string &f : *files)
        {
            auto ptr = SPTAG::f_createIO();
            if (ptr == nullptr || !ptr->Initialize(f.c_str(), std::ios::binary | std::ios::in))
            {
                SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Cannot open file %s!\n", f.c_str());
                ptr = nullptr;
            }
            handles.push_back(std::move(ptr));
        }
        if (m_index->LoadIndexData(handles) != ErrorCode::Success)
            return ErrorCode::Fail;
    }
    else if (m_index->LoadIndexData(p_indexStreams) != ErrorCode::Success)
        return ErrorCode::Fail;

    m_index->SetParameter("NumberOfThreads", std::to_string(m_options.m_iSSDNumberOfThreads));
    m_index->SetParameter("MaxCheck", std::to_string(m_options.m_maxCheck));
    m_index->SetParameter("HashTableExponent", std::to_string(m_options.m_hashExp));
    m_index->UpdateIndex();
    m_index->SetReady(true);

    SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Loading headID map\n");
    m_vectorTranslateMap.Load(p_indexStreams[m_index->GetIndexFiles()->size()], m_index->m_iDataBlockSize,
                              m_index->m_iDataCapacity);

    std::string kvpath = m_options.m_indexDirectory + FolderSep + m_options.m_KVFile;
    std::string ssdmappingpath = m_options.m_indexDirectory + FolderSep + m_options.m_ssdMappingFile;
    if (m_options.m_recovery)
    {
        kvpath = m_options.m_persistentBufferPath + FolderSep + m_options.m_KVFile;
        ssdmappingpath = m_options.m_persistentBufferPath + FolderSep + m_options.m_ssdMappingFile;
    }

    if (m_options.m_storage == Storage::STATIC)
    {
        if (m_pQuantizer)
            m_extraSearcher.reset(new ExtraStaticSearcher<std::uint8_t>());
        else
            m_extraSearcher.reset(new ExtraStaticSearcher<T>());
    }
    else
    {
        if (m_pQuantizer)
            m_extraSearcher.reset(new ExtraDynamicSearcher<std::uint8_t>(m_options));
        else
            m_extraSearcher.reset(new ExtraDynamicSearcher<T>(m_options));
    }

    if (m_options.m_storage != Storage::STATIC && !m_extraSearcher->Available())
    {
        SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Extrasearcher is not available and failed to initialize.\n");
        return ErrorCode::Fail;
    }

    SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Loading storage\n");
    if (!m_extraSearcher->LoadIndex(m_options, m_versionMap, m_vectorTranslateMap, m_index))
        return ErrorCode::Fail;

    // PQ side files: loaded as written and checked against this index, before any posting can
    // change (LoadPqSide refuses PreReassign, which rewrites postings).
    if (!m_options.m_pqSideDirectory.empty() && LoadPqSide() != ErrorCode::Success)
        return ErrorCode::Fail;

    // PostingInMemory: posting rows into RAM (refused together with PreReassign).
    const bool quantized = m_pQuantizer != nullptr;
    if (LoadPostingsIntoMemory(m_options, quantized, *m_extraSearcher) != ErrorCode::Success)
        return ErrorCode::Fail;

    if ((m_options.m_storage != Storage::STATIC) && m_options.m_preReassign)
    {
        if (m_extraSearcher->RefineIndex(m_index) != ErrorCode::Success)
            return ErrorCode::Fail;
    }

    return ErrorCode::Success;
}

template <typename T> ErrorCode Index<T>::SaveConfig(std::shared_ptr<Helper::DiskIO> p_configOut)
{
    IOSTRING(p_configOut, WriteString, "[Base]\n");
#define DefineBasicParameter(VarName, VarType, DefaultValue, RepresentStr)                                             \
    IOSTRING(p_configOut, WriteString,                                                                                 \
             (RepresentStr + std::string("=") + SPTAG::Helper::Convert::ConvertToString(m_options.VarName) +           \
              std::string("\n"))                                                                                       \
                 .c_str());

#include "inc/Core/SPANN/ParameterDefinitionList.h"
#undef DefineBasicParameter

    IOSTRING(p_configOut, WriteString, "[SelectHead]\n");
#define DefineSelectHeadParameter(VarName, VarType, DefaultValue, RepresentStr)                                        \
    IOSTRING(p_configOut, WriteString,                                                                                 \
             (RepresentStr + std::string("=") + SPTAG::Helper::Convert::ConvertToString(m_options.VarName) +           \
              std::string("\n"))                                                                                       \
                 .c_str());

#include "inc/Core/SPANN/ParameterDefinitionList.h"
#undef DefineSelectHeadParameter

    IOSTRING(p_configOut, WriteString, "[BuildHead]\n");
#define DefineBuildHeadParameter(VarName, VarType, DefaultValue, RepresentStr)                                         \
    IOSTRING(p_configOut, WriteString,                                                                                 \
             (RepresentStr + std::string("=") + SPTAG::Helper::Convert::ConvertToString(m_options.VarName) +           \
              std::string("\n"))                                                                                       \
                 .c_str());

#include "inc/Core/SPANN/ParameterDefinitionList.h"
#undef DefineBuildHeadParameter

    m_index->SaveConfig(p_configOut);

    Helper::Convert::ConvertStringTo<int>(m_index->GetParameter("HashTableExponent").c_str(), m_options.m_hashExp);
    IOSTRING(p_configOut, WriteString, "[BuildSSDIndex]\n");
#define DefineSSDParameter(VarName, VarType, DefaultValue, RepresentStr)                                               \
    IOSTRING(p_configOut, WriteString,                                                                                 \
             (RepresentStr + std::string("=") + SPTAG::Helper::Convert::ConvertToString(m_options.VarName) +           \
              std::string("\n"))                                                                                       \
                 .c_str());

#include "inc/Core/SPANN/ParameterDefinitionList.h"
#undef DefineSSDParameter

    IOSTRING(p_configOut, WriteString, "\n");
    return ErrorCode::Success;
}

template <typename T>
ErrorCode Index<T>::SaveIndexData(const std::vector<std::shared_ptr<Helper::DiskIO>> &p_indexStreams)
{
    // The Posting/QueryCache runtimes are stopped before the checkpoint is written.
    ResetGpuPosting();
    if (m_index == nullptr || m_versionMap.Count() == 0)
        return ErrorCode::EmptyIndex;

    while (!AllFinished())
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }

    ErrorCode ret;
    if ((ret = m_index->SaveIndexData(p_indexStreams)) != ErrorCode::Success)
        return ret;

    if ((ret = m_vectorTranslateMap.Save(p_indexStreams[m_index->GetIndexFiles()->size()])) != ErrorCode::Success)
        return ret;

    if ((ret = m_extraSearcher->Checkpoint(m_options.m_indexDirectory)) != ErrorCode::Success)
        return ret;
    return ErrorCode::Success;
}

// Stops and releases every search-time runtime derived from the loaded index (the QueryCache
// runtime and its GPU helpers). Called before any
// reload, rebuild or parameter change so no runtime outlives the state it was built from.
// Runtime state never changes the on-disk head or Posting data.
template <typename T> void Index<T>::ResetGpuPosting() const
{
    // Phase 1: detach and drain the QueryCache runtime; log if it still retains unproven owners.
    std::lock_guard<std::mutex> lock(m_gpuPostingInitMutex);
    // Forget a failed start: the settings it failed with are being replaced, so the next search
    // (or InitializeGpuPosting) tries the start again with the current ones.
    m_queryCacheStartFailure.clear();
    m_queryCacheStartFailed.store(false);
    auto queryCache = std::atomic_exchange(&m_queryCacheRuntime, std::shared_ptr<RVectorRuntime>{});
    if (queryCache)
    {
        const auto report = queryCache->StopAndDrain();
        if (!report.SafeToDestroy())
            SPTAGLIB_LOG(Helper::LogLevel::LL_Error,
                         "SPANN QueryCache reset retains unproven owners; device restart required\n");
    }

    // Phase 2: drop the GPU head matrix router and forget a recorded fallback so the next batch
    // retries with the new settings. In-flight RouteBatch calls hold their own reference. The
    // host layout stays cached; the owner reuses it only while its settings key and head-set
    // identity still match. Takes the owner's router mutex (inside m_gpuPostingInitMutex).
    m_headMatrixRouterOwner.ResetRouter();
}

namespace
{
// The promotion limits that stage 3 of the configuration builder resolved, with the options they
// come from (one INFO line per runtime start).
void LogQueryCachePromotionLimits(const RVectorOptions &options,
                                  const RVectorRuntimeConfig &config,
                                  const PromotionReport &promotion)
{
    SPTAGLIB_LOG(Helper::LogLevel::LL_Info,
                 "QueryCache promotion limits: ratio=%.6f requested_rows=%llu window_rows=%zu "
                 "capture_jobs=%zu background_jobs=%zu candidate_rows=%zu cpu_search_slots=%zu "
                 "host_segment_MB=%d per_capture_MB=%d fairness_burst=%d clamped=%d\n",
                 promotion.request.ratio,
                 static_cast<unsigned long long>(promotion.limits.requestedRows),
                 promotion.limits.windowRows, promotion.limits.captureJobs,
                 promotion.limits.backgroundJobs, promotion.limits.candidateRows,
                 promotion.limits.cpuSearchSlots, options.promotionSegmentHostMB,
                 int(config.service.promotionCaptureByteLimit / 1048576),
                 options.promotionBackgroundBurst, int(promotion.limits.clamped));
}

// The line that reports a started runtime: CPU workers, cache rows, H (head candidates per query),
// K, epoch caps and posting arena leases.
void LogQueryCacheReady(const RVectorRuntimeConfig &config, int headCapacity)
{
    SPTAGLIB_LOG(Helper::LogLevel::LL_Info,
                 "SPANN QueryCache mode ready: CPU_workers=%d cache_rows=%d H=%d "
                 "max_K=%d epoch_seeds=%d epoch_segments=%d posting_arena_leases=%zu\n",
                 config.service.cpuWorkers, config.gpu.maxCacheRows, headCapacity,
                 config.service.maxK, config.gpu.maxSeeds, config.gpu.maxSegments,
                 config.control.residency.postingArenaLeaseCapacity);
}

// Longest failure reason GetDiagnostics prints (query_cache_failure=<token>).
constexpr std::size_t kQueryCacheFailureTokenLimit = 160;

// One diagnostics token from the free text of a failure reason: the key=value parsers of the
// diagnostics split on blanks and '=', so both become '_'; the text is cut at `limit` characters,
// and an empty reason prints as "unknown" so the key always has a value.
std::string QueryCacheFailureToken(const std::string &reason, std::size_t limit)
{
    std::string token = reason.substr(0, limit);
    for (char &character : token)
    {
        if (std::isspace(static_cast<unsigned char>(character)) || character == '=')
            character = '_';
    }
    return token.empty() ? std::string("unknown") : token;
}
} // namespace

// Initialize the QueryCache runtime against the current source snapshot. Its routes come from the
// GPU head matrix router only (there is no CPU routing fallback inside the QueryCache): when the
// router or its route scratch cannot be created, the runtime is not created and the start fails.
// A failed start is remembered until the settings change (ResetGpuPosting): it is not retried,
// searches use the native SPFresh path meanwhile, and InitializeGpuPosting keeps returning Fail.
// GPU resource budgets do not change the SSD export or load format.
//
// This function only conducts: every step is a named function that throws on failure, and the
// catch at the end reports the first failure as ErrorCode::Fail without publishing a runtime.
// Nothing is published before step 8: the runtime (step 7) is created first, and only then is it
// published, so a failed start publishes no runtime.
// Steps 1-5 run on the host only, so every check of the options, and of the configuration built
// from them, comes before the first device allocation (the head router in step 6). An invalid
// option therefore fails at once and leaves no device state behind, instead of failing after the
// router and the PQ arena upload (several GB); and since the failure is remembered, later
// searches do not repeat the start or its device work.
template <typename T> ErrorCode Index<T>::InitializeQueryCacheRuntime() const
{
    // Request check (lock-free fast path): nothing to do unless QueryCache is configured and not
    // yet created. Unsupported numeric types retain native SPANN routing/SSD semantics; no query
    // coordinates are silently cast to an integer-certified kernel.
    if (!m_options.m_queryCache.enableGpuPosting || m_options.m_queryCache.size == 0 ||
        std::atomic_load(&m_queryCacheRuntime))
        return ErrorCode::Success;
    if (!MakeGpuNumericContract(GetEnumValueType<T>(), GetFeatureDim()).supported)
        return ErrorCode::Success;
    // A remembered failed start (lock-free check): Fail at once, without a retry or a new log
    // line, until ResetGpuPosting forgets it.
    if (m_queryCacheStartFailed.load())
        return ErrorCode::Fail;

    // The lock lives outside the try, so the catch below still holds it when a step throws:
    // remembering the failure and the next caller's check of it are serialized by the same mutex.
    std::unique_lock<std::mutex> lock(m_gpuPostingInitMutex, std::defer_lock);
    try
    {
        // Serialize creation and re-check, so concurrent first searches create it only once. The
        // lock is held through every step; the head router step takes the router mutex inside it
        // (lock order m_gpuPostingInitMutex -> router).
        lock.lock();
        if (std::atomic_load(&m_queryCacheRuntime))
            return ErrorCode::Success;
        // Another caller may have failed the start while this one waited for the lock.
        if (m_queryCacheStartFailed.load())
            return ErrorCode::Fail;

        // Step 1 (host): the loaded index must be one the runtime supports, able to serve the
        // configured CPU workers.
        CheckQueryCacheEligibility();

        // Step 2 (host): the posting source (an immutable snapshot of head index and searcher) and
        // the facts of the index the configuration builder needs besides the options.
        const std::shared_ptr<IPostingSource> source = CreateQueryCachePostingSource();
        const RuntimeBuildInputs buildInputs = CollectQueryCacheBuildInputs(*source);

        // Step 3 (host): every check of the options alone, in the order the builder reads them
        // (Core/RuntimeConfigBuilder.h). The options (m_queryCache, set from outside) are
        // only the input of the builder, which computes the effective configuration from them.
        const RVectorOptions &options = m_options.m_queryCache;
        ValidateQueryCacheOptions(options, buildInputs);

        // Step 4 (host): the effective configuration (builder stages 1-3 with the distribution of
        // the shared settings; cpu = CPU evaluation, service = dispatcher and queues, gpu = device
        // kernels and staging, control = cache policy with the residency settings), then the
        // runtime's own checks of it. The runtime repeats those checks when it is created; running
        // them here keeps their rejections before the device work as well.
        PqSelectionPlan pqPlan;
        PromotionReport promotion;
        RVectorRuntimeConfig config =
            BuildQueryCacheConfig(options, buildInputs, pqPlan, promotion);
        LogQueryCachePromotionLimits(options, config, promotion);
        ValidateQueryCacheRuntimeConfig(config, source->Snapshot());

        // Step 5 (host): callbacks into this index.
        AttachQueryCacheHostCallbacks(config);

        // Step 6 (device pieces, in their usual order): the native continuation (host objects
        // only), the GPU head matrix router (the first device allocation) and, with the PQ
        // selective read, the GPU copy of the PQ side data. They fail only on device or index
        // state.
        AttachQueryCacheNativeContinuation(config);
        AttachQueryCacheHeadRouter(config);
        if (options.pqReadRows > 0)
            AttachQueryCachePqArena(config, pqPlan);

        // Step 6d (host arithmetic over one device query): the GPU memory plan. The router and the
        // PQ copy are on the device now, so the plan counts them; nothing of the cache itself is
        // allocated before it.
        PlanQueryCacheGpuMemory(options, buildInputs, pqPlan, config);

        // Step 7 (device): construct the runtime. Its threads already run, but no search can reach
        // it before step 8 publishes it. A throw inside the constructor is cleaned up there.
        auto runtime = std::make_shared<RVectorRuntime>(m_index, source, config);

        // Step 8 (publication; nothing below throws in practice): the runtime, so concurrent
        // searches observe either null or a fully built runtime.
        std::atomic_store(&m_queryCacheRuntime, runtime);
        LogQueryCacheReady(config, buildInputs.headCapacity);

        // Step 9 (host, PQ selective read only): release the host copy of the PQ side data. The
        // GPU copy of step 6c is complete (PqArena::Create copies synchronously and keeps no
        // reference to the side index) and the serving path reads only that copy; GetDiagnostics
        // prints the text LoadPqSide saved. A later start after ResetGpuPosting loads the files
        // again (CollectQueryCacheBuildInputs). Releasing only after publication leaves a failed
        // start with the host copy in place.
        if (options.pqReadRows > 0 && m_pqSide)
        {
            const std::uint64_t releasedBytes = m_pqSide->CodeBytes() + m_pqSide->ListBytes();
            m_pqSide.reset();
            SPTAGLIB_LOG(Helper::LogLevel::LL_Info,
                         "PQ side host copy released after the device upload: bytes=%llu\n",
                         static_cast<unsigned long long>(releasedBytes));
        }
        return ErrorCode::Success;
    }

    // Any validation or construction failure is logged and surfaced as ErrorCode::Fail; no runtime
    // is published in that case.
    catch (const std::exception &error)
    {
        SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "SPANN QueryCache initialization failed: %s\n", error.what());
        // A step failed while the lock is held: remember the failure under it, so this start is
        // not repeated by every search (each would redo its device work and log the same error).
        // A failure to take the lock itself (owns_lock() false) is not remembered.
        if (lock.owns_lock())
        {
            m_queryCacheStartFailure = error.what();
            m_queryCacheStartFailed.store(true);
            SPTAGLIB_LOG(Helper::LogLevel::LL_Warning,
                         "SPANN QueryCache start failure remembered: searches use the native "
                         "SPFresh path until the settings change\n");
        }
        return ErrorCode::Fail;
    }
}

// Step 1 of InitializeQueryCacheRuntime (host only): the runtime only supports an unquantized,
// raw FILEIO (SPFresh) index with an L2, Cosine or InnerProduct distance on a healthy device,
// whose background jobs have drained and whose
// FILEIO workspace slots and AIO channels cover the configured CPU workers. Throws otherwise.
template <typename T> void Index<T>::CheckQueryCacheEligibility() const
{
    // The static-storage GPU path of sptag-gpu is intentionally not ported. The QueryCache serves
    // a search-only index: the GPU path does not filter deleted vectors, so an index with deleted
    // vectors may return them from GPU results (only the native FILEIO search drops them). The GPU
    // head router is built from the live heads only, and the posting plan skips a head whose
    // posting is gone.
    if (!m_index || !m_extraSearcher || m_options.m_storage != Storage::FILEIO || m_pQuantizer ||
        m_index->m_pQuantizer || !GpuMetricSupported(m_options.m_distCalcMethod) ||
        PostingDeviceRestartRequired(m_options.m_queryCache.gpuDevice))
        throw std::runtime_error("QueryCache requires raw FILEIO data with a supported distance "
                                 "and a healthy device");

    // FILEIO: the QueryCache serves a search-only index and does not follow posting writes, so
    // SPFresh background split/reassign jobs must have drained before the posting source is
    // captured. The thread pools exist only when Update is enabled (AllFinished dereferences them).
    if (m_options.m_update && !m_extraSearcher->AllFinished())
        throw std::runtime_error("QueryCache requires drained SPFresh background jobs");

    // With Update enabled, AsyncMergeInSearch lets a native search (one without a QueryCache
    // observer) start a merge that rewrites postings; the cached copies of those postings would
    // then be stale without any notice. Refuse that combination.
    if (m_options.m_update && m_options.m_asyncMergeInSearch)
        throw std::invalid_argument("QueryCache requires AsyncMergeInSearch=false when Update is "
                                    "enabled: a merge started by a search would rewrite postings "
                                    "that the cache serves");

    // Every QueryCache CPU worker runs up to CpuSearchMaxActive resumable native searches, and
    // each of them borrows one FILEIO workspace slot (with its AIO context) while it runs.
    // Refuse fewer slots than workers here; the AIO channel check below also covers
    // workers * CpuSearchMaxActive.
    if (auto dynamicSearcher = std::dynamic_pointer_cast<ExtraDynamicSearcher<T>>(m_extraSearcher))
    {
        if (dynamicSearcher->GetWorkspaceCount() < m_options.m_queryCache.cpuWorkers)
            throw std::invalid_argument("QueryCache CPU workers exceed the FILEIO workspace "
                                        "slots; raise IOThreadsPerHandler or the SSD thread "
                                        "counts");
        SPTAGLIB_LOG(Helper::LogLevel::LL_Info,
                     "QueryCache FILEIO: workspace slots=%d cpu_workers=%d LatencyLimit=%.1f ms\n",
                     dynamicSearcher->GetWorkspaceCount(), m_options.m_queryCache.cpuWorkers,
                     m_options.m_latencyLimit);
    }

    // The resumable native search keeps up to CpuSearchMaxActive tasks per worker, each with one
    // AIO channel of the already loaded searcher, so configurations that exceed its channels are
    // rejected. A searcher without an asynchronous read path reports no channels: then no native
    // continuation is attached (step 6) and the CPU evaluator rejects the configuration.
    const std::size_t channelCapacity = m_extraSearcher->NativeSearchChannelCapacity();
    if (channelCapacity > 0)
    {
        const auto workers = std::size_t(m_options.m_queryCache.cpuWorkers);
        if (m_options.m_queryCache.cpuSearchMaxActive < 1 ||
            workers > channelCapacity / std::size_t(m_options.m_queryCache.cpuSearchMaxActive))
            throw std::invalid_argument(
                "CPU pipeline exceeds loaded AIO capacity; configure before index load");
    }
}

// Step 2a of InitializeQueryCacheRuntime (host only): the posting source, an immutable snapshot of
// the head index and the searcher.
template <typename T>
std::shared_ptr<IPostingSource> Index<T>::CreateQueryCachePostingSource() const
{
    std::shared_ptr<IPostingSource> source;
    std::string reason;
    // CreatePostingSource retains immutable head/searcher snapshots, never
    // the outer Index; the alias cannot form an Index -> runtime cycle.
    auto alias = std::shared_ptr<VectorIndex>(const_cast<Index<T> *>(this), [](VectorIndex *) {});
    if (CreatePostingSource(alias, source, &reason) != ErrorCode::Success)
        throw std::runtime_error("QueryCache source: " + reason);
    return source;
}

// Step 2b of InitializeQueryCacheRuntime (host only): the facts of the index the configuration
// builder needs besides the QueryCache options: the SPANN search options that shape the
// QueryCache, H and, for the PQ selective read, what the loaded side files and searcher support.
template <typename T>
RuntimeBuildInputs Index<T>::CollectQueryCacheBuildInputs(const IPostingSource &source) const
{
    // The SPANN search options (not QueryCache options) that shape the QueryCache travel with the
    // options as build inputs.
    RuntimeBuildInputs buildInputs;
    buildInputs.searchInternalResultNum = m_options.m_searchInternalResultNum;
    buildInputs.searchPostingPageLimit = m_options.m_searchPostingPageLimit;
    buildInputs.maxDistRatio = m_options.m_maxDistRatio;
    buildInputs.cacheSizeGB = m_options.m_cacheSize;

    // H: number of head candidates kept per query (internal result count or QueryCacheMaxK,
    // whichever is larger).
    const int h = (std::max)(m_options.m_searchInternalResultNum, m_options.m_queryCache.maxK);
    buildInputs.headCapacity = h;

    // The vectors, the postings (one per head; the snapshot only holds the capacity of the searcher)
    // and the rows of the largest posting: they bound the epoch metadata and the segment descriptors
    // of the cache. Every posting is described once, which only reads sizes kept in memory; a posting
    // without a record cannot enter the cache and does not count.
    const PostingSourceSnapshot &snapshot = source.Snapshot();
    const SizeType headCount = m_index->GetNumSamples();
    buildInputs.valueType = snapshot.valueType;
    buildInputs.dimension = snapshot.dimension;
    buildInputs.postingCount = static_cast<std::uint64_t>(headCount);
    for (SizeType cid = 0; cid < headCount; ++cid)
    {
        PostingSourceRecord record;
        if (source.Describe(cid, record) == ErrorCode::Success)
            buildInputs.maxPostingRows = (std::max)(buildInputs.maxPostingRows, record.effectiveRows);
    }

    // PQ-guided selective read (QueryCachePqReadRows > 0): refused unless the PQ side files are
    // loaded with one member list per head, checksums are not validated on read (they cover whole
    // postings) and the asynchronous native search (the only path that reads in part; it needs
    // the AIO channels checked in step 1) is in use. The rows are chosen on the GPU right after
    // routing (the PQ copy is made in step 6c); the evaluator reads the record that comes with
    // each miss.
    if (m_options.m_queryCache.pqReadRows > 0)
    {
        // A start after ResetGpuPosting finds the host copy released by the previous start: the
        // side files are loaded again, with the same checks against the current index as
        // LoadIndexData. They are not built here; a missing or rejected file stops the start.
        if (!m_pqSide && !m_options.m_pqSideDirectory.empty() && LoadPqSide() != ErrorCode::Success)
            throw std::invalid_argument(
                "QueryCachePqReadRows: reloading the PQ side files (PqSideDirectory) failed");
        if (!m_pqSide)
            throw std::invalid_argument(
                "QueryCachePqReadRows needs PQ side files (PqSideDirectory)");
        if (m_options.m_checksumInRead)
            throw std::invalid_argument("QueryCachePqReadRows needs ChecksumInRead=false");
        if (m_extraSearcher->NativeSearchChannelCapacity() == 0)
            throw std::invalid_argument("QueryCachePqReadRows needs the CPU search pipeline");

        // One PQ member list per head: the GPU selection treats a head outside the member lists
        // as unknown (the posting row counts are the list lengths, see PqArena.h), so the
        // two counts must agree. They do for a search-only FILEIO index, whose posting count is
        // the head count and whose lists PqSideIndex::Load checked against the postings.
        const std::uint64_t heads = static_cast<std::uint64_t>(m_index->GetNumSamples());
        if (m_pqSide->PostingCount() != heads)
            throw std::invalid_argument("QueryCachePqReadRows: the PQ side files list " +
                                        std::to_string(m_pqSide->PostingCount()) +
                                        " postings but the head index has " +
                                        std::to_string(heads) + " heads");

        // Mean PQ list length of the side index: the builder sizes the GPU selection scratch of
        // every GPU slot from it. The read options themselves are checked by the builder
        // (PqRowSelectionRulesFromOptions), and step 6c logs the rules it made.
        buildInputs.pqMeanListRows =
            m_pqSide->PostingCount() == 0
                ? 1.0
                : static_cast<double>(m_pqSide->TotalRows()) /
                      static_cast<double>(m_pqSide->PostingCount());
    }
    return buildInputs;
}

// Step 5 of InitializeQueryCacheRuntime (host only): the callbacks into this index. Device objects
// and callbacks are not configuration values, so the builder leaves them to the SPANN index.
template <typename T>
void Index<T>::AttachQueryCacheHostCallbacks(RVectorRuntimeConfig &config) const
{
    // Counters of the CPU search pipeline, shared with the index diagnostics.
    config.service.cpuPipelineStats = m_cpuPipelineStats;

    // Head-ID to vector-ID translation: SPFresh splits append heads while the cache serves, so
    // the evaluator reads the live table and keeps no copy (same lifetime argument as the
    // native continuations: ResetGpuPosting runs first).
    const COMMON::Dataset<std::uint64_t> *liveTranslation = &m_vectorTranslateMap;
    config.cpu.liveTranslate = [liveTranslation](SizeType id) {
        return static_cast<std::uint64_t>(*(*liveTranslation)[id]);
    };
    config.cpu.liveTranslateCount = [liveTranslation]() { return liveTranslation->R(); };
}

// Step 6a of InitializeQueryCacheRuntime (host objects only): the native continuation through
// which the QueryCache CPU workers run the resumable native search (a workspace pool and the
// search callback). Each worker keeps up to cpuSearchMaxActive tasks in its window; step 1 checked
// that the loaded searcher has the AIO channels for them. Without an asynchronous read path (no
// channels, also in builds without one) no continuation is attached and the CPU evaluator rejects
// the configuration.
template <typename T>
void Index<T>::AttachQueryCacheNativeContinuation(RVectorRuntimeConfig &config) const
{
    if (m_extraSearcher->NativeSearchChannelCapacity() > 0)
        config.cpu.nativeAsyncContinuation = CreateNativeAsyncContinuation();
}

// Step 6b of InitializeQueryCacheRuntime (device; the first allocation of the start). The
// QueryCache routes its misses and sampled rows with the GPU head matrix router. The router is
// mandatory: without it (layout, budget or CUDA problem, recorded as the owner's fallback reason) the
// runtime is not created, because there is no CPU routing fallback. EnsureHeadMatrixRouter takes
// the owner's router mutex inside m_gpuPostingInitMutex.
template <typename T>
void Index<T>::AttachQueryCacheHeadRouter(RVectorRuntimeConfig &config) const
{
    auto router = m_headMatrixRouterOwner.EnsureHeadMatrixRouter(m_index);
    if (!router)
        throw std::runtime_error("QueryCache requires the GPU head matrix router (unavailable: " +
                                 m_headMatrixRouterOwner.HeadMatrixFallback() + ")");
    config.gpu.headRouter = std::move(router);
}

// Step 6c of InitializeQueryCacheRuntime (device; PQ selective read only): copy the PQ side data to
// the GPU and let every epoch build its resident posting table; the selection kernel reads both.
// The selective read's checks (side files, ChecksumInRead, CPU pipeline, read limits and selection
// rules) ran on the host before any device work. Any failure stops the runtime start, because the rows are selected only on the GPU and there is no CPU selection
// to fall back to.
template <typename T>
void Index<T>::AttachQueryCachePqArena(RVectorRuntimeConfig &config,
                                       const PqSelectionPlan &plan) const
{
    // The rules the builder made from the options (R_min above R_max already lowered), as the
    // selection kernel uses them.
    const PqRowSelectionRules &rules = config.gpu.pqRules;
    SPTAGLIB_LOG(Helper::LogLevel::LL_Info,
                 "QueryCache PQ selective read: rows=%u min_rows=%u skip_cold_share=%.4f "
                 "near_percent=%.4f subspaces=%u\n",
                 rules.maxRows, rules.minRows, rules.skipColdShare, rules.nearPercent,
                 m_pqSide->Subspaces());

    // The copy itself (synchronous; throws on free memory or CUDA failure). The posting row counts
    // the selection needs are the member list lengths inside the copy.
    config.gpu.pqArena = PqArena::Create(m_options.m_queryCache.gpuDevice, *m_pqSide);
    SPTAGLIB_LOG(Helper::LogLevel::LL_Info,
                 "QueryCache PQ arena: bytes=%llu upload_ms=%.1f "
                 "selection_scratch_per_gpu_slot=%llu selection_records_per_gpu_slot=%llu "
                 "route_limit=%d\n",
                 static_cast<unsigned long long>(config.gpu.pqArena->DeviceBytes()),
                 config.gpu.pqArena->UploadNs() / 1e6,
                 static_cast<unsigned long long>(config.gpu.pqScratchBytes),
                 static_cast<unsigned long long>(plan.recordBytes), rules.routeLimit);
}

// Step 6d of InitializeQueryCacheRuntime (host; one device memory query): splits the GPU target
// among the slots, the scratch, the epoch metadata and the posting arena (Core/GpuMemoryPlan.h) and
// writes the split into `config`. Throws std::invalid_argument when the target cannot hold the cache.
template <typename T>
void Index<T>::PlanQueryCacheGpuMemory(const RVectorOptions &options,
                                       const RuntimeBuildInputs &inputs,
                                       const PqSelectionPlan &pqPlan,
                                       RVectorRuntimeConfig &config) const
{
    // Every device byte in use at this point: the head router, the PQ copy, the CUDA context and
    // other processes on the device. A target above the device is refused before planning.
    const GpuDeviceMemory memory = QueryGpuDeviceMemory(options.gpuDevice);
    GpuMemoryPlanInput input;
    input.targetBytes = std::uint64_t(options.gpuTargetMB) * 1048576;
    if (input.targetBytes > memory.totalBytes)
        throw std::invalid_argument("QueryCacheGpuTargetMB " + std::to_string(options.gpuTargetMB) +
                                    " exceeds the device memory of " +
                                    std::to_string(memory.totalBytes / 1048576) + " MiB");
    input.usedBytes = memory.usedBytes;

    // The GPU slots, and what every slot allocates beside them: the router scratch, the route arrays
    // and, with the selective read, the PQ selection and miss scoring buffers.
    const int maxBatch = config.gpu.maxBatch;
    const int routeCapacity = config.gpu.headRouteMaxCapacity;
    input.slotBytes = GpuSlotPlanBytes(config);
    input.scratchBytes =
        std::uint64_t(config.gpu.gpuSlots) *
        (config.gpu.headRouter->RouteScratchBytes(maxBatch, routeCapacity) +
         GpuSlotRouteMemory(maxBatch, routeCapacity).device + pqPlan.slotDeviceBytes);
    input.reserveBytes = std::uint64_t(options.gpuReserveMB) * 1048576;

    // The epoch metadata for the largest epoch the cache can hold.
    input.maxLiveEpochs = std::uint64_t(config.control.residency.maxLiveEpochs);
    input.shape = MakeGpuEpochShape(config, inputs);

    const GpuMemoryPlan plan = PlanGpuMemory(input);
    ApplyGpuMemoryPlan(plan, config);
    SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "%s\n", FormatGpuMemoryPlan(plan).c_str());
}

// Public entry point that creates the QueryCache runtime when EnableGpuPosting is set; see
// InitializeQueryCacheRuntime for the conditions under which no runtime is created (disabled
// cache or an unsupported value type) and the native path stays in use. A failed start, and a
// failed start that is remembered, return Fail here although searches fall back to the native
// path: callers that need the QueryCache (the measurement driver) stop on it instead of measuring
// the native path unknowingly.
template <typename T> ErrorCode Index<T>::InitializeGpuPosting() const
{
    if (!m_bReady)
        return ErrorCode::EmptyIndex;
    return InitializeQueryCacheRuntime();
}

// The one diagnostics entry point of the index (layout in Index.h): the summary line, the
// QueryCache part, the "cpu_pipeline:" line and the "index:" line. Every line starts with its
// label, so every key follows a blank. Apart from the summary line, which repeats the
// summary-level keys of the other lines, no key is printed on two lines.
template <typename T> std::string Index<T>::GetDiagnostics() const
{
    std::string text;
    auto queryCache = std::atomic_load(&m_queryCacheRuntime);
    if (queryCache)
    {
        // With a runtime: its own lines ("runtime:", "evaluator:", "service:", "control:" and
        // "observation:").
        text = queryCache->Diagnostics();
    }
    else
    {
        // Without a runtime: the disabled marker on the runtime line; after a remembered failed
        // start (searches use the native path meanwhile) also the state and the reason as one
        // token. The reason is read under the init mutex that guards it.
        text = "runtime: gpu_posting=disabled";
        if (m_queryCacheStartFailed.load())
        {
            std::string reason;
            {
                std::lock_guard<std::mutex> lock(m_gpuPostingInitMutex);
                reason = m_queryCacheStartFailure;
            }
            text += " query_cache_state=failed query_cache_failure=" +
                    QueryCacheFailureToken(reason, kQueryCacheFailureTokenLimit);
        }
    }

    // The CPU search pipeline counters come from the index's statistics object, which the
    // runtime's CPU workers share, so this line is the same with and without a runtime. Every
    // token of that text starts with a blank, which also separates the first one from the label.
    text += "\ncpu_pipeline:" + m_cpuPipelineStats->Diagnostics();
    text += "\nindex: " + FormatIndexDiagnostics();

    // The summary line comes first; it copies its tokens from the lines above.
    return QueryCacheDiagnosticsSummaryLine(text) + "\n" + text;
}

// Diagnostic output is outside search timing and requires a quiescent caller.
template <typename T> ErrorCode Index<T>::StopGpuPostingAndDumpTrace(std::ostream &output) const
{
    std::lock_guard<std::mutex> lock(m_gpuPostingInitMutex);
    auto queryCache = std::atomic_load(&m_queryCacheRuntime);
    if (queryCache)
    {
        const auto report = queryCache->StopAndDrain();
        // The runtime's lines after the stop, then the CPU pipeline counters that its CPU workers
        // wrote into the index's shared statistics object (the same line as in GetDiagnostics()).
        output << queryCache->Diagnostics() << "\ncpu_pipeline:"
               << m_cpuPipelineStats->Diagnostics() << '\n';
        return report.SafeToDestroy() ? ErrorCode::Success : ErrorCode::Fail;
    }
    return ErrorCode::EmptyData;
}

// QueryCache snapshot. The index contributes what identifies it (QueryCacheSnapshotIdentity) and
// the running runtime; the fingerprint, file format and restore are in Core/RVector/Core/Snapshot
// and in the runtime.
template <typename T>
RVECTOR::QueryCacheIndexIdentity Index<T>::QueryCacheSnapshotIdentity() const
{
    RVECTOR::QueryCacheIndexIdentity identity;
    identity.valueType = GetEnumValueType<T>();
    identity.dimension = m_options.m_dim;
    identity.vectors = std::uint64_t(GetNumSamples());
    identity.heads = std::uint64_t(m_index->GetNumSamples());
    identity.indexDirectory = m_options.m_indexDirectory;
    identity.mappingFile = m_options.m_ssdMappingFile;
    identity.sizesFile = m_options.m_ssdInfoFile;
    identity.checksumFile = m_options.m_checksumFile;
    identity.pqSideDirectory = m_options.m_pqSideDirectory;
    identity.pqSideSubspaces = m_options.m_pqSideSubspaces;
    return identity;
}

template <typename T>
ErrorCode Index<T>::QueryCacheSnapshotFingerprint(const std::string &prefillProvenance,
                                                  std::string &text, std::string &hex) const
{
    auto queryCache = std::atomic_load(&m_queryCacheRuntime);
    if (!queryCache)
        return ErrorCode::EmptyData;
    std::string error;
    if (!RVECTOR::MakeQueryCacheSnapshotFingerprint(QueryCacheSnapshotIdentity(), *queryCache,
                                                    prefillProvenance, text, error))
    {
        SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "QueryCache snapshot fingerprint failed: %s\n",
                     error.c_str());
        return ErrorCode::Fail;
    }
    hex = RVECTOR::QueryCacheSnapshotFingerprintHex(text);
    return ErrorCode::Success;
}

template <typename T>
ErrorCode Index<T>::SaveQueryCacheSnapshot(const std::string &path,
                                           const std::string &prefillProvenance,
                                           const std::string &notes, double maxWaitSeconds,
                                           RVECTOR::QueryCacheSnapshotSaveReport &report) const
{
    auto queryCache = std::atomic_load(&m_queryCacheRuntime);
    if (!queryCache)
    {
        report = RVECTOR::QueryCacheSnapshotSaveReport{};
        report.reason = "QueryCache runtime not started";
        return ErrorCode::EmptyData;
    }
    return RVECTOR::SaveQueryCacheSnapshotFile(*queryCache, QueryCacheSnapshotIdentity(), path,
                                               prefillProvenance, notes, maxWaitSeconds, report)
               ? ErrorCode::Success
               : ErrorCode::Fail;
}

template <typename T>
ErrorCode Index<T>::LoadQueryCacheSnapshot(const std::string &path,
                                           const std::string &prefillProvenance,
                                           RVECTOR::QueryCacheSnapshotLoadReport &report,
                                           bool strict) const
{
    auto queryCache = std::atomic_load(&m_queryCacheRuntime);
    if (!queryCache)
    {
        report = RVECTOR::QueryCacheSnapshotLoadReport{};
        report.reason = "QueryCache runtime not started";
        return ErrorCode::EmptyData;
    }
    // The restore host budget (QueryCacheSnapshotRestoreHostMB; 0 = automatic) goes straight to
    // the restore: it does not shape the cache, so it stays out of the runtime configuration and
    // therefore out of the fingerprint.
    const int restoreHostMB = (std::max)(0, m_options.m_queryCache.snapshotRestoreHostMB);
    return RVECTOR::LoadQueryCacheSnapshotFile(*queryCache, QueryCacheSnapshotIdentity(), path,
                                               prefillProvenance,
                                               std::uint64_t(restoreHostMB) * 1048576, strict,
                                               report)
               ? ErrorCode::Success
               : ErrorCode::Fail;
}

// Routes one query to head candidates through the native BKT head index. Only the native branch
// of SearchIndex uses it; the QueryCache routes on the GPU head matrix router.
template <typename T> ErrorCode Index<T>::RouteHead(QueryResult &query) const
{
    return m_index->SearchIndex(query);
}

// Searches the native BKT head index one row at a time. output receives count * results
// entries (overflow-checked), row-major.
template <typename T>
ErrorCode Index<T>::SearchNativeHeadBatch(const void *queries, SizeType count, int results,
                                          std::vector<BasicResult> &output) const
{
    if (!m_bReady)
        return ErrorCode::EmptyIndex;
    if (!queries || count < 1 || results < 1 || !m_index)
        return ErrorCode::EmptyData;
    std::uint64_t elements = 0;
    if (!CheckedPostingMultiply(static_cast<std::uint64_t>(count), static_cast<std::uint64_t>(results), elements) ||
        elements > output.max_size())
        return ErrorCode::MemoryOverFlow;
    output.resize(static_cast<std::size_t>(elements));
    // Every row owns its QueryResultSet; simultaneous callers share only the
    // immutable native head index and its existing workspace factory.
    for (SizeType row = 0; row < count; ++row)
    {
        COMMON::QueryResultSet<T> query(static_cast<const T *>(queries) + size_t(row) * GetFeatureDim(), results);
        ErrorCode ret = m_index->SearchIndex(query);
        if (ret != ErrorCode::Success)
            return ret;
        std::copy(query.GetResults(), query.GetResults() + results, output.data() + size_t(row) * results);
    }
    return ErrorCode::Success;
}

template <typename T> ErrorCode Index<T>::CheckQueryShape(VectorValueType valueType, DimensionType dimension) const
{
    if (valueType != GetEnumValueType<T>() || dimension != GetFeatureDim())
    {
        return ErrorCode::DimensionSizeMismatch;
    }
    return ErrorCode::Success;
}

template <typename T>
ErrorCode Index<T>::SearchIndexBatch(const void *queries, VectorValueType valueType, DimensionType dimension,
                                     SizeType count, int results, std::vector<BasicResult> &output) const
{
    const ErrorCode shape = CheckQueryShape(valueType, dimension);
    if (shape != ErrorCode::Success)
        return shape;
    return SearchIndexBatchImpl(queries, count, results, output);
}

template <typename T>
// Dispatch a public batch through the enabled runtime while preserving query-row order.
// Validate GPU type/configuration separately from the original CPU search path.
ErrorCode Index<T>::SearchIndexBatchImpl(const void *queries, SizeType count, int results,
                                         std::vector<BasicResult> &output) const
{
    if (!m_bReady)
        return ErrorCode::EmptyIndex;
    if (!queries || count < 1 || results < 1)
        return ErrorCode::EmptyData;
    // Keep routing capacity separate from final K: the public result buffer
    // contains K rows per query, while head selection can require more candidates.
    int capacity = std::max(results, m_options.m_searchInternalResultNum);

    // Branch 1: QueryCache runtime (EnableGpuPosting). It batches independent callers itself and
    // keeps the query row order. When its start fails (or failed before and is remembered), the
    // native branch below serves the batch: a QueryCache that cannot start must not take search
    // down. Callers that require the QueryCache call InitializeGpuPosting first, which still
    // returns Fail, so a measurement driver stops instead of measuring the native path.
    if (m_options.m_queryCache.enableGpuPosting &&
        InitializeQueryCacheRuntime() == ErrorCode::Success)
    {
        // Pin the shared service across submission and completion. Its own
        // dispatcher batches independent callers without changing their row order.
        auto queryCache = std::atomic_load(&m_queryCacheRuntime);
        if (queryCache)
            return queryCache->SearchBatch(queries, GetEnumValueType<T>(), GetFeatureDim(), count, results,
                                           (std::max)(m_options.m_searchInternalResultNum, m_options.m_queryCache.maxK),
                                           output);
    }
    // The native branch writes results into output in query-row order.
    output.resize(size_t(count) * results);
    // Branch 2 (default, no QueryCache): route every row with the native BKT head index, then
    // search the SSD postings of each row in order. Only the QueryCache uses the GPU head router.
    std::vector<BasicResult> routed;
    ErrorCode ret = SearchNativeHeadBatch(queries, count, capacity, routed);
    if (ret != ErrorCode::Success)
        return ret;
    for (SizeType row = 0; row < count; ++row)
    {
        // Row view into the caller's batch (GetFeatureDim() elements per row); `routed` holds
        // `capacity` heads per row.
        const T *target = static_cast<const T *>(queries) + size_t(row) * GetFeatureDim();
        COMMON::QueryResultSet<T> heads(target, capacity);
        std::copy_n(routed.data() + size_t(row) * capacity, capacity, heads.GetResults());
        QueryResult query(target, results, false);
        ret = SearchWithHeads(query, heads);
        if (ret != ErrorCode::Success)
            return ret;
        std::copy_n(query.GetResults(), results, output.data() + size_t(row) * results);
    }
    return ErrorCode::Success;
}

namespace
{
// Fills the metadata of every result entry of a finished query (the original SPANN metadata
// contract): an empty metadata entry for an unused result entry (VID < 0), else a copy of the
// vector's metadata.
// Does nothing unless the caller asked for metadata and the index has a metadata set. Shared by
// SearchWithHeads and the QueryCache branch of the single-query SearchIndex.
void FillResultMetadata(QueryResult &p_query, const std::shared_ptr<MetadataSet> &metadata)
{
    if (!p_query.WithMeta() || metadata == nullptr)
        return;
    for (int i = 0; i < p_query.GetResultNum(); ++i)
    {
        const SizeType vid = p_query.GetResult(i)->VID;
        p_query.SetMetadata(i, vid < 0 ? ByteArray::c_empty : metadata->GetMetadataCopy(vid));
    }
}
} // namespace

// Finishes a search from routed head candidates: SSD posting search, copy of the top results,
// then metadata.
template <typename T> ErrorCode Index<T>::SearchWithHeads(QueryResult &p_query, COMMON::QueryResultSet<T> &heads) const
{
    if (m_extraSearcher != nullptr)
    {
        ErrorCode ret = SearchDiskIndex(heads, nullptr);
        if (ret != ErrorCode::Success)
            return ret;
    }

    std::copy(heads.GetResults(), heads.GetResults() + p_query.GetResultNum(), p_query.GetResults());
    p_query.SetScanned(heads.GetScanned());
    // Preserve the original SPANN metadata contract after final posting reranking.
    FillResultMetadata(p_query, m_pMetadata);
    return ErrorCode::Success;
}

// The text of the "index:" line of GetDiagnostics() (keys documented in
// Core/Observation/IndexKeys.def): storage, PQ side and head matrix counters. The CPU
// pipeline counters have their own "cpu_pipeline:" line.
template <typename T> std::string Index<T>::FormatIndexDiagnostics() const
{
    std::string text;
    // Block pool and storage counters of the FILEIO store (empty for other extra searchers).
    if (m_extraSearcher)
        text += " " + m_extraSearcher->StorageDiagnostics();
    // PQ side files: sizes and load time, or the "off" marker. The settings of the PQ-guided
    // selective read (R, R_min, skip threshold, near part) are in the QueryCache effective-config
    // dump (gpu_pqRules_maxRows, gpu_pqRules_minRows, gpu_pqRules_skipColdShare,
    // gpu_pqRules_nearPercent).
    // The text LoadPqSide saved, so the keys stay the same after a QueryCache start has released
    // the host copy of the side files.
    const auto pqSideDiagnostics = std::atomic_load(&m_pqSideDiagnostics);
    text += pqSideDiagnostics ? " " + *pqSideDiagnostics : std::string(" pq_side_enabled=0");
    // GPU head matrix router counters. Only the QueryCache creates the router, so an index
    // without EnableGpuPosting prints no head_matrix_* keys (runs without the QueryCache keep
    // their key set).
    if (m_options.m_queryCache.enableGpuPosting)
        text += " " + m_headMatrixRouterOwner.Diagnostics();
    // Every part above starts with its separator blank; drop the first one so the string starts
    // with a key (the caller puts the label in front).
    if (!text.empty() && text.front() == ' ')
        text.erase(0, 1);
    return text;
}

// Single-query search with the same branches as SearchIndexBatch: QueryCache runtime, then
// head routing followed by SSD search.
template <typename T> ErrorCode Index<T>::SearchIndex(QueryResult &p_query, bool p_searchDeleted) const
{
    if (!m_bReady)
        return ErrorCode::EmptyIndex;
    if (!p_query.GetTarget() || p_query.GetResultNum() <= 0)
        return ErrorCode::EmptyData;
    int capacity = (std::max)(p_query.GetResultNum(), m_options.m_searchInternalResultNum);

    // Branch 1: QueryCache runtime serves the query as a batch of one. As in SearchIndexBatchImpl,
    // a failed (or remembered failed) start leaves the query to the native branch below, while
    // InitializeGpuPosting keeps reporting the failure.
    if (m_options.m_queryCache.enableGpuPosting &&
        InitializeQueryCacheRuntime() == ErrorCode::Success)
    {
        auto queryCache = std::atomic_load(&m_queryCacheRuntime);
        if (queryCache)
        {
            std::vector<BasicResult> results;
            const auto status = queryCache->SearchBatch(
                p_query.GetTarget(), GetEnumValueType<T>(), GetFeatureDim(), 1, p_query.GetResultNum(),
                (std::max)(m_options.m_searchInternalResultNum, m_options.m_queryCache.maxK), results);
            if (status != ErrorCode::Success)
                return status;
            std::copy(results.begin(), results.end(), p_query.GetResults());
            // No fabricated native Scanned count: this mixed path exposes its
            // actual GPU/CPU/SSD counters through GetDiagnostics instead.
            p_query.SetScanned(0);
            FillResultMetadata(p_query, m_pMetadata);
            return ErrorCode::Success;
        }
    }

    // Branch 2: route heads natively, then run the SSD search.
    COMMON::QueryResultSet<T> heads(static_cast<const T *>(p_query.GetTarget()), capacity);
    ErrorCode ret = RouteHead(heads);
    if (ret != ErrorCode::Success)
        return ret;
    return SearchWithHeads(p_query, heads);
}

template <typename T>
ErrorCode Index<T>::SearchIndexIterative(QueryResult &p_headQuery, QueryResult &p_query,
                                         COMMON::WorkSpace *p_indexWorkspace, ExtraWorkSpace *p_extraWorkspace,
                                         int p_batch, int &resultCount, bool first) const
{
    if (!m_bReady)
        return ErrorCode::EmptyIndex;

    COMMON::QueryResultSet<T> *p_headQueryResults = (COMMON::QueryResultSet<T> *)&p_headQuery;
    COMMON::QueryResultSet<T> *p_queryResults = (COMMON::QueryResultSet<T> *)&p_query;

    if (first)
    {
        p_headQueryResults->SetResultNum(m_options.m_searchInternalResultNum);
        p_headQueryResults->Reset();
        m_index->SearchIndexIterativeFromNeareast(*p_headQueryResults, p_indexWorkspace, true);
        p_extraWorkspace->m_loadPosting = true;
    }

    bool continueSearch = true;
    resultCount = 0;
    while (continueSearch && resultCount < p_batch)
    {
        bool oldRelaxedMono = p_extraWorkspace->m_relaxedMono;
        ErrorCode ret = SearchDiskIndexIterative(p_headQuery, p_query, p_extraWorkspace);
        bool found = (ret == ErrorCode::Success);
        if (!found && ret != ErrorCode::VectorNotFound) return ret;
        p_extraWorkspace->m_loadPosting = false;
        if (!found)
        {
            p_headQueryResults->SetResultNum(m_options.m_headBatch);
            p_headQueryResults->Reset();
            continueSearch = m_index->SearchIndexIterativeFromNeareast(*p_headQueryResults, p_indexWorkspace, false);
            p_extraWorkspace->m_loadPosting = true;

            if (!oldRelaxedMono && p_extraWorkspace->m_relaxedMono)
                continueSearch = false;
        }
        else
            resultCount++;
    }
    p_queryResults->SortResult();

    if (p_query.WithMeta() && nullptr != m_pMetadata)
    {
        for (int i = 0; i < resultCount; ++i)
        {
            SizeType result = p_query.GetResult(i)->VID;
            p_query.SetMetadata(i, (result < 0) ? ByteArray::c_empty : m_pMetadata->GetMetadataCopy(result));
        }
    }
    return ErrorCode::Success;
}

template <typename T>
std::shared_ptr<ResultIterator> Index<T>::GetIterator(const void *p_target, bool p_searchDeleted, std::function<bool(const ByteArray&)> p_filterFunc, int p_maxCheck) const
{
    if (!m_bReady)
        return nullptr;
    auto extraWorkspace = m_workSpaceFactory->GetWorkSpace();
    if (!extraWorkspace)
    {
        extraWorkspace.reset(new ExtraWorkSpace());
        m_extraSearcher->InitWorkSpace(extraWorkspace.get(), false);
    }
    else
    {
        m_extraSearcher->InitWorkSpace(extraWorkspace.get(), true);
    }
    extraWorkspace->m_filterFunc = p_filterFunc;
    extraWorkspace->m_relaxedMono = false;
    extraWorkspace->m_loadedPostingNum = 0;
    extraWorkspace->m_deduper.clear();
    extraWorkspace->m_postingIDs.clear();
    std::shared_ptr<ResultIterator> resultIterator = std::make_shared<SPANNResultIterator<T>>(
        this, m_index.get(), p_target, std::move(extraWorkspace),
        max(m_options.m_headBatch, m_options.m_searchInternalResultNum), p_maxCheck);
    return resultIterator;
}

template <typename T>
ErrorCode Index<T>::SearchIndexIterativeNext(QueryResult &p_query, COMMON::WorkSpace *workSpace, int p_batch,
                                             int &resultCount, bool p_isFirst, bool p_searchDeleted) const
{
    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "ITERATIVE NOT SUPPORT FOR SPANN");
    return ErrorCode::Undefined;
}

template <typename T> ErrorCode Index<T>::SearchIndexIterativeEnd(std::unique_ptr<COMMON::WorkSpace> space) const
{
    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "SearchIndexIterativeEnd NOT SUPPORT FOR SPANN");
    return ErrorCode::Fail;
}

template <typename T>
ErrorCode Index<T>::SearchIndexIterativeEnd(std::unique_ptr<SPANN::ExtraWorkSpace> extraWorkspace) const
{
    if (!m_bReady)
        return ErrorCode::EmptyIndex;

    if (extraWorkspace != nullptr)
        m_workSpaceFactory->ReturnWorkSpace(std::move(extraWorkspace));

    return ErrorCode::Success;
}

template <typename T>
bool Index<T>::SearchIndexIterativeFromNeareast(QueryResult &p_query, COMMON::WorkSpace *p_space, bool p_isFirst,
                                                bool p_searchDeleted) const
{
    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "SearchIndexIterativeFromNeareast NOT SUPPORT FOR SPANN");
    return false;
}

template <typename T>
ErrorCode Index<T>::SearchIndexWithFilter(QueryResult &p_query, std::function<bool(const ByteArray &)> filterFunc,
                                          int maxCheck, bool p_searchDeleted) const
{
    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Not Support Filter on SPANN Index!\n");
    return ErrorCode::Fail;
}

namespace
{

// The native part of one QueryCache CPU miss, as one resumable task. Ownership:
//   result_    the result set: head candidates in (prepared by SearchNativeDiskCore), the sorted
//              Top-K out; the AsyncSearch child borrows it.
//   workspace_ the pooled native workspace (posting plan, deduper, page buffers); the child borrows
//              it; returned to factory_ exactly once (after the child is gone).
//   output_ / scanned_  owned by the enclosing CPU evaluation; written only on success.
// Completion runs once, on the child's first Done: sort (on success), copy out, destroy the child,
// return the workspace, mark done. Destruction before completion (cancellation, shutdown) keeps the
// same order: child first, then the workspace, then the result set.
template <typename T> class NativeContinuationTask final : public CpuSearchTask
{
  public:
    NativeContinuationTask(const void *query, const std::vector<BasicResult> &heads,
                           std::vector<BasicResult> &destination, int &scanned)
        : result_(static_cast<const T *>(query), heads.size()), output_(destination), scanned_(scanned)
    {
        std::copy(heads.begin(), heads.end(), result_.GetResults());
    }

    ~NativeContinuationTask()
    {
        // The I/O child drains exceptional teardown before the workspace goes back to the pool.
        child_.reset();
        ReturnWorkspace();
    }

    // The result set that SearchNativeDiskCore prepares (posting plan, translated seeds, Reverse).
    COMMON::QueryResultSet<T> &Result()
    {
        return result_;
    }

    // Takes the prepared workspace and starts the native asynchronous search through
    // IExtraSearcher::BeginSearchIndex. Throws when the searcher has no asynchronous read path; the
    // workspace is returned to the pool first.
    void Start(std::unique_ptr<ExtraWorkSpace> workspace,
               std::shared_ptr<COMMON::IWorkSpaceFactory<ExtraWorkSpace>> factory,
               std::shared_ptr<IExtraSearcher> searcher, std::shared_ptr<VectorIndex> head)
    {
        workspace_ = std::move(workspace);
        factory_ = std::move(factory);
        searcher_ = std::move(searcher);
        child_ = searcher_->BeginSearchIndex(workspace_.get(), result_, std::move(head));
        if (!child_)
        {
            ReturnWorkspace();
            throw std::runtime_error("Asynchronous posting search is not supported by this searcher");
        }
    }

    // Drives the child; on its first Done runs the one-time completion described above.
    bool Advance() noexcept override
    {
        if (done_)
            return false;
        const bool progressed = child_->Advance();
        if (child_->State() != CpuSearchState::Done)
            return progressed;

        status_ = child_->Status();
        try
        {
            if (status_ == ErrorCode::Success)
            {
                result_.SortResult();
                output_.assign(result_.GetResults(), result_.GetResults() + result_.GetResultNum());
                scanned_ = result_.GetScanned();
            }
        }
        catch (...)
        {
            status_ = ErrorCode::Fail;
        }
        // Flush posting observations and recycle the drained workspace before publishing
        // completion to the QueryCache dispatcher or batch caller.
        child_.reset();
        ReturnWorkspace();
        done_ = true;
        return true;
    }
    void Cancel() noexcept override
    {
        if (child_)
            child_->Cancel();
    }
    CpuSearchState State() const noexcept override
    {
        return done_ ? CpuSearchState::Done : child_->State();
    }
    ErrorCode Status() const noexcept override
    {
        return status_;
    }

  private:
    // Returns the workspace to its pool once: clears the request-local observer and any read
    // callback left on the workspace's requests. The asynchronous search reads through its own
    // requests and leaves these callbacks empty, so normally nothing is cleared; checking each
    // callback first avoids assigning an empty function to every request of the workspace.
    void ReturnWorkspace() noexcept
    {
        if (!workspace_)
            return;
        workspace_->m_nativeObserver = nullptr;
        for (auto &read : workspace_->m_diskRequests)
        {
            if (read.m_callback)
                read.m_callback = {};
        }
        factory_->ReturnWorkSpace(std::move(workspace_));
    }

    COMMON::QueryResultSet<T> result_;
    std::vector<BasicResult> &output_;
    int &scanned_;
    std::unique_ptr<ExtraWorkSpace> workspace_;
    std::shared_ptr<COMMON::IWorkSpaceFactory<ExtraWorkSpace>> factory_;
    std::shared_ptr<IExtraSearcher> searcher_;
    std::unique_ptr<CpuSearchTask> child_;
    ErrorCode status_ = ErrorCode::Success;
    bool done_ = false;
};

// Shared by the public native API and the QueryCache CPU continuation. Keeping
// this one core preserves Posting policy, translation, Reverse/heap semantics,
// batch AIO, SIMD distance selection and the native deduper without re-entry.
// searchInternalResultNum and maxDistRatio are the only options it reads (SearchInternalResultNum
// and MaxDistRatio, both for the posting plan).
template <typename T, typename Translator, typename WorkspaceInitializer>
ErrorCode SearchNativeDiskCore(QueryResult &p_query, SearchStats *p_stats, int searchInternalResultNum,
                               float maxDistRatio, const std::shared_ptr<VectorIndex> &head,
                               const std::shared_ptr<IExtraSearcher> &searcher,
                               COMMON::IWorkSpaceFactory<ExtraWorkSpace> *workspaceFactory, SizeType translateCount,
                               Translator translateHead, WorkspaceInitializer initializeWorkspace,
                               NativePostingSearchObserver *observer = nullptr,
                               std::unique_ptr<ExtraWorkSpace> *preparedWorkspace = nullptr)
{
    if (nullptr == searcher)
        return ErrorCode::EmptyIndex;

    COMMON::QueryResultSet<T> *p_queryResults = (COMMON::QueryResultSet<T> *)&p_query;

    // Phase 1: take a pooled workspace; a pool miss creates a fresh one that the pool adopts later.
    auto workSpace = workspaceFactory->GetWorkSpace();
    if (!workSpace)
    {
        workSpace.reset(new ExtraWorkSpace());
        initializeWorkspace(workSpace.get(), false);
    }
    else
    {
        initializeWorkspace(workSpace.get(), true);
    }

    // Searcher/workspace channels use the same native batch-AIO path. The
    // observer is request-local and is cleared before recycling the workspace.
    workSpace->m_nativeObserver = observer;
    workSpace->m_deduper.clear();
    workSpace->m_postingIDs.clear();

    // Phase 2: select the posting targets (posting IDs and translated seeds) from the head results.
    PostingTargetParameters parameters;
    parameters.headCount = head->GetNumSamples();
    parameters.searchInternalResultNum = searchInternalResultNum;
    parameters.translateCount = translateCount;
    parameters.maxDistRatio = maxDistRatio;

    PostingTargets plan;
    ErrorCode planResult = SelectPostingsFromHeads(
        p_queryResults->GetResult(0), p_queryResults->GetResultNum(), parameters,
        [searcher](SizeType headID) { return searcher->CheckValidPosting(headID); }, translateHead, plan);
    if (planResult != ErrorCode::Success)
    {
        workSpace->m_nativeObserver = nullptr;
        workspaceFactory->ReturnWorkSpace(std::move(workSpace));
        return planResult;
    }

    // The observer may filter which postings are searched.
    if (observer && observer->allowPosting)
    {
        plan.postingIDs.erase(std::remove_if(plan.postingIDs.begin(), plan.postingIDs.end(),
                                             [&](SizeType cid) { return !observer->allowPosting(cid); }),
                              plan.postingIDs.end());
    }

    // Phase 3: install the posting list and replace head IDs with translated seed results.
    workSpace->m_postingIDs = std::move(plan.postingIDs);
    for (int position = 0; position < p_queryResults->GetResultNum(); ++position)
    {
        auto result = p_queryResults->GetResult(position);
        result->VID = plan.seedResults[position].VID;
        result->Dist = plan.seedResults[position].Dist;
    }

    // Reverse the translated seed results before the posting search.
    p_queryResults->Reverse();

    // Asynchronous mode: hand the prepared workspace to the caller, which starts the resumable
    // search in its NativeContinuationTask and returns the workspace to the same pool.
    if (preparedWorkspace)
    {
        *preparedWorkspace = std::move(workSpace);
        return ErrorCode::Success;
    }

    // Synchronous mode: search, and recycle the workspace on every path including exceptions.
    ErrorCode ret;
    try
    {
        ret = searcher->SearchIndex(workSpace.get(), *p_queryResults, head, p_stats);
    }
    catch (...)
    {
        workSpace->m_nativeObserver = nullptr;
        workspaceFactory->ReturnWorkSpace(std::move(workSpace));
        throw;
    }
    workSpace->m_nativeObserver = nullptr;
    workspaceFactory->ReturnWorkSpace(std::move(workSpace));
    if (ret != ErrorCode::Success)
        return ret;
    p_queryResults->SortResult();
    return ErrorCode::Success;
}

} // namespace

// Synchronous native SSD search from head candidates in query.
template <typename T> ErrorCode Index<T>::SearchDiskIndex(QueryResult &query, SearchStats *stats) const
{
    return SearchNativeDiskCore<T>(
        query, stats, m_options.m_searchInternalResultNum, m_options.m_maxDistRatio, m_index,
        m_extraSearcher, m_workSpaceFactory.get(), m_vectorTranslateMap.R(),
        [this](SizeType headID) { return *m_vectorTranslateMap[headID]; },
        [this](ExtraWorkSpace *workspace, bool clear) { m_extraSearcher->InitWorkSpace(workspace, clear); });
}

// Native continuation of the QueryCache CPU path: returns a CpuSearchTask that a CPU worker's
// window advances while I/O is pending.
template <typename T> NativeAsyncContinuation Index<T>::CreateNativeAsyncContinuation() const
{
    // Requires a raw SPANN index whose searcher implements BeginSearchIndex.
    std::shared_ptr<IExtraSearcher> searcher = m_extraSearcher;
    if (!searcher || !m_index || m_pQuantizer || m_index->m_pQuantizer ||
        searcher->NativeSearchChannelCapacity() == 0)
        throw std::invalid_argument("CPU pipeline requires raw SPANN with an asynchronous posting searcher");
    auto factory = std::make_shared<COMMON::SharedPoolWorkSpaceFactory<ExtraWorkSpace>>();
    // Live head-ID -> original-VID translation. SPFresh splits append heads while the cache serves,
    // so the table is read at search time instead of being copied here. The pointer refers to this
    // index's own table: ResetGpuPosting (also run by the destructor) destroys every continuation
    // before the table goes away.
    const COMMON::Dataset<std::uint64_t> *translation = &m_vectorTranslateMap;
    const auto head = m_index;
    // The two options the native search reads (the raw-head check below and the posting plan),
    // copied now like the rest of the runtime configuration: every option change runs
    // ResetGpuPosting (SetParameter), which drops the runtime that owns this continuation, and the
    // next runtime creates a new continuation with the new values.
    const int searchInternalResultNum = m_options.m_searchInternalResultNum;
    const float maxDistRatio = m_options.m_maxDistRatio;

    // Lambda: validates the raw head candidates and starts the native search as one
    // NativeContinuationTask.
    return [head, searcher, searchInternalResultNum, maxDistRatio, translation,
            factory](const void *query, const std::vector<BasicResult> &rawHeads, NativePostingSearchObserver *observer,
                     std::vector<BasicResult> &output, int &scanned) -> std::unique_ptr<CpuSearchTask> {
        if (!query || rawHeads.empty() || rawHeads.size() > 4096 ||
            rawHeads.size() < static_cast<std::size_t>(searchInternalResultNum))
            throw std::invalid_argument("Invalid CPU pipeline raw heads");
        auto task = std::make_unique<NativeContinuationTask<T>>(query, rawHeads, output, scanned);

        // Prepare the posting plan and the translated seeds in the task's result set; the prepared
        // workspace comes back instead of being searched synchronously.
        std::unique_ptr<ExtraWorkSpace> workspace;
        const auto status = SearchNativeDiskCore<T>(
            task->Result(), nullptr, searchInternalResultNum, maxDistRatio, head, searcher,
            factory.get(), translation->R(),
            [translation](SizeType cid) { return static_cast<std::uint64_t>(*(*translation)[cid]); },
            [searcher](ExtraWorkSpace *workspace, bool clear) {
                // The searcher sizes the workspace from the options it was loaded with.
                searcher->InitWorkSpace(workspace, clear);
            },
            observer, &workspace);
        if (status != ErrorCode::Success)
            throw std::runtime_error("CPU pipeline native preparation failed");

        // Start the resumable search; the task owns the workspace from here on.
        task->Start(std::move(workspace), factory, searcher, head);
        return task;
    };
}

template <typename T>
ErrorCode Index<T>::SearchDiskIndexIterative(QueryResult &p_headQuery, QueryResult &p_query,
                                        ExtraWorkSpace *extraWorkspace) const
{
    if (extraWorkspace->m_loadPosting)
    {
        COMMON::QueryResultSet<T> *p__headQueryResults = (COMMON::QueryResultSet<T> *)&p_headQuery;
        // std::shared_ptr<ExtraWorkSpace> workSpace = m_workSpacePool->Rent();
        // workSpace->m_deduper.clear();
        extraWorkspace->m_postingIDs.clear();

        // float limitDist = p_queryResults->GetResult(0)->Dist * m_options.m_maxDistRatio;

        for (int i = 0; i < p__headQueryResults->GetResultNum(); ++i)
        {
            auto res = p__headQueryResults->GetResult(i);
            // break or continue
            if (res->VID == -1)
                break;
            if (m_extraSearcher->CheckValidPosting(res->VID))
            {
                extraWorkspace->m_postingIDs.emplace_back(res->VID);
            }

            if (m_vectorTranslateMap.R() != 0)
                res->VID = static_cast<SizeType>(*(m_vectorTranslateMap[res->VID]));
            else
            {
                res->VID = -1;
                res->Dist = MaxDist;
            }
            if (res->VID == MaxSize)
            {
                res->VID = -1;
                res->Dist = MaxDist;
            }
        }
        extraWorkspace->m_loadedPostingNum += (int)(extraWorkspace->m_postingIDs.size());
    }

    ErrorCode ret = m_extraSearcher->SearchIterativeNext(extraWorkspace, p_headQuery, p_query, m_index, this);
    if (ret == ErrorCode::VectorNotFound && extraWorkspace->m_loadedPostingNum >= m_options.m_searchInternalResultNum)
        extraWorkspace->m_relaxedMono = true;
    return ret;
}

template <typename T> std::unique_ptr<COMMON::WorkSpace> Index<T>::RentWorkSpace(int batch, std::function<bool(const ByteArray&)> p_filterFunc, int p_maxCheck) const
{
    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "RentWorkSpace NOT SUPPORT FOR SPANN");
    return nullptr;
}

template <typename T>
ErrorCode Index<T>::DebugSearchDiskIndex(QueryResult &p_query, int p_subInternalResultNum, int p_internalResultNum,
                                         SearchStats *p_stats, std::set<int> *truth,
                                         std::map<int, std::set<int>> *found) const
{
    if (nullptr == m_extraSearcher)
        return ErrorCode::EmptyIndex;

    COMMON::QueryResultSet<T> newResults(*((COMMON::QueryResultSet<T> *)&p_query));
    for (int i = 0; i < newResults.GetResultNum(); ++i)
    {
        auto res = newResults.GetResult(i);
        if (res->VID == -1)
            break;

        auto global_VID = -1;
        if (m_vectorTranslateMap.R() != 0)
            global_VID = static_cast<SizeType>(*(m_vectorTranslateMap[res->VID]));
        if (truth && truth->count(global_VID))
            (*found)[res->VID].insert(global_VID);
        res->VID = global_VID;
    }
    newResults.Reverse();

    auto workSpace = m_workSpaceFactory->GetWorkSpace();
    if (!workSpace)
    {
        workSpace.reset(new ExtraWorkSpace());
        m_extraSearcher->InitWorkSpace(workSpace.get(), false);
    }
    else
    {
        m_extraSearcher->InitWorkSpace(workSpace.get(), true);
    }
    workSpace->m_deduper.clear();

    int partitions = (p_internalResultNum + p_subInternalResultNum - 1) / p_subInternalResultNum;
    float limitDist = p_query.GetResult(0)->Dist * m_options.m_maxDistRatio;
    for (SizeType p = 0; p < partitions; p++)
    {
        int subInternalResultNum = min(p_subInternalResultNum, p_internalResultNum - p_subInternalResultNum * p);

        workSpace->m_postingIDs.clear();

        for (int i = p * p_subInternalResultNum; i < p * p_subInternalResultNum + subInternalResultNum; i++)
        {
            auto res = p_query.GetResult(i);
            if (res->VID == -1 || (limitDist > 0.1 && res->Dist > limitDist))
                break;
            if (!m_extraSearcher->CheckValidPosting(res->VID))
                continue;
            workSpace->m_postingIDs.emplace_back(res->VID);
        }

        m_extraSearcher->SearchIndex(workSpace.get(), newResults, m_index, p_stats, truth, found);
    }
    m_workSpaceFactory->ReturnWorkSpace(std::move(workSpace));
    newResults.SortResult();
    std::copy(newResults.GetResults(), newResults.GetResults() + newResults.GetResultNum(), p_query.GetResults());
    return ErrorCode::Success;
}

template <typename T>
ErrorCode Index<T>::GetPostingDebug(SizeType vid, std::vector<SizeType> &VIDs, std::shared_ptr<VectorSet> &vecs)
{
    VIDs.clear();
    if (!m_extraSearcher)
        return ErrorCode::EmptyIndex;
    if (!m_extraSearcher->CheckValidPosting(vid))
        return ErrorCode::Fail;

    auto workSpace = m_workSpaceFactory->GetWorkSpace();
    if (!workSpace)
    {
        workSpace.reset(new ExtraWorkSpace());
        m_extraSearcher->InitWorkSpace(workSpace.get(), false);
    }
    else
    {
        m_extraSearcher->InitWorkSpace(workSpace.get(), true);
    }
    workSpace->m_deduper.clear();

    auto out = m_extraSearcher->GetPostingDebug(workSpace.get(), m_index, vid, VIDs, vecs);
    m_workSpaceFactory->ReturnWorkSpace(std::move(workSpace));
    return out;
}

template <typename T> void Index<T>::SelectHeadAdjustOptions(int p_vectorCount)
{
    SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Begin Adjust Parameters...\n");

    if (m_options.m_headVectorCount != 0)
        m_options.m_ratio = m_options.m_headVectorCount * 1.0 / p_vectorCount;
    int headCnt = static_cast<int>(std::round(m_options.m_ratio * p_vectorCount));
    if (headCnt == 0)
    {
        for (double minCnt = 1; headCnt == 0; minCnt += 0.2)
        {
            m_options.m_ratio = minCnt / p_vectorCount;
            headCnt = static_cast<int>(std::round(m_options.m_ratio * p_vectorCount));
        }

        SPTAGLIB_LOG(Helper::LogLevel::LL_Info,
                     "Setting requires to select none vectors as head, adjusted it to %d vectors\n", headCnt);
    }

    if (m_options.m_iBKTKmeansK > headCnt)
    {
        m_options.m_iBKTKmeansK = headCnt;
        SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Setting of cluster number is less than head count, adjust it to %d\n",
                     headCnt);
    }

    if (m_options.m_selectThreshold == 0)
    {
        m_options.m_selectThreshold = min(p_vectorCount - 1, static_cast<int>(1 / m_options.m_ratio));
        SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Set SelectThreshold to %d\n", m_options.m_selectThreshold);
    }

    if (m_options.m_splitThreshold == 0)
    {
        m_options.m_splitThreshold = min(p_vectorCount - 1, static_cast<int>(m_options.m_selectThreshold * 2));
        SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Set SplitThreshold to %d\n", m_options.m_splitThreshold);
    }

    if (m_options.m_splitFactor == 0)
    {
        m_options.m_splitFactor = min(p_vectorCount - 1, static_cast<int>(std::round(1 / m_options.m_ratio) + 0.5));
        SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Set SplitFactor to %d\n", m_options.m_splitFactor);
    }
}

template <typename T>
int Index<T>::SelectHeadDynamicallyInternal(const std::shared_ptr<COMMON::BKTree> p_tree, int p_nodeID,
                                            const Options &p_opts, std::vector<int> &p_selected)
{
    typedef std::pair<int, int> CSPair;
    std::vector<CSPair> children;
    int childrenSize = 1;
    const auto &node = (*p_tree)[p_nodeID];
    if (node.childStart >= 0)
    {
        children.reserve(node.childEnd - node.childStart);
        for (int i = node.childStart; i < node.childEnd; ++i)
        {
            int cs = SelectHeadDynamicallyInternal(p_tree, i, p_opts, p_selected);
            if (cs > 0)
            {
                children.emplace_back(i, cs);
                childrenSize += cs;
            }
        }
    }

    if (childrenSize >= p_opts.m_selectThreshold)
    {
        if (node.centerid < (*p_tree)[0].centerid)
        {
            p_selected.push_back(node.centerid);
        }

        if (childrenSize > p_opts.m_splitThreshold)
        {
            std::sort(children.begin(), children.end(),
                      [](const CSPair &a, const CSPair &b) { return a.second > b.second; });

            size_t selectCnt = static_cast<size_t>(std::ceil(childrenSize * 1.0 / p_opts.m_splitFactor) + 0.5);
            // if (selectCnt > 1) selectCnt -= 1;
            for (size_t i = 0; i < selectCnt && i < children.size(); ++i)
            {
                p_selected.push_back((*p_tree)[children[i].first].centerid);
            }
        }

        return 0;
    }

    return childrenSize;
}

template <typename T>
void Index<T>::SelectHeadDynamically(const std::shared_ptr<COMMON::BKTree> p_tree, int p_vectorCount,
                                     std::vector<int> &p_selected)
{
    p_selected.clear();
    p_selected.reserve(p_vectorCount);

    if (static_cast<int>(std::round(m_options.m_ratio * p_vectorCount)) >= p_vectorCount)
    {
        for (int i = 0; i < p_vectorCount; ++i)
        {
            p_selected.push_back(i);
        }

        return;
    }

    // Evaluate select/split threshold candidates in parallel (HeadSelection::Search, one OpenMP
    // worker per select threshold, up to m_iSelectHeadNumberOfThreads); the result is reduced in
    // the original trial order.
    const HeadSelection::Parameters parameters{p_vectorCount, m_options.m_ratio, m_options.m_selectThreshold,
                                               m_options.m_splitThreshold, m_options.m_splitFactor};
    const auto result = HeadSelection::Search(*p_tree, parameters, std::max(1, m_options.m_iSelectHeadNumberOfThreads));

    // Emit the original trace in its original order after the worker join.
    for (const auto &trial : result.trials)
    {
        SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Select Threshold: %d, Split Threshold: %d, diff: %.2lf%%.\n",
                     trial.selectThreshold, trial.splitThreshold, trial.diff * 100.0);
    }
    Options opts = m_options;
    opts.m_selectThreshold = result.selectThreshold;
    opts.m_splitThreshold = result.splitThreshold;
    SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Final Select Threshold: %d, Split Threshold: %d.\n",
                 opts.m_selectThreshold, opts.m_splitThreshold);

    p_selected.clear();
    SelectHeadDynamicallyInternal(p_tree, 0, opts, p_selected);
    std::sort(p_selected.begin(), p_selected.end());
    p_selected.erase(std::unique(p_selected.begin(), p_selected.end()), p_selected.end());
}

template <typename T>
template <typename InternalDataType>
bool Index<T>::SelectHeadInternal(std::shared_ptr<Helper::VectorSetReader> &p_reader)
{
    std::shared_ptr<VectorSet> vectorset = p_reader->GetVectorSet();
    if (m_options.m_distCalcMethod == DistCalcMethod::Cosine && !p_reader->IsNormalized())
        vectorset->Normalize(m_options.m_iSelectHeadNumberOfThreads);
    SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Begin initial data (%d,%d)...\n", vectorset->Count(),
                 vectorset->Dimension());

    COMMON::Dataset<InternalDataType> data(vectorset->Count(), vectorset->Dimension(), vectorset->Count(),
                                           vectorset->Count() + 1, (InternalDataType *)vectorset->GetData());

    auto t1 = std::chrono::high_resolution_clock::now();
    SelectHeadAdjustOptions(data.R());
    std::vector<int> selected;
    if (data.R() == 1)
    {
        selected.push_back(0);
    }
    else if (Helper::StrUtils::StrEqualIgnoreCase(m_options.m_selectType.c_str(), "Random"))
    {
        std::mt19937 rg;
        SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Start generating Random head.\n");
        selected.resize(data.R());
        for (int i = 0; i < data.R(); i++)
            selected[i] = i;
        std::shuffle(selected.begin(), selected.end(), rg);
        int headCnt = static_cast<int>(std::round(m_options.m_ratio * data.R()));
        selected.resize(headCnt);
    }
    else if (Helper::StrUtils::StrEqualIgnoreCase(m_options.m_selectType.c_str(), "BKT"))
    {
        SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Start generating BKT.\n");
        std::shared_ptr<COMMON::BKTree> bkt = std::make_shared<COMMON::BKTree>();
        bkt->m_iBKTKmeansK = m_options.m_iBKTKmeansK;
        bkt->m_iBKTLeafSize = m_options.m_iBKTLeafSize;
        bkt->m_iSamples = m_options.m_iSamples;
        bkt->m_iTreeNumber = m_options.m_iTreeNumber;
        bkt->m_fBalanceFactor = m_options.m_fBalanceFactor;
        bkt->m_parallelBuild = m_options.m_parallelBKTBuild;
        bkt->m_pQuantizer = m_pQuantizer;
        SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Start invoking BuildTrees.\n");
        SPTAGLIB_LOG(
            Helper::LogLevel::LL_Info,
            "BKTKmeansK: %d, BKTLeafSize: %d, Samples: %d, BKTLambdaFactor:%f TreeNumber: %d, ThreadNum: %d.\n",
            bkt->m_iBKTKmeansK, bkt->m_iBKTLeafSize, bkt->m_iSamples, bkt->m_fBalanceFactor, bkt->m_iTreeNumber,
            m_options.m_iSelectHeadNumberOfThreads);

        bkt->BuildTrees<InternalDataType>(data, m_options.m_distCalcMethod, m_options.m_iSelectHeadNumberOfThreads,
                                          nullptr, nullptr, true);
        auto t2 = std::chrono::high_resolution_clock::now();
        double elapsedSeconds = std::chrono::duration_cast<std::chrono::seconds>(t2 - t1).count();
        SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "End invoking BuildTrees.\n");
        SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Invoking BuildTrees used time: %.2lf minutes (about %.2lf hours).\n",
                     elapsedSeconds / 60.0, elapsedSeconds / 3600.0);

        if (m_options.m_saveBKT)
        {
            std::stringstream bktFileNameBuilder;
            bktFileNameBuilder << m_options.m_vectorPath << ".bkt." << m_options.m_iBKTKmeansK << "_"
                               << m_options.m_iBKTLeafSize << "_" << m_options.m_iTreeNumber << "_"
                               << m_options.m_iSamples << "_" << static_cast<int>(m_options.m_distCalcMethod) << ".bin";
            bkt->SaveTrees(bktFileNameBuilder.str());
        }
        SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Finish generating BKT.\n");

        SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Start selecting nodes...Select Head Dynamically...\n");
        SelectHeadDynamically(bkt, data.R(), selected);

        if (selected.empty())
        {
            SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Can't select any vector as head with current settings\n");
            return false;
        }
    }

    SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Seleted Nodes: %u, about %.2lf%% of total.\n",
                 static_cast<unsigned int>(selected.size()), selected.size() * 100.0 / data.R());

    if (!m_options.m_noOutput)
    {
        std::sort(selected.begin(), selected.end());

        std::shared_ptr<Helper::DiskIO> output = SPTAG::f_createIO(), outputIDs = SPTAG::f_createIO();
        if (output == nullptr || outputIDs == nullptr ||
            !output->Initialize((m_options.m_indexDirectory + FolderSep + m_options.m_headVectorFile).c_str(),
                                std::ios::binary | std::ios::out) ||
            !outputIDs->Initialize((m_options.m_indexDirectory + FolderSep + m_options.m_headIDFile).c_str(),
                                   std::ios::binary | std::ios::out))
        {
            SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Failed to create output file:%s %s\n",
                         (m_options.m_indexDirectory + FolderSep + m_options.m_headVectorFile).c_str(),
                         (m_options.m_indexDirectory + FolderSep + m_options.m_headIDFile).c_str());
            return false;
        }

        SizeType val = static_cast<SizeType>(selected.size());
        if (output->WriteBinary(sizeof(val), reinterpret_cast<char *>(&val)) != sizeof(val))
        {
            SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Failed to write output file!\n");
            return false;
        }
        if (outputIDs->WriteBinary(sizeof(val), reinterpret_cast<char *>(&val)) != sizeof(val))
        {
            SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Failed to write outputID file!\n");
            return false;
        }
        DimensionType dt = data.C();
        if (output->WriteBinary(sizeof(dt), reinterpret_cast<char *>(&dt)) != sizeof(dt))
        {
            SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Failed to write output file!\n");
            return false;
        }
        dt = 1;
        if (outputIDs->WriteBinary(sizeof(dt), reinterpret_cast<char *>(&dt)) != sizeof(dt))
        {
            SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Failed to write outputID file!\n");
            return false;
        }
        for (int i = 0; i < selected.size(); i++)
        {
            uint64_t vid = static_cast<uint64_t>(selected[i]);
            if (outputIDs->WriteBinary(sizeof(vid), reinterpret_cast<char *>(&vid)) != sizeof(vid))
            {
                SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Failed to write output file!\n");
                return false;
            }

            if (output->WriteBinary(sizeof(InternalDataType) * data.C(), (char *)(data[vid])) !=
                sizeof(InternalDataType) * data.C())
            {
                SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Failed to write output file!\n");
                return false;
            }
        }
    }
    auto t3 = std::chrono::high_resolution_clock::now();
    double elapsedSeconds = std::chrono::duration_cast<std::chrono::seconds>(t3 - t1).count();
    SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Total used time: %.2lf minutes (about %.2lf hours).\n",
                 elapsedSeconds / 60.0, elapsedSeconds / 3600.0);
    return true;
}

template <typename T> ErrorCode Index<T>::BuildIndexInternal(std::shared_ptr<Helper::VectorSetReader> &p_reader)
{
    // Runtimes derived from the old index state are dropped before rebuilding.
    ResetGpuPosting();
    if (!(m_options.m_indexDirectory.empty()) && !(direxists(m_options.m_indexDirectory.c_str())))
    {
        mkdir(m_options.m_indexDirectory.c_str());
    }
    if (!(m_options.m_persistentBufferPath.empty()) && !(direxists(m_options.m_persistentBufferPath.c_str())))
    {
        mkdir(m_options.m_persistentBufferPath.c_str());
    }
    SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Begin Select Head...\n");
    auto t1 = std::chrono::high_resolution_clock::now();
    if (m_options.m_selectHead)
    {
        bool success = false;
        if (m_pQuantizer)
        {
            success = SelectHeadInternal<std::uint8_t>(p_reader);
        }
        else
        {
            success = SelectHeadInternal<T>(p_reader);
        }
        if (!success)
        {
            SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "SelectHead Failed!\n");
            return ErrorCode::Fail;
        }
    }
    auto t2 = std::chrono::high_resolution_clock::now();
    double selectHeadTime = std::chrono::duration_cast<std::chrono::seconds>(t2 - t1).count();
    SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "select head time: %.2lfs\n", selectHeadTime);

    SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Begin Build Head...\n");
    if (m_options.m_buildHead)
    {
        auto valueType = m_pQuantizer ? SPTAG::VectorValueType::UInt8 : m_options.m_valueType;
        auto dims = m_pQuantizer ? m_pQuantizer->GetNumSubvectors() : m_options.m_dim;

        m_index = SPTAG::VectorIndex::CreateInstance(m_options.m_indexAlgoType, valueType);
        m_index->SetParameter("DistCalcMethod", SPTAG::Helper::Convert::ConvertToString(m_options.m_distCalcMethod));
        m_index->SetParameter("ParallelBKTBuild", m_options.m_parallelBKTBuild ? "true" : "false");
        m_index->SetQuantizer(m_pQuantizer);
        for (const auto &iter : m_headParameters)
        {
            m_index->SetParameter(iter.first.c_str(), iter.second.c_str());
        }

        std::shared_ptr<Helper::ReaderOptions> vectorOptions(
            new Helper::ReaderOptions(valueType, dims, VectorFileType::DEFAULT));
        auto vectorReader = Helper::VectorSetReader::CreateInstance(vectorOptions);
        if (ErrorCode::Success !=
            vectorReader->LoadFile(m_options.m_indexDirectory + FolderSep + m_options.m_headVectorFile))
        {
            SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Failed to read head vector file.\n");
            return ErrorCode::Fail;
        }
        {
            auto headvectorset = vectorReader->GetVectorSet();
            if (m_index->BuildIndex(headvectorset, nullptr, false, true, true) != ErrorCode::Success)
            {
                SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Failed to build head index.\n");
                return ErrorCode::Fail;
            }
            if (!m_options.m_quantizerFilePath.empty())
                m_index->SetQuantizerFileName(
                    m_options.m_quantizerFilePath.substr(m_options.m_quantizerFilePath.find_last_of("/\\") + 1));
            if (m_index->SaveIndex(m_options.m_indexDirectory + FolderSep + m_options.m_headIndexFolder) !=
                ErrorCode::Success)
            {
                SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Failed to save head index.\n");
                return ErrorCode::Fail;
            }
        }
        m_index.reset();
        if (LoadIndex(m_options.m_indexDirectory + FolderSep + m_options.m_headIndexFolder, m_index) !=
            ErrorCode::Success)
        {
            SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Cannot load head index from %s!\n",
                         (m_options.m_indexDirectory + FolderSep + m_options.m_headIndexFolder).c_str());
        }
    }
    auto t3 = std::chrono::high_resolution_clock::now();
    double buildHeadTime = std::chrono::duration_cast<std::chrono::seconds>(t3 - t2).count();
    SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "select head time: %.2lfs build head time: %.2lfs\n", selectHeadTime,
                 buildHeadTime);

    SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Begin Build SSDIndex...\n");
    if (m_options.m_enableSSD)
    {
        if (m_index == nullptr && LoadIndex(m_options.m_indexDirectory + FolderSep + m_options.m_headIndexFolder,
                                            m_index) != ErrorCode::Success)
        {
            SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Cannot load head index from %s!\n",
                         (m_options.m_indexDirectory + FolderSep + m_options.m_headIndexFolder).c_str());
            return ErrorCode::Fail;
        }
        m_index->SetQuantizer(m_pQuantizer);
        if (!CheckHeadIndexType())
            return ErrorCode::Fail;

        m_index->SetParameter("NumberOfThreads", std::to_string(m_options.m_iSSDNumberOfThreads));
        m_index->SetParameter("MaxCheck", std::to_string(m_options.m_maxCheck));
        m_index->SetParameter("HashTableExponent", std::to_string(m_options.m_hashExp));

        m_index->UpdateIndex();

        if (m_options.m_storage == Storage::STATIC)
        {
            if (m_pQuantizer)
                m_extraSearcher.reset(new ExtraStaticSearcher<std::uint8_t>());
            else
                m_extraSearcher.reset(new ExtraStaticSearcher<T>());
        }
        else
        {
            if (m_pQuantizer)
                m_extraSearcher.reset(new ExtraDynamicSearcher<std::uint8_t>(m_options));
            else
                m_extraSearcher.reset(new ExtraDynamicSearcher<T>(m_options));
        }

       {
            std::shared_ptr<Helper::DiskIO> ptr = SPTAG::f_createIO();
            if (ptr == nullptr ||
                !ptr->Initialize((m_options.m_indexDirectory + FolderSep + m_options.m_headIDFile).c_str(),
                                 std::ios::binary | std::ios::in))
            {
                SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Failed to open headIDFile file:%s\n",
                             (m_options.m_indexDirectory + FolderSep + m_options.m_headIDFile).c_str());
                return ErrorCode::Fail;
            }
            m_vectorTranslateMap.Load(ptr, m_index->m_iDataBlockSize, m_index->m_iDataCapacity);
        }

        if (m_options.m_buildSsdIndex)
        {
            if (m_options.m_storage != Storage::STATIC && !m_extraSearcher->Available())
            {
                SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Extrasearcher is not available and failed to initialize.\n");
                return ErrorCode::Fail;
            }
            if (!m_extraSearcher->BuildIndex(p_reader, m_index, m_options, m_versionMap, m_vectorTranslateMap))
            {
                SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "BuildSSDIndex Failed!\n");
                return ErrorCode::Fail;
            }

            if (!m_options.m_excludehead)
            {
                std::uint64_t vid = (std::uint64_t)MaxSize;
                for (int i = 0; i < m_vectorTranslateMap.R(); i++) {
                    *(m_vectorTranslateMap[i]) = vid;
                }
                m_vectorTranslateMap.Save(m_options.m_indexDirectory + FolderSep + m_options.m_headIDFile);
                SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Include all vectors into SSD index...\n");
            }
        }

        if (!m_extraSearcher->LoadIndex(m_options, m_versionMap, m_vectorTranslateMap, m_index))
        {
            SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Cannot Load SSDIndex!\n");
            if (m_options.m_buildSsdIndex)
            {
                return ErrorCode::Fail;
            }
            else
            {
                m_extraSearcher.reset();
            }
        }

        if (m_extraSearcher != nullptr)
        {
            if ((m_options.m_storage != Storage::STATIC) && m_options.m_preReassign)
            {
                if (m_extraSearcher->RefineIndex(m_index) != ErrorCode::Success)
                    return ErrorCode::Fail;
            }
        }
    }

    auto t4 = std::chrono::high_resolution_clock::now();
    double buildSSDTime = std::chrono::duration_cast<std::chrono::seconds>(t4 - t3).count();
    SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "select head time: %.2lfs build head time: %.2lfs build ssd time: %.2lfs\n",
                 selectHeadTime, buildHeadTime, buildSSDTime);

    if (m_options.m_deleteHeadVectors)
    {
        if (fileexists((m_options.m_indexDirectory + FolderSep + m_options.m_headVectorFile).c_str()) &&
            remove((m_options.m_indexDirectory + FolderSep + m_options.m_headVectorFile).c_str()) != 0)
        {
            SPTAGLIB_LOG(Helper::LogLevel::LL_Warning, "Head vector file can't be removed.\n");
        }
    }

    m_bReady = true;
    return ErrorCode::Success;
}
template <typename T> ErrorCode Index<T>::BuildIndex(bool p_normalized)
{
    // Runtimes derived from the old index state are dropped before rebuilding.
    ResetGpuPosting();
    SPTAG::VectorValueType valueType = m_pQuantizer ? SPTAG::VectorValueType::UInt8 : m_options.m_valueType;
    SizeType dim = m_pQuantizer ? m_pQuantizer->GetNumSubvectors() : m_options.m_dim;
    std::shared_ptr<Helper::ReaderOptions> vectorOptions(
        new Helper::ReaderOptions(valueType, dim, m_options.m_vectorType, m_options.m_vectorDelimiter,
                                  m_options.m_iSSDNumberOfThreads, p_normalized));
    // A read-only mapping cannot satisfy the in-place Normalize done in SelectHead, so mmap is
    // only enabled when no normalization is required (L2, or already-normalized Cosine input).
    bool needNormalize = (m_options.m_distCalcMethod == DistCalcMethod::Cosine) && !p_normalized;
    vectorOptions->m_useMmap = m_options.m_mmapVectors && !needNormalize;
    if (m_options.m_mmapVectors && needNormalize)
    {
        SPTAGLIB_LOG(Helper::LogLevel::LL_Warning,
                     "MmapVectors disabled: Cosine with un-normalized input requires in-place "
                     "Normalize; using in-memory load. Pre-normalize input or use L2 to enable mmap.\n");
    }
    auto vectorReader = Helper::VectorSetReader::CreateInstance(vectorOptions);
    if (m_options.m_vectorPath.empty())
    {
        SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Vector file is empty. Skipping loading.\n");
    }
    else
    {
        if (ErrorCode::Success != vectorReader->LoadFile(m_options.m_vectorPath))
        {
            SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Failed to read vector file.\n");
            return ErrorCode::Fail;
        }
        m_options.m_vectorSize = vectorReader->GetVectorSet()->Count();
    }
    return BuildIndexInternal(vectorReader);
}

template <typename T>
ErrorCode Index<T>::BuildIndex(const void *p_data, SizeType p_vectorNum, DimensionType p_dimension, bool p_normalized,
                               bool p_shareOwnership)
{
    ResetGpuPosting();
    if (p_data == nullptr || p_vectorNum == 0 || p_dimension == 0)
        return ErrorCode::EmptyData;

    std::shared_ptr<VectorSet> vectorSet;
    if (p_shareOwnership)
    {
        vectorSet.reset(
            new BasicVectorSet(ByteArray((std::uint8_t *)p_data, sizeof(T) * p_vectorNum * p_dimension, false),
                               GetEnumValueType<T>(), p_dimension, p_vectorNum));
    }
    else
    {
        ByteArray arr = ByteArray::Alloc(sizeof(T) * p_vectorNum * p_dimension);
        memcpy(arr.Data(), p_data, sizeof(T) * p_vectorNum * p_dimension);
        vectorSet.reset(new BasicVectorSet(arr, GetEnumValueType<T>(), p_dimension, p_vectorNum));
    }

    if (m_options.m_distCalcMethod == DistCalcMethod::Cosine && !p_normalized)
    {
        vectorSet->Normalize(m_options.m_iSSDNumberOfThreads);
    }
    SPTAG::VectorValueType valueType = m_pQuantizer ? SPTAG::VectorValueType::UInt8 : m_options.m_valueType;
    std::shared_ptr<Helper::VectorSetReader> vectorReader(new Helper::MemoryVectorReader(
        std::make_shared<Helper::ReaderOptions>(valueType, p_dimension, VectorFileType::DEFAULT,
                                                m_options.m_vectorDelimiter, m_options.m_iSSDNumberOfThreads, true),
        vectorSet));

    m_options.m_valueType = GetEnumValueType<T>();
    m_options.m_dim = p_dimension;
    m_options.m_vectorSize = p_vectorNum;
    return BuildIndexInternal(vectorReader);
}

template <typename T> ErrorCode Index<T>::UpdateIndex()
{
    // Runtimes derived from the old head state are dropped before the head index is updated.
    ResetGpuPosting();
    m_index->SetParameter("NumberOfThreads", std::to_string(m_options.m_iSSDNumberOfThreads));
    // m_index->SetParameter("MaxCheck", std::to_string(m_options.m_maxCheck));
    // m_index->SetParameter("HashTableExponent", std::to_string(m_options.m_hashExp));
    m_index->UpdateIndex();
    return ErrorCode::Success;
}

template <typename T>
ErrorCode Index<T>::RefineIndex(const std::vector<std::shared_ptr<Helper::DiskIO>> &p_indexStreams,
                                IAbortOperation *p_abort, std::vector<SizeType> *p_mapping)
{
    ResetGpuPosting();
    if (m_index == nullptr || m_versionMap.Count() == 0)
        return ErrorCode::EmptyIndex;

    while (!AllFinished())
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }

    std::lock_guard<std::mutex> lock(m_dataAddLock);
    std::unique_lock<std::shared_timed_mutex> uniquelock(m_dataDeleteLock);

    std::vector<SizeType> headOldtoNew;
    ErrorCode ret;

    if ((ret = m_index->RefineIndex(p_indexStreams, nullptr, &headOldtoNew)) != ErrorCode::Success)
        return ret;

    std::vector<SizeType> OldtoNew;
    std::vector<SizeType> NewtoOld;
    SizeType newR = m_versionMap.Count();
    if (p_mapping == nullptr) p_mapping = &OldtoNew;
    p_mapping->resize(newR);
    
    for (SizeType i = 0; i < newR; i++)
    {
        if (!m_versionMap.Deleted(i))
        {
            NewtoOld.push_back(i);
            (*p_mapping)[i] = i;
        }
        else
        {
            while (m_versionMap.Deleted(newR - 1) && newR > i)
                newR--;
            if (newR == i)
                break;
            NewtoOld.push_back(newR - 1);
            (*p_mapping)[newR - 1] = i;
            newR--;
        }
    }

    COMMON::Dataset<std::uint64_t> new_vectorTranslateMap(m_index->GetNumSamples() - m_index->GetNumDeleted(), 1,
                                                          m_index->m_iDataBlockSize, m_index->m_iDataCapacity);
    for (int i = 0; i < m_vectorTranslateMap.R(); i++)
    {
        if (m_index->ContainSample(i))
        {
            auto oldID = *(m_vectorTranslateMap[i]);
            if (oldID == MaxSize)
            {
                // Special case: including head vectors in postings means map all IDs to MaxSize
                *(new_vectorTranslateMap[headOldtoNew[i]]) = oldID;
            }
            else if (oldID >= p_mapping->size())
            {
                SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "SPANNIndex::RefineIndex: Vector %d with old ID %llu cannot be mapped! p_mapping size: %llu.\n", i, oldID, p_mapping->size());
            }
            else {
                if (m_versionMap.Deleted(oldID))
                {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "SPANNIndex::RefineIndex: Vector %d with old ID %llu is deleted in disk index, but still in head index!\n", i, oldID);
                }
                *(new_vectorTranslateMap[headOldtoNew[i]]) = (*p_mapping)[oldID];
            }
        }
    }
    new_vectorTranslateMap.Save(p_indexStreams[m_index->GetIndexFiles()->size()]);

    COMMON::VersionLabel new_versionMap;
    new_versionMap.Initialize(newR, m_index->m_iDataBlockSize, m_index->m_iDataCapacity);
    for (SizeType i = 0; i < newR; i++)
        new_versionMap.SetVersion(i, m_versionMap.GetVersion(NewtoOld[i]));
    new_versionMap.Save(m_options.m_indexDirectory + FolderSep + m_options.m_deleteIDFile);

    if (nullptr != m_pMetadata)
    {
        if (p_indexStreams.size() < GetIndexFiles()->size() + 2)
            return ErrorCode::LackOfInputs;
        if ((ret = m_pMetadata->RefineMetadata(NewtoOld, p_indexStreams[GetIndexFiles()->size()],
                                               p_indexStreams[GetIndexFiles()->size() + 1])) != ErrorCode::Success)
            return ret;
    }
    for (int i = 0; i < p_indexStreams.size(); i++)
    {
        p_indexStreams[i]->ShutDown();
    }

    if ((ret = m_extraSearcher->RefineIndex(m_index, false, &headOldtoNew, p_mapping)) != ErrorCode::Success)
        return ret;

    return ret;
}

template <typename T> ErrorCode Index<T>::SetParameter(const char *p_param, const char *p_value, const char *p_section)
{
    // A parameter change invalidates runtimes built from the previous options.
    ResetGpuPosting();
    if (SPTAG::Helper::StrUtils::StrEqualIgnoreCase(p_section, "BuildHead") &&
        !SPTAG::Helper::StrUtils::StrEqualIgnoreCase(p_param, "isExecute"))
    {
        if (m_index != nullptr)
            return m_index->SetParameter(p_param, p_value);
        else
            m_headParameters[p_param] = p_value;
    }
    else
    {
        m_options.SetParameter(p_section, p_param, p_value);
    }
    if (SPTAG::Helper::StrUtils::StrEqualIgnoreCase(p_param, "DistCalcMethod"))
    {
        if (m_pQuantizer)
        {
            m_fComputeDistance = m_pQuantizer->DistanceCalcSelector<T>(m_options.m_distCalcMethod);
            m_iBaseSquare = (m_options.m_distCalcMethod == DistCalcMethod::Cosine)
                                ? m_pQuantizer->GetBase() * m_pQuantizer->GetBase()
                                : 1;
        }
        else
        {
            m_fComputeDistance = COMMON::DistanceCalcSelector<T>(m_options.m_distCalcMethod);
            m_iBaseSquare = (m_options.m_distCalcMethod == DistCalcMethod::Cosine)
                                ? COMMON::Utils::GetBase<T>() * COMMON::Utils::GetBase<T>()
                                : 1;
        }
    }
    return ErrorCode::Success;
}

template <typename T> std::string Index<T>::GetParameter(const char *p_param, const char *p_section) const
{
    if (SPTAG::Helper::StrUtils::StrEqualIgnoreCase(p_section, "BuildHead") &&
        !SPTAG::Helper::StrUtils::StrEqualIgnoreCase(p_param, "isExecute"))
    {
        if (m_index != nullptr)
            return m_index->GetParameter(p_param);
        else
        {
            auto iter = m_headParameters.find(p_param);
            if (iter != m_headParameters.end())
                return iter->second;
            return "Undefined!";
        }
    }
    else
    {
        return m_options.GetParameter(p_section, p_param);
    }
}

// Add insert entry to persistent buffer
template <typename T>
ErrorCode Index<T>::AddIndex(const void *p_data, SizeType p_vectorNum, DimensionType p_dimension,
                             std::shared_ptr<MetadataSet> p_metadataSet, bool p_withMetaIndex, bool p_normalized)
{
    if ((m_options.m_storage == Storage::STATIC) || m_extraSearcher == nullptr)
    {
        SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Only Support KV Extra Update\n");
        return ErrorCode::Fail;
    }

    if (p_data == nullptr || p_vectorNum == 0 || p_dimension == 0)
        return ErrorCode::EmptyData;
    if (p_dimension != GetFeatureDim())
        return ErrorCode::DimensionSizeMismatch;

    SizeType begin, end;
    {
        std::lock_guard<std::mutex> lock(m_dataAddLock);

        begin = m_versionMap.GetVectorNum();
        end = begin + p_vectorNum;

        if (begin == 0)
        {
            return ErrorCode::EmptyIndex;
        }

        if (m_versionMap.AddBatch(p_vectorNum) != ErrorCode::Success)
        {
            SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "MemoryOverFlow: VID: %d, Map Size:%d\n", begin,
                         m_versionMap.BufferSize());
            return ErrorCode::MemoryOverFlow;
        }

        if (m_pMetadata != nullptr)
        {
            if (p_metadataSet != nullptr)
            {
                m_pMetadata->AddBatch(*p_metadataSet);
                if (HasMetaMapping())
                {
                    for (SizeType i = begin; i < end; i++)
                    {
                        ByteArray meta = m_pMetadata->GetMetadata(i);
                        std::string metastr((char *)meta.Data(), meta.Length());
                        UpdateMetaMapping(metastr, i);
                    }
                }
            }
            else
            {
                for (SizeType i = begin; i < end; i++)
                    m_pMetadata->Add(ByteArray::c_empty);
            }
        }
    }

    std::shared_ptr<VectorSet> vectorSet;
    if (m_options.m_distCalcMethod == DistCalcMethod::Cosine && !p_normalized)
    {
        ByteArray arr = ByteArray::Alloc(sizeof(T) * p_vectorNum * p_dimension);
        memcpy(arr.Data(), p_data, sizeof(T) * p_vectorNum * p_dimension);
        vectorSet.reset(new BasicVectorSet(arr, GetEnumValueType<T>(), p_dimension, p_vectorNum));
        int base = COMMON::Utils::GetBase<T>();
        for (SizeType i = 0; i < p_vectorNum; i++)
        {
            COMMON::Utils::Normalize((T *)(vectorSet->GetVector(i)), p_dimension, base);
        }
    }
    else
    {
        vectorSet.reset(
            new BasicVectorSet(ByteArray((std::uint8_t *)p_data, sizeof(T) * p_vectorNum * p_dimension, false),
                               GetEnumValueType<T>(), p_dimension, p_vectorNum));
    }

    auto workSpace = m_workSpaceFactory->GetWorkSpace();
    if (!workSpace)
    {
        workSpace.reset(new ExtraWorkSpace());
        m_extraSearcher->InitWorkSpace(workSpace.get(), false);
    }
    else
    {
        m_extraSearcher->InitWorkSpace(workSpace.get(), true);
    }
    workSpace->m_deduper.clear();
    workSpace->m_postingIDs.clear();
    return m_extraSearcher->AddIndex(workSpace.get(), vectorSet, m_index, begin);
}

template <typename T>
ErrorCode Index<T>::Check()
{
    std::atomic<ErrorCode> ret = ErrorCode::Success;
    while (!AllFinished())
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    //if ((ret = m_index->Check()) != ErrorCode::Success)
    //    return ret;

    std::vector<std::thread> mythreads;
    mythreads.reserve(m_options.m_iSSDNumberOfThreads);
    std::atomic_size_t sent(0);
    std::vector<std::uint8_t> checked(m_extraSearcher->GetNumBlocks(), false);
    for (int tid = 0; tid < m_options.m_iSSDNumberOfThreads; tid++)
    {
        mythreads.emplace_back([&, tid]() {
            auto workSpace = m_workSpaceFactory->GetWorkSpace();
            if (!workSpace)
            {
                workSpace.reset(new ExtraWorkSpace());
                m_extraSearcher->InitWorkSpace(workSpace.get(), false);
            }
            else
            {
                m_extraSearcher->InitWorkSpace(workSpace.get(), true);
            }
            size_t i = 0;
            while (true)
            {
                i = sent.fetch_add(1);
                if (i < m_index->GetNumSamples())
                {
                    if (m_index->ContainSample(i))
                    {
                        if (m_extraSearcher->CheckPosting(i, &checked, workSpace.get()) != ErrorCode::Success)
                        {
                            ret = ErrorCode::Fail;
                            return;
                        }

                        auto translatedID = *(m_vectorTranslateMap[i]);
                        if (translatedID >= m_versionMap.Count() && translatedID != MaxSize)
                        {
                            ret = ErrorCode::Fail;
                            return;
                        }
                    }
                }
                else
                {
                    return;
                }
            }
            m_workSpaceFactory->ReturnWorkSpace(std::move(workSpace));
        });
    }
    for (auto &t : mythreads)
    {
        t.join();
    }
    mythreads.clear();
    return ret.load();
}

template <typename T> ErrorCode Index<T>::DeleteIndex(const SizeType &p_id)
{
    std::shared_lock<std::shared_timed_mutex> sharedlock(m_dataDeleteLock);
    // if (m_versionMap.Delete(p_id)) return ErrorCode::Success;
    // return ErrorCode::VectorNotFound;
    return m_extraSearcher->DeleteIndex(p_id);
}

template <typename T> ErrorCode Index<T>::DeleteIndex(const void *p_vectors, SizeType p_vectorNum)
{
    // TODO: Support batch delete
    DimensionType p_dimension = GetFeatureDim();
    std::shared_ptr<VectorSet> vectorSet;
    if (m_options.m_distCalcMethod == DistCalcMethod::Cosine)
    {
        ByteArray arr = ByteArray::Alloc(sizeof(T) * p_vectorNum * p_dimension);
        memcpy(arr.Data(), p_vectors, sizeof(T) * p_vectorNum * p_dimension);
        vectorSet.reset(new BasicVectorSet(arr, GetEnumValueType<T>(), p_dimension, p_vectorNum));
        int base = COMMON::Utils::GetBase<T>();
        for (SizeType i = 0; i < p_vectorNum; i++)
        {
            COMMON::Utils::Normalize((T *)(vectorSet->GetVector(i)), p_dimension, base);
        }
    }
    else
    {
        vectorSet.reset(new BasicVectorSet(ByteArray((std::uint8_t *)p_vectors, sizeof(T) * p_vectorNum * p_dimension, false),
                                           GetEnumValueType<T>(), p_dimension, p_vectorNum));
    }

    auto workSpace = m_workSpaceFactory->GetWorkSpace();
    if (!workSpace)
    {
        workSpace.reset(new ExtraWorkSpace());
        m_extraSearcher->InitWorkSpace(workSpace.get(), false);
    }
    else
    {
        m_extraSearcher->InitWorkSpace(workSpace.get(), true);
    }
    workSpace->m_deduper.clear();
    workSpace->m_postingIDs.clear();

    SizeType p_id = m_extraSearcher->SearchVector(workSpace.get(), vectorSet, m_index);
    if (p_id == -1)
        return ErrorCode::VectorNotFound;
    return DeleteIndex(p_id);
}
} // namespace SPANN
} // namespace SPTAG

#define DefineVectorValueType(Name, Type) template class SPTAG::SPANN::Index<Type>;

#include "inc/Core/DefinitionList.h"
#undef DefineVectorValueType
