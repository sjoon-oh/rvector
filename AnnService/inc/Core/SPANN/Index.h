// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#ifndef _SPTAG_SPANN_INDEX_H_
#define _SPTAG_SPANN_INDEX_H_

#include <iosfwd>
#include "inc/Core/Common.h"
#include "inc/Core/VectorIndex.h"

#include "inc/Core/Common/CommonUtils.h"
#include "inc/Core/Common/DistanceUtils.h"
#include "inc/Core/Common/SIMDUtils.h"
#include "inc/Core/Common/QueryResultSet.h"
#include "inc/Core/Common/BKTree.h"
#include "inc/Core/Common/WorkSpacePool.h"
#include "inc/Core/Common/FineGrainedLock.h"
#include "inc/Core/Common/VersionLabel.h"
#include "inc/Core/Common/PostingSizeRecord.h"

#include "inc/Core/Common/LabelSet.h"
#include "inc/Helper/SimpleIniReader.h"
#include "inc/Helper/StringConvert.h"
#include "inc/Helper/ThreadPool.h"
#include "inc/Helper/ConcurrentSet.h"
#include "inc/Helper/VectorSetReader.h"
#include "inc/Core/Common/IQuantizer.h"

#include "IExtraSearcher.h"
#include "Options.h"
#include "inc/Core/RVector/Posting/NativeSearch.h"
#include "inc/Core/RVector/HeadMatrix/HeadMatrixRouterOwner.h"

#include <functional>
#include <atomic>
#include <shared_mutex>

namespace SPTAG
{

    namespace Helper
    {
        class IniReader;
    }


    // RVector types that Index holds or passes between the steps of InitializeQueryCacheRuntime
    // (they live in namespace RVECTOR, under Core/RVector).
    namespace RVECTOR
    {
        // The runtime owner held by Index (the GPU query cache).
        class RVectorRuntime;

        // The posting source (see Posting/PostingSource.h), the builder inputs and PQ selection
        // plan (see Core/RuntimeConfigBuilder.h) and the runtime configuration
        // (Core/Runtime.h).
        class IPostingSource;
        struct RuntimeBuildInputs;
        struct PqSelectionPlan;
        struct RVectorRuntimeConfig;

        // PQ side files, see PqSide/PqSideIndex.h.
        namespace PqSide
        {
            class PqSideIndex;
        }

        // QueryCache snapshot reports and index identity, see Core/Snapshot/QueryCacheSnapshot.h.
        struct QueryCacheSnapshotSaveReport;
        struct QueryCacheSnapshotLoadReport;
        struct QueryCacheIndexIdentity;
    }

    namespace SPANN
    {
        template<typename T>
        class SPANNResultIterator;

        // SPANN index: an in-memory head index (m_index) over posting lists stored by an extra searcher.
        // This fork adds the GPU query-cache runtime (created lazily and owned here as a mutable member,
        // routed by the GPU head matrix router), whose CPU workers run the resumable native search.
        template<typename T>
        class Index : public VectorIndex
        {
        private:
            // Head index over the selected head vectors; m_vectorTranslateMap maps a head id to the global
            // vector id (see GetGlobalVID). m_extraSearcher reads the posting lists.
            std::shared_ptr<VectorIndex> m_index;
            COMMON::Dataset<std::uint64_t> m_vectorTranslateMap;
            std::unordered_map<std::string, std::string> m_headParameters;

            COMMON::VersionLabel m_versionMap;
            std::shared_ptr<IExtraSearcher> m_extraSearcher;
            std::unique_ptr<SPTAG::COMMON::IWorkSpaceFactory<ExtraWorkSpace>> m_workSpaceFactory;

            Options m_options;

            // PQ side files (PqSideDirectory), loaded and checked by LoadIndexData; null when the option
            // is empty. The side index never changes, but a QueryCache start that copied it to
            // the GPU releases this host copy (the serving path reads only the GPU copy), and
            // the next start after ResetGpuPosting loads the files again. Written only under
            // m_gpuPostingInitMutex once an index is loaded.
            mutable std::shared_ptr<const RVECTOR::PqSide::PqSideIndex> m_pqSide;
            // Diagnostics text of the loaded side files (PqSideIndex::Diagnostics), saved by
            // LoadPqSide so that GetDiagnostics prints the same keys after the host copy is
            // released. Read and written with std::atomic_load/std::atomic_store; null without
            // side files.
            mutable std::shared_ptr<const std::string> m_pqSideDiagnostics;
            // Initialization/reset are control-plane operations. Searches acquire
            // the shared runtime atomically and retain it through their futures.
            mutable std::mutex m_gpuPostingInitMutex;
            mutable std::shared_ptr<RVECTOR::RVectorRuntime> m_queryCacheRuntime;
            // A failed QueryCache start, remembered until the settings change. The catch of
            // InitializeQueryCacheRuntime sets both members while it still holds
            // m_gpuPostingInitMutex; ResetGpuPosting (which SetParameter, the loads, builds and
            // UpdateIndex run first) clears them under the same mutex. While the flag is set,
            // the start is not retried: InitializeQueryCacheRuntime returns Fail at once,
            // searches use the native SPFresh path and GetDiagnostics reports the reason.
            // The flag is atomic because the lock-free fast path of every search tests it; the
            // reason is read and written only under m_gpuPostingInitMutex.
            mutable std::atomic<bool> m_queryCacheStartFailed{false};
            mutable std::string m_queryCacheStartFailure;

            // Counters of the resumable CPU searches run by the QueryCache CPU workers.
            mutable std::shared_ptr<RVECTOR::CpuSearchPipelineStats> m_cpuPipelineStats =
                std::make_shared<RVECTOR::CpuSearchPipelineStats>();

            // GPU head matrix router of the QueryCache with its host layout, see
            // HeadMatrix/HeadMatrixRouterOwner.h. The router is created lazily when the
            // QueryCache runtime starts and dropped by every ResetGpuPosting; the layout stays
            // cached. The owner reads m_options (declared above) at every call. Lock order:
            // m_gpuPostingInitMutex, then the owner's router mutex.
            mutable RVECTOR::HeadMatrixRouterOwner m_headMatrixRouterOwner{m_options,
                                                                            GetEnumValueType<T>()};

            // Distance function for the element type; m_iBaseSquare is base^2 for cosine (1 for L2) and is
            // used by AccurateDistance.
            std::function<float(const T*, const T*, DimensionType)> m_fComputeDistance;
            int m_iBaseSquare;

            // m_dataAddLock serializes allocation of new vector ids; m_checkPointLock is held exclusively
            // by Checkpoint() and shared by updates; m_dataDeleteLock is taken exclusively together with
            // m_dataAddLock while the index is refined.
            std::mutex m_dataAddLock;
            std::shared_timed_mutex m_dataDeleteLock;
            std::shared_timed_mutex m_checkPointLock;

 

        public:
            Index()
            {
                m_workSpaceFactory = std::make_unique<SPTAG::COMMON::ThreadLocalWorkSpaceFactory<ExtraWorkSpace>>();
                //m_workSpaceFactory = std::make_unique<SPTAG::COMMON::SharedPoolWorkSpaceFactory<ExtraWorkSpace>>();
                m_fComputeDistance = std::function<float(const T*, const T*, DimensionType)>(COMMON::DistanceCalcSelector<T>(m_options.m_distCalcMethod));
                m_iBaseSquare = (m_options.m_distCalcMethod == DistCalcMethod::Cosine) ? COMMON::Utils::GetBase<T>() * COMMON::Utils::GetBase<T>() : 1;
            }

            ~Index()
            {
                ResetGpuPosting();
            }

            inline std::shared_ptr<VectorIndex> GetMemoryIndex() { return m_index; }
            inline std::shared_ptr<IExtraSearcher> GetDiskIndex() { return m_extraSearcher; }
            inline Options* GetOptions() { return &m_options; }

            inline SizeType GetNumSamples() const { return m_versionMap.Count(); }
            inline DimensionType GetFeatureDim() const { return m_index->GetFeatureDim(); }
            inline SizeType GetValueSize() const { return m_options.m_dim * sizeof(T); }

            inline int GetCurrMaxCheck() const { return m_options.m_maxCheck; }
            inline int GetNumThreads() const { return m_options.m_iSSDNumberOfThreads; }
            inline DistCalcMethod GetDistCalcMethod() const { return m_options.m_distCalcMethod; }
            inline IndexAlgoType GetIndexAlgoType() const { return IndexAlgoType::SPANN; }
            inline VectorValueType GetVectorValueType() const { return GetEnumValueType<T>(); }

            void SetQuantizer(std::shared_ptr<SPTAG::COMMON::IQuantizer> quantizer);

            inline float AccurateDistance(const void* pX, const void* pY) const { 
                if (m_options.m_distCalcMethod == DistCalcMethod::L2) return m_fComputeDistance((const T*)pX, (const T*)pY, m_options.m_dim);

                float xy = m_iBaseSquare - m_fComputeDistance((const T*)pX, (const T*)pY, m_options.m_dim);
                float xx = m_iBaseSquare - m_fComputeDistance((const T*)pX, (const T*)pX, m_options.m_dim);
                float yy = m_iBaseSquare - m_fComputeDistance((const T*)pY, (const T*)pY, m_options.m_dim);
                return 1.0f - xy / (sqrt(xx) * sqrt(yy));
            }
            inline float ComputeDistance(const void* pX, const void* pY) const { return m_fComputeDistance((const T*)pX, (const T*)pY, m_options.m_dim); }
            inline float GetDistance(const void* target, const SizeType idx) const {
                SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "GetDistance NOT SUPPORT FOR SPANN");
                return -1;
            }
            inline bool ContainSample(const SizeType idx) const { return idx >= 0 && idx < m_versionMap.Count() && !m_versionMap.Deleted(idx); }

            std::shared_ptr<std::vector<std::uint64_t>> BufferSize() const
            {
                std::shared_ptr<std::vector<std::uint64_t>> buffersize(new std::vector<std::uint64_t>);
                auto headIndexBufferSize = m_index->BufferSize();
                buffersize->insert(buffersize->end(), headIndexBufferSize->begin(), headIndexBufferSize->end());
                buffersize->push_back(sizeof(long long) * m_index->GetNumSamples());
                return std::move(buffersize);
            }

            std::shared_ptr<std::vector<std::string>> GetIndexFiles() const
            {
                std::shared_ptr<std::vector<std::string>> files(new std::vector<std::string>);
                auto headfiles = m_index->GetIndexFiles();
                for (auto file : *headfiles) {
                    files->push_back(m_options.m_headIndexFolder + FolderSep + file);
                }
                files->push_back(m_options.m_headIDFile);
                return std::move(files);
            }

            ErrorCode SaveConfig(std::shared_ptr<Helper::DiskIO> p_configout);
            ErrorCode SaveIndexData(const std::vector<std::shared_ptr<Helper::DiskIO>>& p_indexStreams);

            ErrorCode LoadConfig(Helper::IniReader& p_reader);
            ErrorCode LoadIndexData(const std::vector<std::shared_ptr<Helper::DiskIO>>& p_indexStreams);
            ErrorCode LoadIndexDataFromMemory(const std::vector<ByteArray>& p_indexBlobs);

            ErrorCode BuildIndex(const void* p_data, SizeType p_vectorNum, DimensionType p_dimension, bool p_normalized = false, bool p_shareOwnership = false);
            ErrorCode BuildIndex(bool p_normalized = false);
            ErrorCode SearchIndex(QueryResult &p_query, bool p_searchDeleted = false) const;

            // Creates the QueryCache runtime when GPU posting is enabled; returns Fail when the
            // start fails, also for a failed start that is remembered (searches meanwhile use the
            // native path). ResetGpuPosting releases the runtime and forgets a failed start.
            ErrorCode InitializeGpuPosting() const;
            void ResetGpuPosting() const;
            
            // Diagnostics of the index as "key=value" text in labeled lines, one per component.
            // First a "summary:" line that repeats the summary-level keys of the other lines
            // (Core/Observation/DiagnosticsSummary.h). Then the QueryCache part: the
            // runtime's lines when a runtime exists ("runtime:", "evaluator:", "service:",
            // "control:" and "observation:"), otherwise a "runtime:" line with
            // gpu_posting=disabled, followed by query_cache_state=failed and
            // query_cache_failure=<reason token> after a failed start. Last the "cpu_pipeline:"
            // line and the "index:" line, which are always present: FILEIO storage, PQ side files,
            // head matrix router counters. Apart from the summary line every key appears once.
            std::string GetDiagnostics() const;
            // Quiescent diagnostic endpoint: stops admission and drains before writing.
            ErrorCode StopGpuPostingAndDumpTrace(std::ostream &output) const;

            // QueryCache snapshot (Core/RVector/Core/Snapshot/QueryCacheSnapshot.h). All three need
            // the started QueryCache runtime (InitializeGpuPosting) and fail without it.
            // `prefillProvenance` holds the caller's "key=value" lines that say how the cache was
            // filled (prefill set, stream, steps); they are part of the fingerprint.

            // The fingerprint a snapshot of this index and runtime must match: `text` gets its
            // lines, `hex` their 16-digit FNV-1a 64 (used to name snapshot files).
            ErrorCode QueryCacheSnapshotFingerprint(const std::string &prefillProvenance,
                                                    std::string &text, std::string &hex) const;
            // Saves the settled cache to `path`, waiting up to `maxWaitSeconds` for the Control
            // worker to finish its pending work. `notes` ("key=value" lines) are recorded only.
            ErrorCode SaveQueryCacheSnapshot(const std::string &path,
                                             const std::string &prefillProvenance,
                                             const std::string &notes, double maxWaitSeconds,
                                             RVECTOR::QueryCacheSnapshotSaveReport &report) const;
            // Loads `path` into the empty cache. Success only when every row came back; the
            // report says whether the file was refused (nothing changed, the caller prefills)
            // or the restore was incomplete, and which non-identity fingerprint lines differ.
            // `strict` requires every fingerprint line to match.
            ErrorCode LoadQueryCacheSnapshot(const std::string &path,
                                             const std::string &prefillProvenance,
                                             RVECTOR::QueryCacheSnapshotLoadReport &report,
                                             bool strict = false) const;
            // Batch head search through the native head index; `output` is resized to count * results.
            ErrorCode SearchNativeHeadBatch(const void *queries, SizeType count, int results,
                                            std::vector<BasicResult> &output) const;

            // Batch search of `count` queries; `output` holds `results` entries per query. Dispatches
            // to the QueryCache runtime (EnableGpuPosting) or to the native head and SSD posting
            // search (also when the QueryCache start failed).
            // The caller states the element type and dimension of one query row; a mismatch with the
            // index's value type and dimension returns DimensionSizeMismatch.
            ErrorCode SearchIndexBatch(const void *queries, VectorValueType valueType, DimensionType dimension, SizeType count,
                                       int results, std::vector<BasicResult> &output) const;

            std::shared_ptr<ResultIterator> GetIterator(const void* p_target, bool p_searchDeleted = false, std::function<bool(const ByteArray&)> p_filterFunc = nullptr, int p_maxCheck = 0) const;
            ErrorCode SearchIndexIterativeNext(QueryResult& p_results, COMMON::WorkSpace* workSpace, int batch, int& resultCount, bool p_isFirst, bool p_searchDeleted = false) const;
            ErrorCode SearchIndexIterativeEnd(std::unique_ptr<COMMON::WorkSpace> workSpace) const;
            ErrorCode SearchIndexIterativeEnd(std::unique_ptr<SPANN::ExtraWorkSpace> extraWorkspace) const;
            bool SearchIndexIterativeFromNeareast(QueryResult& p_query, COMMON::WorkSpace* p_space, bool p_isFirst, bool p_searchDeleted = false) const;
            std::unique_ptr<COMMON::WorkSpace> RentWorkSpace(int batch, std::function<bool(const ByteArray&)> p_filterFunc = nullptr, int p_maxCheck = 0) const;
            ErrorCode SearchIndexIterative(QueryResult& p_headQuery, QueryResult& p_query, COMMON::WorkSpace* p_indexWorkspace, ExtraWorkSpace* p_extraWorkspace, int p_batch, int& resultCount, bool first) const;

            ErrorCode SearchIndexWithFilter(QueryResult& p_query, std::function<bool(const ByteArray&)> filterFunc, int maxCheck = 0, bool p_searchDeleted = false) const;

            // Builds the callback that lets the query cache run the original (native) SPANN posting search
            // for missed rows as a resumable task; the callback owns its search context (see
            // Posting/NativeSearch.h).
            RVECTOR::NativeAsyncContinuation CreateNativeAsyncContinuation() const;

            ErrorCode SearchDiskIndex(QueryResult& p_query, SearchStats* p_stats = nullptr) const;
            ErrorCode SearchDiskIndexIterative(QueryResult& p_headQuery, QueryResult& p_query, ExtraWorkSpace* extraWorkspace) const;
            ErrorCode DebugSearchDiskIndex(QueryResult& p_query, int p_subInternalResultNum, int p_internalResultNum,
                SearchStats* p_stats = nullptr, std::set<int>* truth = nullptr, std::map<int, std::set<int>>* found = nullptr) const;
            ErrorCode UpdateIndex();

            ErrorCode SetParameter(const char* p_param, const char* p_value, const char* p_section = nullptr);
            std::string GetParameter(const char* p_param, const char* p_section = nullptr) const;

            inline const void* GetSample(const SizeType idx) const { return nullptr; }
            inline SizeType GetNumDeleted() const { return m_versionMap.GetDeleteCount(); }
            inline bool NeedRefine() const
            {
                return m_versionMap.GetDeleteCount() > (size_t)(GetNumSamples() * m_options.m_fDeletePercentageForRefine);
            }
            ErrorCode RefineSearchIndex(QueryResult &p_query, bool p_searchDeleted = false) const { return ErrorCode::Undefined; }
            ErrorCode SearchTree(QueryResult& p_query) const { return ErrorCode::Undefined; }
            ErrorCode AddIndex(const void* p_data, SizeType p_vectorNum, DimensionType p_dimension, std::shared_ptr<MetadataSet> p_metadataSet, bool p_withMetaIndex = false, bool p_normalized = false);
            ErrorCode DeleteIndex(const SizeType& p_id);

            ErrorCode DeleteIndex(const void* p_vectors, SizeType p_vectorNum);
            ErrorCode RefineIndex(const std::vector<std::shared_ptr<Helper::DiskIO>> &p_indexStreams,
                                  IAbortOperation *p_abort, std::vector<SizeType> *p_mapping);
            ErrorCode RefineIndex(std::shared_ptr<VectorIndex>& p_newIndex) { return ErrorCode::Undefined; }

            ErrorCode Check() override;

            ErrorCode SetWorkSpaceFactory(std::unique_ptr<SPTAG::COMMON::IWorkSpaceFactory<SPTAG::COMMON::IWorkSpace>> up_workSpaceFactory)
            {
                SPTAG::COMMON::IWorkSpaceFactory<SPTAG::COMMON::IWorkSpace>* raw_generic_ptr = up_workSpaceFactory.release();
                if (!raw_generic_ptr) return ErrorCode::Fail;


                SPTAG::COMMON::IWorkSpaceFactory<ExtraWorkSpace>* raw_specialized_ptr = dynamic_cast<SPTAG::COMMON::IWorkSpaceFactory<ExtraWorkSpace>*>(raw_generic_ptr);
                if (!raw_specialized_ptr)
                {
                    // If it is of type SPTAG::COMMON::WorkSpace, we should pass on to child index
                    if (!m_index) 
                    {
                        delete raw_generic_ptr;
                        return ErrorCode::Fail;
                    }
                    else
                    {
                        return m_index->SetWorkSpaceFactory(std::unique_ptr<SPTAG::COMMON::IWorkSpaceFactory<SPTAG::COMMON::IWorkSpace>>(raw_generic_ptr));
                    }
                    
                }
                else
                {
                    m_workSpaceFactory = std::unique_ptr<SPTAG::COMMON::IWorkSpaceFactory<ExtraWorkSpace>>(raw_specialized_ptr);
                    return ErrorCode::Success;
                }
            }

            SizeType GetGlobalVID(SizeType vid)
            {
                return static_cast<SizeType>(*(m_vectorTranslateMap[vid]));
            }

            ErrorCode GetPostingDebug(SizeType vid, std::vector<SizeType>& VIDs, std::shared_ptr<VectorSet>& vecs);

        private:
            // Creates the QueryCache runtime on first use (InitializeGpuPosting and the search entry points
            // call it); Success without a runtime when the QueryCache is off or unsupported;
            // Fail when the start fails or a failed start is remembered (m_queryCacheStartFailed).
            ErrorCode InitializeQueryCacheRuntime() const;

            // Steps of InitializeQueryCacheRuntime, in the order it calls them, all under
            // m_gpuPostingInitMutex; each throws on failure. The host-only steps come first; the
            // device pieces (head router, PQ arena, then the runtime) only after every check of
            // the options and of the configuration built from them. The conductor publishes the
            // runtime once no step can throw any more.
            void CheckQueryCacheEligibility() const;
            std::shared_ptr<RVECTOR::IPostingSource> CreateQueryCachePostingSource() const;
            RVECTOR::RuntimeBuildInputs CollectQueryCacheBuildInputs(
                const RVECTOR::IPostingSource &source) const;
            void AttachQueryCacheHostCallbacks(RVECTOR::RVectorRuntimeConfig &config) const;
            void AttachQueryCacheNativeContinuation(RVECTOR::RVectorRuntimeConfig &config) const;
            // The index identity a QueryCache snapshot records (value type, sizes, FILEIO files
            // and PQ side files of this index).
            RVECTOR::QueryCacheIndexIdentity QueryCacheSnapshotIdentity() const;
            void AttachQueryCacheHeadRouter(RVECTOR::RVectorRuntimeConfig &config) const;
            void AttachQueryCachePqArena(RVECTOR::RVectorRuntimeConfig &config,
                                         const RVECTOR::PqSelectionPlan &plan) const;
            void PlanQueryCacheGpuMemory(const RVECTOR::RVectorOptions &options,
                                         const RVECTOR::RuntimeBuildInputs &inputs,
                                         const RVECTOR::PqSelectionPlan &pqPlan,
                                         RVECTOR::RVectorRuntimeConfig &config) const;

            // Text of the "index:" line of GetDiagnostics() (without its label); the CPU pipeline
            // counters have their own "cpu_pipeline:" line.
            std::string FormatIndexDiagnostics() const;

            ErrorCode RouteHead(QueryResult &query) const;
            ErrorCode SearchWithHeads(QueryResult &query, COMMON::QueryResultSet<T> &heads) const;
            bool CheckHeadIndexType();

            // Checks the shape a caller states for its queries (see the shape-checked SearchIndexBatch).
            ErrorCode CheckQueryShape(VectorValueType valueType, DimensionType dimension) const;

            // The batch implementation; the public entry point checks the query shape first.
            ErrorCode SearchIndexBatchImpl(const void *queries, SizeType count, int results,
                                           std::vector<BasicResult> &output) const;

            // Called by LoadIndexData/LoadIndexDataFromMemory after the posting store has loaded, when
            // PqSideDirectory is set: loads the PQ side files into m_pqSide after checking that they were
            // made from this index (FILEIO storage, raw postings, counts and digest). Fails the load
            // otherwise, with the reason in the log. Also called by a QueryCache start that finds
            // the host copy released by an earlier start (const: it only sets the two mutable PQ
            // members).
            ErrorCode LoadPqSide() const;

            void SelectHeadAdjustOptions(int p_vectorCount);
            int SelectHeadDynamicallyInternal(const std::shared_ptr<COMMON::BKTree> p_tree, int p_nodeID, const Options& p_opts, std::vector<int>& p_selected);
            void SelectHeadDynamically(const std::shared_ptr<COMMON::BKTree> p_tree, int p_vectorCount, std::vector<int>& p_selected);

            template <typename InternalDataType>
            bool SelectHeadInternal(std::shared_ptr<Helper::VectorSetReader>& p_reader);

            ErrorCode BuildIndexInternal(std::shared_ptr<Helper::VectorSetReader>& p_reader);

        public:
            bool AllFinished() { if (m_options.m_storage != Storage::STATIC) return m_extraSearcher->AllFinished(); return true; }

            void GetDBStat() { 
                if (m_options.m_storage != Storage::STATIC) m_extraSearcher->GetDBStats();
                SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Current Vector Num: %d, Deleted: %d .\n", GetNumSamples(), GetNumDeleted());
            }

            void GetIndexStat(int finishedInsert, bool cost, bool reset) { if (m_options.m_storage != Storage::STATIC) m_extraSearcher->GetIndexStats(finishedInsert, cost, reset); }
            
            void ForceCompaction() { if (m_options.m_storage == Storage::ROCKSDBIO) m_extraSearcher->ForceCompaction(); }

            void StopMerge() { m_options.m_inPlace = true; }

            void OpenMerge() { m_options.m_inPlace = false; }

            void ForceGC() { 
                auto workSpace = m_workSpaceFactory->GetWorkSpace();
                if (!workSpace) {
                    workSpace.reset(new ExtraWorkSpace());
                    m_extraSearcher->InitWorkSpace(workSpace.get(), false);
                }
                else {
                    m_extraSearcher->InitWorkSpace(workSpace.get(), true);
                }
                workSpace->m_deduper.clear();
                workSpace->m_postingIDs.clear();
                m_extraSearcher->ForceGC(workSpace.get(), m_index.get()); 
            }
            
            ErrorCode Checkpoint() {
                /** Lock & wait until all jobs done **/
                while (!AllFinished())
                {
                    std::this_thread::sleep_for(std::chrono::milliseconds(20));
                }

                /** Lock **/
                if (m_options.m_persistentBufferPath == "") return ErrorCode::FailedCreateFile;
                SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Locking Index\n");
                std::unique_lock<std::shared_timed_mutex> lock(m_checkPointLock);

                // Flush block pool states & block mapping states
                SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Saving storage states\n");
                ErrorCode ret;
                if ((ret = m_extraSearcher->Checkpoint(m_options.m_persistentBufferPath)) != ErrorCode::Success)
                    return ret;

                /** Flush the checkpoint file: SPTAG states, block pool states, block mapping states **/
                std::string filename = m_options.m_persistentBufferPath + FolderSep + m_options.m_headIndexFolder;
                // Flush SPTAG
                SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Saving in-memory index to %s\n", filename.c_str());
                if ((ret = m_index->SaveIndex(filename)) != ErrorCode::Success)
                    return ret;
                return ErrorCode::Success;
            }

            ErrorCode AddIndexSPFresh(const void *p_data, SizeType p_vectorNum, DimensionType p_dimension, SizeType* VID) {
                if (m_options.m_storage == Storage::STATIC || m_extraSearcher == nullptr) {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Only Support KV Extra Update\n");
                    return ErrorCode::Fail;
                }

                if (p_data == nullptr || p_vectorNum == 0 || p_dimension == 0) return ErrorCode::EmptyData;
                if (p_dimension != GetFeatureDim()) return ErrorCode::DimensionSizeMismatch;

                std::shared_lock<std::shared_timed_mutex> lock(m_checkPointLock);

                SizeType begin;
                {
                    std::lock_guard<std::mutex> lock(m_dataAddLock);

                    begin = m_versionMap.GetVectorNum();

                    if (begin == 0) { return ErrorCode::EmptyIndex; }

                    if (m_versionMap.AddBatch(p_vectorNum) != ErrorCode::Success) {
                        SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "MemoryOverFlow: VID: %d, Map Size:%d\n", begin, m_versionMap.BufferSize());
                        return ErrorCode::MemoryOverFlow;
                    }
                }
                for (int i = 0; i < p_vectorNum; i++) VID[i] = begin + i;

                std::shared_ptr<VectorSet> vectorSet;
                if (m_options.m_distCalcMethod == DistCalcMethod::Cosine) {
                    ByteArray arr = ByteArray::Alloc(sizeof(T) * p_vectorNum * p_dimension);
                    memcpy(arr.Data(), p_data, sizeof(T) * p_vectorNum * p_dimension);
                    vectorSet.reset(new BasicVectorSet(arr, GetEnumValueType<T>(), p_dimension, p_vectorNum));
                    int base = COMMON::Utils::GetBase<T>();
                    for (SizeType i = 0; i < p_vectorNum; i++) {
                        COMMON::Utils::Normalize((T*)(vectorSet->GetVector(i)), p_dimension, base);
                    }
                }
                else {
                    vectorSet.reset(new BasicVectorSet(ByteArray((std::uint8_t*)p_data, sizeof(T) * p_vectorNum * p_dimension, false),
                        GetEnumValueType<T>(), p_dimension, p_vectorNum));
                }

                auto workSpace = m_workSpaceFactory->GetWorkSpace();
                if (!workSpace) {
                    workSpace.reset(new ExtraWorkSpace());
                    m_extraSearcher->InitWorkSpace(workSpace.get(), false);
                }
                else {
                    m_extraSearcher->InitWorkSpace(workSpace.get(), true);
                }
                workSpace->m_deduper.clear();
                workSpace->m_postingIDs.clear();
                return m_extraSearcher->AddIndex(workSpace.get(), vectorSet, m_index, begin);
            }
        };
    } // namespace SPANN
} // namespace SPTAG

#endif // _SPTAG_SPANN_INDEX_H_
