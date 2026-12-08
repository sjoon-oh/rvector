// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#ifndef _SPTAG_SPANN_OPTIONS_H_
#define _SPTAG_SPANN_OPTIONS_H_

#include "inc/Core/Common.h"
#include "inc/Core/RVector/Core/QueryCacheOptions.h"
#include "inc/Helper/StringConvert.h"
#include "inc/Helper/CommonHelper.h"
#include <string>
#include <thread>

namespace SPTAG {
    namespace SPANN {

        class Options
        {
        public:
            // Every member below has a matching DefineXParameter entry in
            // ParameterDefinitionList.h, which supplies its ini key and default value and documents
            // the option; the constructor, SetParameter and GetParameter are expanded from that
            // list by macro. Members named *MB are in megabytes and *MS in milliseconds; *Micros,
            // *Seconds and *Percent name their unit in full (the code converts them to bytes or
            // nanoseconds when it builds the runtime configs); *Capacity members are entry counts.
            VectorValueType m_valueType;
            DistCalcMethod m_distCalcMethod;
            IndexAlgoType m_indexAlgoType;
            DimensionType m_dim;
            std::string m_vectorPath;
            VectorFileType m_vectorType;
            SizeType m_vectorSize; //Optional on condition
            std::string m_vectorDelimiter; //Optional on condition
            bool m_mmapVectors; // memory-map the input vector file instead of loading it fully into RAM
            std::string m_queryPath;
            VectorFileType m_queryType;
            SizeType m_querySize; //Optional on condition
            std::string m_queryDelimiter; //Optional on condition
            std::string m_warmupPath;
            VectorFileType m_warmupType;
            SizeType m_warmupSize; //Optional on condition
            std::string m_warmupDelimiter; //Optional on condition
            std::string m_truthPath;
            TruthFileType m_truthType;
            bool m_generateTruth;
            std::string m_indexDirectory;
            std::string m_headIDFile;
            std::string m_headVectorFile;
            std::string m_headIndexFolder;
            std::string m_deleteIDFile;
            std::string m_ssdIndex;
            bool m_deleteHeadVectors;
            int m_ssdIndexFileNum;
            std::string m_quantizerFilePath;
            int m_datasetRowsInBlock;
            int m_datasetCapacity;

            // Section 2: for selecting head
            bool m_selectHead;
            int m_iTreeNumber;
            int m_iBKTKmeansK;
            int m_iBKTLeafSize;
            int m_iSamples;
            float m_fBalanceFactor;
            int m_iSelectHeadNumberOfThreads;
            bool m_saveBKT;
            // analyze
            bool m_analyzeOnly;
            bool m_calcStd;
            bool m_selectDynamically;
            bool m_noOutput;
            // selection factors
            int m_selectThreshold;
            int m_splitFactor;
            int m_splitThreshold;
            int m_maxRandomTryCount;
            double m_ratio;
            int m_headVectorCount;
            bool m_recursiveCheckSmallCluster;
            bool m_printSizeCount;
            std::string m_selectType;
            bool m_parallelBKTBuild;

            // Section 3: for build head
            bool m_buildHead;

            // Section 4: for build ssd and search ssd
            // QueryCache and GPU posting options of this fork (each documented at its entry in
            // ParameterDefinitionList.h), then the SSD options of SPFresh.
            // The options read when the QueryCache runtime starts (rows, selection, Demand Push,
            // PQ reads, promotion, batching, budgets, device).
            RVECTOR::RVectorOptions m_queryCache;

            // GPU head matrix router of the QueryCache (read where the router is built).
            int m_headMatrixGroupCount;
            int m_headMatrixKMeansIterations;
            std::uint64_t m_headMatrixKMeansSeed;
            std::string m_headMatrixLayoutFile;
            std::string m_headMatrixLayoutMode;
            bool m_headMatrixLayoutSave;
            bool m_enableSSD;
            bool m_buildSsdIndex;
            int m_iSSDNumberOfThreads;
            bool m_enableDeltaEncoding;
            bool m_enablePostingListRearrange;
            bool m_enableDataCompression;
            bool m_enableDictTraining;
            int m_minDictTraingBufferSize;
            int m_dictBufferCapacity;
            int m_zstdCompressLevel;

            // Building
            int m_replicaCount;
            int m_postingPageLimit;
            int m_internalResultNum;
            bool m_outputEmptyReplicaID;
            int m_batches;
            std::string m_tmpdir;
            float m_rngFactor;
            int m_samples;
            bool m_excludehead;
            int m_postingVectorLimit;
            std::string m_fullDeletedIDFile;
            Storage m_storage;
            std::string m_KVFile;
            std::string m_ssdMappingFile;
            std::string m_ssdInfoFile;
            std::string m_checksumFile;
            bool m_useDirectIO;
            bool m_preReassign;
            float m_preReassignRatio;
            bool m_enableWAL;
            bool m_disableCheckpoint;

            // GPU building
            int m_gpuSSDNumTrees;
            int m_gpuSSDLeafSize;
            int m_numGPUs;

            // Searching
            std::string m_searchResult;
            std::string m_logFile;
            int m_qpsLimit;
            int m_resultNum;
            int m_truthResultNum;
            int m_queryCountLimit;
            int m_maxCheck;
            int m_hashExp;
            float m_maxDistRatio;
            int m_ioThreads;
            int m_searchPostingPageLimit;
            int m_searchInternalResultNum;
            int m_rerank;
            bool m_recall_analysis;
            int m_debugBuildInternalResultNum;
            bool m_enableADC;
            int m_iotimeout;

            int m_searchThreadNum;

            // Calculating
            std::string m_truthFilePrefix;
            bool m_calTruth;
            bool m_calAllTruth;
            int m_searchTimes;
            int m_minInternalResultNum;
            int m_stepInternalResultNum;
            int m_maxInternalResultNum;
            bool m_onlySearchFinalBatch;

            // Updating
            bool m_disableReassign;
            bool m_searchDuringUpdate;
            int m_reassignK;
            bool m_recovery;

            // Updating(SPFresh Update Test)
            bool m_update;
            bool m_inPlace;
            bool m_outOfPlace;
            float m_latencyLimit;
            int m_step;
            int m_insertThreadNum;
            int m_endVectorNum;
            std::string m_persistentBufferPath;
            int m_appendThreadNum;
            int m_reassignThreadNum;
            int m_batch;
            std::string m_fullVectorPath;

            // Steady State Update
            std::string m_updateFilePrefix;
            std::string m_updateMappingPrefix;
            int m_days;
            int m_deleteQPS;
            int m_sampling;
            bool m_showUpdateProgress;
            int m_mergeThreshold;
            bool m_loadAllVectors;
            bool m_steadyState;
            int m_spdkBatchSize;
            bool m_stressTest;
            int m_bufferLength;
            int m_maxFileSize;
            int m_startFileSize;
            int m_growthFileSize;
            float m_growThreshold;
            float m_fDeletePercentageForRefine;
            bool m_oneClusterCutMax;
            bool m_consistencyCheck;
            bool m_checksumCheck;
            bool m_checksumInRead;
            int m_cacheSize;
            int m_cacheShards;
            // PQ side files of this fork: directory and subspace count.
            std::string m_pqSideDirectory;
            int m_pqSideSubspaces;
            // Search load option: serve the posting rows from RAM (InMemoryPostingStore).
            bool m_postingInMemory;
            // Posting data plane (KcDataMode and its kcnet settings).
            std::string m_kcDataMode;
            std::string m_kcStoreAddress;
            std::string m_kcPostingObject;
            int m_kcWorkerThreads;
            bool m_asyncMergeInSearch;
            bool m_centeringToZero;

            // Iterative
            int m_headBatch;
            int m_asyncAppendQueueSize;
            bool m_allowZeroReplica;

            Options() {
#define DefineBasicParameter(VarName, VarType, DefaultValue, RepresentStr) \
                VarName = DefaultValue; \

#include "inc/Core/SPANN/ParameterDefinitionList.h"
#undef DefineBasicParameter

#define DefineSelectHeadParameter(VarName, VarType, DefaultValue, RepresentStr) \
                VarName = DefaultValue; \

#include "inc/Core/SPANN/ParameterDefinitionList.h"
#undef DefineSelectHeadParameter

#define DefineBuildHeadParameter(VarName, VarType, DefaultValue, RepresentStr) \
                VarName = DefaultValue; \

#include "inc/Core/SPANN/ParameterDefinitionList.h"
#undef DefineBuildHeadParameter

#define DefineSSDParameter(VarName, VarType, DefaultValue, RepresentStr) \
                VarName = DefaultValue; \

#include "inc/Core/SPANN/ParameterDefinitionList.h"
#undef DefineSSDParameter
            }

            ~Options() {}

            ErrorCode SetParameter(const char* p_section, const char* p_param, const char* p_value)
            {
                if (nullptr == p_section || nullptr == p_param || nullptr == p_value) return ErrorCode::Fail;

                if (Helper::StrUtils::StrEqualIgnoreCase(p_section, "Base")) {
#define DefineBasicParameter(VarName, VarType, DefaultValue, RepresentStr) \
    if (Helper::StrUtils::StrEqualIgnoreCase(p_param, RepresentStr)) \
    { \
        SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Setting %s with value %s\n", RepresentStr, p_value); \
        VarType tmp; \
        if (Helper::Convert::ConvertStringTo<VarType>(p_value, tmp)) \
        { \
            VarName = tmp; \
        } \
    } else \

#include "inc/Core/SPANN/ParameterDefinitionList.h"
#undef DefineBasicParameter

                    ;
                }
                else if (Helper::StrUtils::StrEqualIgnoreCase(p_section, "SelectHead")) {
#define DefineSelectHeadParameter(VarName, VarType, DefaultValue, RepresentStr) \
    if (Helper::StrUtils::StrEqualIgnoreCase(p_param, RepresentStr)) \
    { \
        SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Setting %s with value %s\n", RepresentStr, p_value); \
        VarType tmp; \
        if (Helper::Convert::ConvertStringTo<VarType>(p_value, tmp)) \
        { \
            VarName = tmp; \
        } \
    } else \

#include "inc/Core/SPANN/ParameterDefinitionList.h"
#undef DefineSelectHeadParameter

                    ;
                }
                else if (Helper::StrUtils::StrEqualIgnoreCase(p_section, "BuildHead")) {
#define DefineBuildHeadParameter(VarName, VarType, DefaultValue, RepresentStr) \
    if (Helper::StrUtils::StrEqualIgnoreCase(p_param, RepresentStr)) \
    { \
        SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Setting %s with value %s\n", RepresentStr, p_value); \
        VarType tmp; \
        if (Helper::Convert::ConvertStringTo<VarType>(p_value, tmp)) \
        { \
            VarName = tmp; \
        } \
    } else \

#include "inc/Core/SPANN/ParameterDefinitionList.h"
#undef DefineBuildHeadParameter

                    ;
                }
                else if (Helper::StrUtils::StrEqualIgnoreCase(p_section, "BuildSSDIndex")) {
#define DefineSSDParameter(VarName, VarType, DefaultValue, RepresentStr) \
    if (Helper::StrUtils::StrEqualIgnoreCase(p_param, RepresentStr)) \
    { \
        SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Setting %s with value %s\n", RepresentStr, p_value); \
        VarType tmp; \
        if (Helper::Convert::ConvertStringTo<VarType>(p_value, tmp)) \
        { \
            VarName = tmp; \
        } \
    } else \

#include "inc/Core/SPANN/ParameterDefinitionList.h"
#undef DefineSSDParameter

                    if (IsRemovedSSDParameter(p_param))
                    {
                        // A removed key is still accepted like any unknown key, but with a warning,
                        // so an old ini file shows which of its settings no longer take effect.
                        SPTAGLIB_LOG(Helper::LogLevel::LL_Warning,
                                     "Parameter %s was removed and is ignored\n", p_param);
                    }
                }
                return ErrorCode::Success;
            }

            // True for a key of the BuildSSDIndex section that this fork removed.
            static bool IsRemovedSSDParameter(const char* p_param)
            {
                static const char* const removedParameters[] = {
                    // Settings of the fork's host posting read cache: lazy admission into it, PQ
                    // row selection of its hits (QueryCachePqSelectHostRows), and its size and fill
                    // switch (CacheSizeMB, CacheFillOnRead; the SPFresh write-back cache uses
                    // CacheSizeGB and CacheShards).
                    "QueryCacheLazyAdmission", "QueryCacheLazyAdmissionThreshold",
                    "QueryCacheLazyAdmissionBytesPerSecondMB", "QueryCacheLazyAdmissionRoundMs",
                    "QueryCacheLazyAdmissionCooldownMs", "QueryCacheLazyAdmissionPostingsPerTicket",
                    "QueryCacheLazyAdmissionJobs", "QueryCachePqSelectHostRows", "CacheSizeMB",
                    "CacheFillOnRead",
                    // The selective read always chooses its rows on the GPU, so that has no switch.
                    "QueryCachePqGpuSelect",
                    // The GPU assist path (a worker-prepared second GPU submission for a miss) does
                    // not exist; the lookup submission scores the covered postings of a miss itself.
                    "QueryCacheCpuAssistEnabled", "QueryCacheGpuAssistSlots",
                    // The four settings of the progress observation (a request-count sampler thread
                    // with a CSV export) and PqSideAdcKernel, the switch of the CPU PQ ADC kernels;
                    // neither feature exists.
                    "QueryCacheProgressSampling", "QueryCacheProgressIntervalQueries",
                    "QueryCacheProgressCapacity", "QueryCacheProgressMaxIntervalMS",
                    "PqSideAdcKernel",
                    // The quality-policy learner (its switch and its two reuse thresholds) does not
                    // exist; Demand Push feeds promotion without it. Neither does the result audit
                    // (QueryCacheResultAuditCapacity), whose observations only the learner used.
                    "QueryCacheEnableQualityPolicy", "QueryCacheMinUsefulRepeats",
                    "QueryCacheMinReuse", "QueryCacheResultAuditCapacity",
                    // The memory sampler (its switch, sampling interval, sample ring capacity and
                    // the GPU and PSS sources) does not exist; the QueryCache diagnostics still
                    // print the resident, epoch and arena byte figures. Neither does the per-stage
                    // CUDA event timing of the head matrix router (HeadMatrixStageTiming); its
                    // total route time stays in head_matrix_route_ns.
                    "QueryCacheMemorySampling", "QueryCacheMemorySampleIntervalMS",
                    "QueryCacheMemorySampleCapacity", "QueryCacheMemorySampleGPU",
                    "QueryCacheMemorySamplePSS", "HeadMatrixStageTiming",
                    // A forced number of warps per query for the GPU posting scan does not exist;
                    // the work plan always chooses it, up to QueryCachePostingMaxWarpsPerQuery.
                    "QueryCachePostingWarpsPerQuery",
                    // The Control command queue (its cell count and byte budget) does not exist;
                    // every promotion reaches Control as a candidate and is published through
                    // Demand Push.
                    "QueryCacheControlCommandCapacity", "QueryCacheControlCommandBudgetMB",
                    // The fixed supplement room of a cached row does not exist; one limit,
                    // QueryCacheMaxPostingsPerRow, bounds the base route part and the supplements.
                    "QueryCacheDemandPushMaxPostingsPerRow",
                    // Separate trust EWMA weights for good and bad observations do not exist.
                    "QueryCacheTrustEwmaNearSuccessAlpha", "QueryCacheTrustEwmaNearFailureAlpha",
                    "QueryCacheTrustEwmaMiddleSuccessAlpha",
                    "QueryCacheTrustEwmaMiddleFailureAlpha",
                    "QueryCacheTrustEwmaFarSuccessAlpha", "QueryCacheTrustEwmaFarFailureAlpha",
                    // The priority audits (extra route-only checks of one selected row, earned per
                    // GPU query) do not exist.
                    "QueryCachePriorityAuditCapacity", "QueryCachePriorityAuditRate",
                    // The routing audits (a sampled GPU hit whose route was computed and compared
                    // with the selected rows) and the repair of sampled hits do not exist: a hit is
                    // answered by the GPU alone.
                    "QueryCacheRouteSampleProbability", "QueryCacheRepairSampleProbability",
                    "QueryCacheMaxRepairJobs", "QueryCacheAuditQueueCapacity",
                    "QueryCacheRouteMissThreshold",
                    // The supplements of existing rows (postings that a routing audit found missing
                    // were added to the selected rows) do not exist: every Demand Push record
                    // becomes a new row.
                    "QueryCacheDemandPushMaxPostingsPerAudit",
                    "QueryCacheDemandPushMaxRecipientRows",
                    // The trust model of the cached rows (its weights, reject threshold and
                    // maturity) and the terminal removal of rows it rejected do not exist: rows
                    // leave the cache by LRU only.
                    "QueryCacheTrustEwmaNearAlpha", "QueryCacheTrustEwmaMiddleAlpha",
                    "QueryCacheTrustEwmaFarAlpha", "QueryCacheTrustEwmaRejectThreshold",
                    "QueryCacheTrustEwmaMinSamples", "QueryCacheTerminalRetirementBatchRows",
                    // Every cached row serves the queries within its radius: rows carry no trust
                    // flag (this option set one for rows with a nonzero radius). Serving exact
                    // matches only is QueryCacheRadiusPolicy=fixed with QueryCacheRadiusSquared=0.
                    "QueryCacheAllowSimilarBootstrap"};
                for (const char* name : removedParameters)
                {
                    // Keys match case-insensitively, like every other ini key.
                    if (Helper::StrUtils::StrEqualIgnoreCase(p_param, name)) return true;
                }
                return false;
            }
            
            std::string GetParameter(const char* p_section, const char* p_param) const
            {
                if (nullptr == p_section || nullptr == p_param) return std::string();

                if (Helper::StrUtils::StrEqualIgnoreCase(p_section, "Base")) {
#define DefineBasicParameter(VarName, VarType, DefaultValue, RepresentStr) \
        if (Helper::StrUtils::StrEqualIgnoreCase(p_param, RepresentStr)) \
        { \
            return SPTAG::Helper::Convert::ConvertToString(VarName); \
        } else \

#include "inc/Core/SPANN/ParameterDefinitionList.h"
#undef DefineBasicParameter

                    ;
                }
                else if (Helper::StrUtils::StrEqualIgnoreCase(p_section, "SelectHead")) {
#define DefineSelectHeadParameter(VarName, VarType, DefaultValue, RepresentStr) \
        if (Helper::StrUtils::StrEqualIgnoreCase(p_param, RepresentStr)) \
        { \
            return SPTAG::Helper::Convert::ConvertToString(VarName); \
        } else \

#include "inc/Core/SPANN/ParameterDefinitionList.h"
#undef DefineSelectHeadParameter

                    ;
                }
                else if (Helper::StrUtils::StrEqualIgnoreCase(p_section, "BuildHead")) {
#define DefineBuildHeadParameter(VarName, VarType, DefaultValue, RepresentStr) \
        if (Helper::StrUtils::StrEqualIgnoreCase(p_param, RepresentStr)) \
        { \
            return SPTAG::Helper::Convert::ConvertToString(VarName); \
        } else \

#include "inc/Core/SPANN/ParameterDefinitionList.h"
#undef DefineBuildHeadParameter

                    ;
                }
                else if (Helper::StrUtils::StrEqualIgnoreCase(p_section, "BuildSSDIndex")) {
#define DefineSSDParameter(VarName, VarType, DefaultValue, RepresentStr) \
        if (Helper::StrUtils::StrEqualIgnoreCase(p_param, RepresentStr)) \
        { \
            return SPTAG::Helper::Convert::ConvertToString(VarName); \
        } else \

#include "inc/Core/SPANN/ParameterDefinitionList.h"
#undef DefineSSDParameter

                    ;
                }
                return std::string();
            }
        };
    }
}

#endif // _SPTAG_SPANN_OPTIONS_H_