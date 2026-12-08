// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Table of parameters, one DefineXParameter(member, type, default, ini key) entry per option.
// It is included several times with exactly one Define macro set (Basic, SelectHead, BuildHead
// or SSD, which correspond to the ini sections Base, SelectHead, BuildHead and BuildSSDIndex).
// Entries marked // Mutable carry that annotation from the original table. The comment above an
// entry of this fork is the place that documents the option (meaning, unit, default behaviour).
// Edit this file by hand: a formatter takes the consecutive macro invocations for one statement
// and indents them ever deeper.

#ifdef DefineBasicParameter

// DefineBasicParameter(VarName, VarType, DefaultValue, RepresentStr)
DefineBasicParameter(m_valueType, SPTAG::VectorValueType, SPTAG::VectorValueType::Undefined, "ValueType")
DefineBasicParameter(m_distCalcMethod, SPTAG::DistCalcMethod, SPTAG::DistCalcMethod::Undefined, "DistCalcMethod")
DefineBasicParameter(m_indexAlgoType, SPTAG::IndexAlgoType, SPTAG::IndexAlgoType::BKT, "IndexAlgoType")
DefineBasicParameter(m_dim, SPTAG::DimensionType, -1, "Dim")
DefineBasicParameter(m_vectorPath, std::string, std::string(""), "VectorPath")
DefineBasicParameter(m_vectorType, SPTAG::VectorFileType, SPTAG::VectorFileType::DEFAULT, "VectorType")
DefineBasicParameter(m_vectorSize, SPTAG::SizeType, -1, "VectorSize")
DefineBasicParameter(m_vectorDelimiter, std::string, std::string("|"), "VectorDelimiter")
DefineBasicParameter(m_mmapVectors, bool, false, "MmapVectors")
DefineBasicParameter(m_queryPath, std::string, std::string(""), "QueryPath")
DefineBasicParameter(m_queryType, SPTAG::VectorFileType, SPTAG::VectorFileType::Undefined, "QueryType")
DefineBasicParameter(m_querySize, SPTAG::SizeType, -1, "QuerySize")
DefineBasicParameter(m_queryDelimiter, std::string, std::string("|"), "QueryDelimiter")
DefineBasicParameter(m_warmupPath, std::string, std::string(""), "WarmupPath")
DefineBasicParameter(m_warmupType, SPTAG::VectorFileType, SPTAG::VectorFileType::Undefined, "WarmupType")
DefineBasicParameter(m_warmupSize, SPTAG::SizeType, -1, "WarmupSize")
DefineBasicParameter(m_warmupDelimiter, std::string, std::string("|"), "WarmupDelimiter")
DefineBasicParameter(m_truthPath, std::string, std::string(""), "TruthPath")
DefineBasicParameter(m_truthType, SPTAG::TruthFileType, SPTAG::TruthFileType::Undefined, "TruthType")
DefineBasicParameter(m_generateTruth, bool, false, "GenerateTruth") // Mutable
// Index layout: directory and file names of the head id/vector files, head index folder, SSD
// index and deleted-id file.
DefineBasicParameter(m_indexDirectory, std::string, std::string("SPANN"), "IndexDirectory")
DefineBasicParameter(m_headIDFile, std::string, std::string("SPTAGHeadVectorIDs.bin"), "HeadVectorIDs")
DefineBasicParameter(m_deleteIDFile, std::string, std::string("DeletedIDs.bin"), "DeletedIDs")
DefineBasicParameter(m_headVectorFile, std::string, std::string("SPTAGHeadVectors.bin"), "HeadVectors")
DefineBasicParameter(m_headIndexFolder, std::string, std::string("HeadIndex"), "HeadIndexFolder")
DefineBasicParameter(m_ssdIndex, std::string, std::string("SPTAGFullList.bin"), "SSDIndex")
DefineBasicParameter(m_deleteHeadVectors, bool, false, "DeleteHeadVectors")
DefineBasicParameter(m_ssdIndexFileNum, int, 1, "SSDIndexFileNum")
DefineBasicParameter(m_quantizerFilePath, std::string, std::string(), "QuantizerFilePath")
DefineBasicParameter(m_datasetRowsInBlock, int, 1024 * 1024, "DataBlockSize")
DefineBasicParameter(m_datasetCapacity, int, SPTAG::MaxSize, "DataCapacity")
#endif

#ifdef DefineSelectHeadParameter

// SelectHead section: how heads are chosen with the
// BKT. SelectThreshold, SplitFactor, SplitThreshold
// and Ratio are the inputs of the head-selection
// threshold search (HeadSelection.h).
DefineSelectHeadParameter(m_selectHead, bool, false, "isExecute")
DefineSelectHeadParameter(m_iTreeNumber, int, 1, "TreeNumber")
DefineSelectHeadParameter(m_iBKTKmeansK, int, 32, "BKTKmeansK")
DefineSelectHeadParameter(m_iBKTLeafSize, int, 8, "BKTLeafSize")
DefineSelectHeadParameter(m_iSamples, int, 1000, "SamplesNumber")
DefineSelectHeadParameter(m_fBalanceFactor, float, -1.0F, "BKTLambdaFactor")

// Default to every logical CPU the hardware reports, so the
// parallel head selection / BKT build uses the whole machine.
// hardware_concurrency() may return 0 when the count cannot
// be determined; fall back to a single thread in that case.
// It ignores numactl/taskset limits: set "NumberOfThreads"
// explicitly when running on a restricted CPU set.
DefineSelectHeadParameter(m_iSelectHeadNumberOfThreads, int,
                          (std::thread::hardware_concurrency() > 0
                               ? static_cast<int>(std::thread::hardware_concurrency())
                               : 1),
                          "NumberOfThreads") // Mutable
DefineSelectHeadParameter(m_saveBKT, bool, false, "SaveBKT")

DefineSelectHeadParameter(m_analyzeOnly, bool, false, "AnalyzeOnly")
DefineSelectHeadParameter(m_calcStd, bool, false, "CalcStd")
DefineSelectHeadParameter(m_selectDynamically, bool, true, "SelectDynamically")
DefineSelectHeadParameter(m_noOutput, bool, false, "NoOutput")

DefineSelectHeadParameter(m_selectThreshold, int, 6, "SelectThreshold")
DefineSelectHeadParameter(m_splitFactor, int, 5, "SplitFactor")
DefineSelectHeadParameter(m_splitThreshold, int, 25, "SplitThreshold")
DefineSelectHeadParameter(m_maxRandomTryCount, int, 8, "SplitMaxTry")
DefineSelectHeadParameter(m_ratio, double, 0.2, "Ratio")
DefineSelectHeadParameter(m_headVectorCount, int, 0, "Count")
DefineSelectHeadParameter(m_recursiveCheckSmallCluster, bool, true, "RecursiveCheckSmallCluster")
DefineSelectHeadParameter(m_printSizeCount, bool, true, "PrintSizeCount")
DefineSelectHeadParameter(m_selectType, std::string, "BKT", "SelectHeadType")
DefineSelectHeadParameter(m_parallelBKTBuild, bool, true, "ParallelBKTBuild")
#endif

#ifdef DefineBuildHeadParameter

DefineBuildHeadParameter(m_buildHead, bool, false, "isExecute")

#endif

#ifdef DefineSSDParameter
// BuildSSDIndex section: the QueryCache and GPU posting options of this fork first, then the SSD
// index build, search and update options. The fork's options do not change the head or posting
// index files; like every option they are saved in indexloader.ini with the index. Suffixes: MB
// megabytes, MS milliseconds, Micros microseconds, GB gigabytes, QD queue depth, Capacity entry
// count. The QueryCache runs only in GPU builds (GPU_ROUTING) and only on a raw L2 FILEIO index.
// Rows of the GPU query cache (a row is a representative query with its radius and GPU-resident
// copies of its postings); 0 keeps the QueryCache off. It also needs EnableGpuPosting=true.
DefineSSDParameter(m_queryCache.size, int, 0, "QueryCacheSize")
// clang-format off
// Total device memory in MB the QueryCache may use: everything in use on the device when the cache
// starts (head router, PQ copy, CUDA context, other processes), the GPU slots, the route scratch, the
// epoch metadata, a reserve for the driver and the posting arena. The arena (the posting segments of
// the cached rows) gets what the others leave. Required with QueryCacheSize > 0. The split is printed
// at the start (QueryCache GPU memory plan).
DefineSSDParameter(m_queryCache.gpuTargetMB, int, 0, "QueryCacheGpuTargetMB")
// Part of QueryCacheGpuTargetMB in MB that the plan leaves empty (0 or more): device memory the CUDA
// driver and cuBLAS take only while the cache runs (kernel code, handle workspaces, allocation
// rounding), whose size cannot be computed. It is not allocated; the posting arena is smaller by it.
// Nothing enforces it: when the driver needs more, the total exceeds the target, so a run should
// compare its device memory peak with the target. More GPU slots may need more (one cuBLAS handle
// each).
DefineSSDParameter(m_queryCache.gpuReserveMB, int, 512, "QueryCacheGpuReserveMB")
// Epochs of the GPU cache that may be alive at once (2..64; 0 = automatic: QueryCacheGpuSlots + 3, one
// per GPU slot holding an old epoch, the current one, the one being built and a short dispatcher
// copy). It bounds the epoch metadata, which the memory plan reserves; a publication waits and retries
// while the limit is reached.
DefineSSDParameter(m_queryCache.maxLiveEpochs, int, 0, "QueryCacheMaxLiveEpochs")
// Cached rows one query may select (M, 1..16): the nearest rows whose radius holds the
// query. The GPU searches the union of their postings.
DefineSSDParameter(m_queryCache.topM, int, 16, "QueryCacheTopM")
// Selected rows a GPU hit needs (1..QueryCacheTopM); with fewer the query is a miss. It counts only
// radius-qualified rows, never synthetic padding.
DefineSSDParameter(m_queryCache.minSelectedRows, int, 10, "QueryCacheMinSelectedRows")
// Most postings one cached row holds (P): the postings of the nearest heads of the route that
// created the row, plus the Demand Push supplements added to it later. A route with more heads than
// P gives the row the postings of its P nearest heads only (and the head seeds of those heads). A
// row with fewer postings than P takes supplements until it holds P. 0 = automatic:
// SearchInternalResultNum + 8, the former fixed supplement room, so a row keeps the whole route.
// Range: 0 or 1..SearchInternalResultNum + 4096.
DefineSSDParameter(m_queryCache.maxPostingsPerRow, int, 0, "QueryCacheMaxPostingsPerRow")
// Most posting ranges (posting segments) one query's coverage may hold: the GPU union of the
// selected rows of a hit (a larger union is a CapacityMiss) and a CPU route. No device
// buffer is sized by it. Range: max(SearchInternalResultNum, QueryCacheMaxK) .. 65536.
DefineSSDParameter(m_queryCache.maxCoverageRanges, int, 8192, "QueryCacheMaxCoverageRanges")

// Demand Push, the always-on GPU promotion path; this key only sizes it. It turns the promotion
// candidates (misses) into new cached rows (Control decides, a CPU worker reads the postings).
// QueueCapacity: queued Demand Push records (0 = the promotion candidate queue capacity,
// at least 1).
DefineSSDParameter(m_queryCache.demandPushQueueCapacity, int, 0, "QueryCacheDemandPushQueueCapacity")
// PQ-guided selective read of cold postings (the route postings the GPU does not cover): R_max, the
// most rows a miss reads from them (0 = off, at most 2000). The rows of a miss's cold postings are
// ranked together by the PQ (ADC) distance of their codes, and only the 4 KiB blocks that hold the
// R nearest are read; result distances are still computed from the vectors read. The rows are
// chosen on the GPU right after routing, from a copy of the PQ side data made when the runtime
// starts. Needs PqSideDirectory, ChecksumInRead=false (checksums cover whole postings), the
// asynchronous native search and vectors of the GPU numeric contract (UInt8, Int8, Float).
DefineSSDParameter(m_queryCache.pqReadRows, int, 0, "QueryCachePqReadRows")
// Dynamic R of the selective read: R = clamp(round(R_max * u), R_min, R_max), where u is the
// cold share of the rows in the near part of the route (its first QueryCachePqNearPercent % of
// postings, nearest head first, in (0, 100]); no cold posting is read when
// u <= QueryCachePqSkipColdShare (in [0, 1], 0 = never skip). R_min = QueryCachePqReadRowsMin (at
// least 1; a value above R_max is lowered to R_max). R_min = R_max with
// QueryCachePqSkipColdShare=0 gives a fixed R. Former keys: QueryCachePqSkipUncovered,
// QueryCachePqCoveragePercent.
DefineSSDParameter(m_queryCache.pqReadRowsMin, int, 16, "QueryCachePqReadRowsMin")
DefineSSDParameter(m_queryCache.pqSkipColdShare, double, 0.10, "QueryCachePqSkipColdShare")
DefineSSDParameter(m_queryCache.pqNearPercent, double, 12.5, "QueryCachePqNearPercent")
// clang-format on
// QueryCache CPU workers (4, 8 or 16) and the resumable native searches each worker keeps active.
// Every active search borrows a FILEIO workspace slot with its own AIO context, so workers *
// CpuSearchMaxActive must fit the AIO channels of the loaded searcher; set both before the index
// is loaded.
DefineSSDParameter(m_queryCache.cpuSearchMaxActive, int, 32, "CpuSearchMaxActive")
DefineSSDParameter(m_queryCache.cpuWorkers, int, 4, "QueryCacheCpuWorkers")
// Radius of a cached row: "head_min" (the smallest squared head distance among the row's promoted
// postings) or "fixed" (QueryCacheRadiusSquared, a squared L2 distance, used only by "fixed").
DefineSSDParameter(m_queryCache.radiusPolicy, std::string, std::string("head_min"),
                   "QueryCacheRadiusPolicy")
DefineSSDParameter(m_queryCache.radiusSquared, float, 0, "QueryCacheRadiusSquared")
// Warps per query of the GPU scan of the cached postings: the count is chosen per query from its
// work (QueryCachePostingTargetWorkPerWarp per warp, 1, 4, 8, 16 or 32 warps, at most
// QueryCachePostingMaxWarpsPerQuery).
DefineSSDParameter(m_queryCache.postingMaxWarpsPerQuery, int, 32, "QueryCachePostingMaxWarpsPerQuery")
DefineSSDParameter(m_queryCache.postingTargetWorkPerWarp, std::uint64_t, 65536,
                   "QueryCachePostingTargetWorkPerWarp")
// Promotion window: the fraction of the cache rows (in (0, 1]) that may be in flight from capture
// to publication; it scales with the configured cache rows, independently of byte pressure and
// worker concurrency. QueryCachePromotionQueueCapacity: waiting promotion candidates (-1 =
// automatic, 0 = no candidate queue).
DefineSSDParameter(m_queryCache.promotionInFlightRatio, double, 0.2,
                   "QueryCachePromotionInFlightRatio")
DefineSSDParameter(m_queryCache.promotionQueueCapacity, int, -1, "QueryCachePromotionQueueCapacity")
// Probability in [0, 1] with which each demand miss tries for a promotion candidate slot (1 = every
// miss, 0 = none). A query that misses n times tries at least once with probability 1 - (1 - p)^n,
// so frequently missing queries win the slots without a frequency table.
DefineSSDParameter(m_queryCache.promotionAdmitProbability, double, 0.10,
                   "QueryCachePromotionAdmitProbability")
// Promotion pipeline limits: capture concurrency and prepared queue (0 = automatic), host segment
// budget in MB (decoded segments waiting for upload), and the largest number of rows one epoch
// publication adds. That row count is the only publication batch limit (Residency still checks the GPU memory). The candidate TTL keeps
// its ServiceConfig default. The default of 128 rows
// is the smallest measured value at which publication keeps up with the candidate queue, with no
// QPS or p99 cost.
DefineSSDParameter(m_queryCache.promotionCaptureConcurrency, int, 0, "QueryCachePromotionCaptureConcurrency")
DefineSSDParameter(m_queryCache.promotionPreparedQueueCapacity, int, 0,
                   "QueryCachePromotionPreparedQueueCapacity")
// Former key of the host segment budget: QueryCachePromotionPayloadHostMB.
DefineSSDParameter(m_queryCache.promotionSegmentHostMB, int, 128,
                   "QueryCachePromotionSegmentHostMB")
// Byte limit of one Demand Push preparation ticket in MiB (0 = automatic: enough for H postings
// at the SearchPostingPageLimit read size, at least 8 MiB and at most the host segment budget; at
// most QueryCachePromotionSegmentHostMB when set).
DefineSSDParameter(m_queryCache.promotionCaptureMB, int, 0, "QueryCachePromotionCaptureMB")
DefineSSDParameter(m_queryCache.promotionPublishRows, int, 128, "QueryCachePromotionPublishRows")
// Cache snapshot restore: prepared host data in MiB that one restore group may hold
// before its upload (0 = automatic: half of the free and reclaimable memory of the NUMA nodes the
// process may use). It replaces the promotion byte limit while the restore runs and does not shape
// the cache, so it is not part of the snapshot fingerprint.
DefineSSDParameter(m_queryCache.snapshotRestoreHostMB, int, 0, "QueryCacheSnapshotRestoreHostMB")
// Promotion background I/O: queue depth (0 = automatic) and the fairness burst.
DefineSSDParameter(m_queryCache.promotionBackgroundIOQD, int, 0, "QueryCachePromotionBackgroundIOQD")
DefineSSDParameter(m_queryCache.promotionBackgroundBurst, int, 8,
                   "QueryCachePromotionBackgroundBurst")
// Largest K a QueryCache request may ask for (1..4096; a larger K is refused). Every query keeps
// H = max(SearchInternalResultNum, QueryCacheMaxK) route heads.
DefineSSDParameter(m_queryCache.maxK, int, 128, "QueryCacheMaxK")
// GPU slots (1..16): lookup groups that may be in flight at once (each in-flight group takes one
// GPU slot); a group also carries the GPU scoring of its misses.
DefineSSDParameter(m_queryCache.gpuSlots, int, 4, "QueryCacheGpuSlots")
// Unfinished internal chunks (shards of at most GpuPostingRouteBatchSize queries) that one
// synchronous caller may have in flight (1..64); separate from the pending queue limit.
DefineSSDParameter(m_queryCache.batchWindow, int, 4, "QueryCacheBatchWindow")
// Let the dispatcher put ready, compatible batches of different callers into one GPU lookup
// group; it never waits for a fuller group.
DefineSSDParameter(m_queryCache.coalesceReadyRequests, bool, true, "QueryCacheCoalesceReadyRequests")
// Per-stage timing of the QueryCache GPU lookups and Service stages, in the diagnostics.
DefineSSDParameter(m_queryCache.stageTiming, bool, false, "QueryCacheStageTiming")
// Pending (not yet dispatched) search batches; a submitter waits while the queue is full. Running
// batches use the worker and slot resources instead. QueryCacheUnlimitedPendingQueue lifts the
// limit.
DefineSSDParameter(m_queryCache.pendingQueueCapacity, int, 64, "QueryCachePendingQueueCapacity")
DefineSSDParameter(m_queryCache.unlimitedPendingQueue, bool, false,
                   "QueryCacheUnlimitedPendingQueue")
// Host budget in MB of the canonical VID table of the cache: at most MB * 2^20 / 24 live canonical
// VIDs (a 16-byte bucket at load factor 0.7). The table grows on demand, so this is a safety cap.
DefineSSDParameter(m_queryCache.canonicalHostBudgetMB, int, 16384, "QueryCacheCanonicalHostBudgetMB")

// CUDA device used by the QueryCache runtime.
DefineSSDParameter(m_queryCache.gpuDevice, int, 0, "GpuDevice")
// Switch of the GPU QueryCache runtime (it also needs QueryCacheSize > 0). It does not change the
// SSD index files. A failed start is remembered until the settings change: InitializeGpuPosting
// returns Fail and the diagnostics show query_cache_state=failed, while searches use the native
// path; value types the GPU kernels cannot score exactly keep the native path as well.
DefineSSDParameter(m_queryCache.enableGpuPosting, bool, false, "EnableGpuPosting")
// Largest QueryCache shard and GPU lookup group in queries (1..2048; a larger public batch is
// split into shards); the scratch of every GPU slot scales with it. The posting segment size (64 KiB)
// and the pinned host budget (64 MiB) are fixed in SPANNIndex.cpp.
DefineSSDParameter(m_queryCache.gpuPostingRouteBatchSize, int, 1000, "GpuPostingRouteBatchSize")
DefineSSDParameter(m_enableSSD, bool, false, "isExecute")
DefineSSDParameter(m_buildSsdIndex, bool, false, "BuildSsdIndex")
DefineSSDParameter(m_iSSDNumberOfThreads, int, 16, "NumberOfThreads") // Mutable
DefineSSDParameter(m_enableDeltaEncoding, bool, false, "EnableDeltaEncoding")
DefineSSDParameter(m_enablePostingListRearrange, bool, false, "EnablePostingListRearrange")
DefineSSDParameter(m_enableDataCompression, bool, false, "EnableDataCompression")
DefineSSDParameter(m_enableDictTraining, bool, true, "EnableDictTraining")
DefineSSDParameter(m_minDictTraingBufferSize, int, 10240000, "MinDictTrainingBufferSize")
DefineSSDParameter(m_dictBufferCapacity, int, 204800, "DictBufferCapacity")
DefineSSDParameter(m_zstdCompressLevel, int, 0, "ZstdCompressLevel")

// Building
DefineSSDParameter(m_internalResultNum, int, 64, "InternalResultNum")
DefineSSDParameter(m_postingPageLimit, int, 3, "PostingPageLimit")
DefineSSDParameter(m_replicaCount, int, 8, "ReplicaCount")
DefineSSDParameter(m_outputEmptyReplicaID, bool, false, "OutputEmptyReplicaID")
DefineSSDParameter(m_batches, int, 1, "Batches")
DefineSSDParameter(m_tmpdir, std::string, std::string("."), "TmpDir")
DefineSSDParameter(m_rngFactor, float, 1.0f, "RNGFactor")
DefineSSDParameter(m_samples, int, 100, "RecallTestSampleNumber")
DefineSSDParameter(m_excludehead, bool, true, "ExcludeHead")
DefineSSDParameter(m_postingVectorLimit, int, 118, "PostingVectorLimit")
DefineSSDParameter(m_fullDeletedIDFile, std::string, std::string("fulldeleted"), "FullDeletedIDFile")
DefineSSDParameter(m_storage, SPTAG::Storage, SPTAG::Storage::STATIC, "Storage")
DefineSSDParameter(m_spdkBatchSize, int, 64, "SpdkBatchSize")
DefineSSDParameter(m_KVFile, std::string, std::string("rocksdb"), "KVFile")
DefineSSDParameter(m_ssdMappingFile, std::string, std::string("ssdmapping"), "SsdMappingFile")
DefineSSDParameter(m_ssdInfoFile, std::string, std::string("ssdinfo"), "SsdInfoFile")
DefineSSDParameter(m_checksumFile, std::string, std::string("checksum"), "ChecksumFile")
DefineSSDParameter(m_useDirectIO, bool, false, "UseDirectIO")
DefineSSDParameter(m_preReassign, bool, false, "PreReassign")
DefineSSDParameter(m_preReassignRatio, float, 0.7f, "PreReassignRatio")
DefineSSDParameter(m_bufferLength, int, 3, "BufferLength")
DefineSSDParameter(m_enableWAL, bool, false, "EnableWAL")
DefineSSDParameter(m_disableCheckpoint, bool, false, "DisableCheckpoint")

// GPU Building
DefineSSDParameter(m_gpuSSDNumTrees, int, 100, "GPUSSDNumTrees")
DefineSSDParameter(m_gpuSSDLeafSize, int, 200, "GPUSSDLeafSize")
DefineSSDParameter(m_numGPUs, int, 1, "NumGPUs")

// Searching
DefineSSDParameter(m_searchResult, std::string, std::string(""), "SearchResult")
DefineSSDParameter(m_logFile, std::string, std::string(""), "LogFile")
DefineSSDParameter(m_qpsLimit, int, 0, "QpsLimit")
DefineSSDParameter(m_resultNum, int, 5, "ResultNum") // Mutable
DefineSSDParameter(m_truthResultNum, int, -1, "TruthResultNum") // Mutable
DefineSSDParameter(m_maxCheck, int, 4096, "MaxCheck") // Mutable
DefineSSDParameter(m_hashExp, int, 4, "HashTableExponent")
DefineSSDParameter(m_queryCountLimit, int, (std::numeric_limits<int>::max)(), "QueryCountLimit")
DefineSSDParameter(m_maxDistRatio, float, 10000, "MaxDistRatio")
DefineSSDParameter(m_ioThreads, int, 4, "IOThreadsPerHandler") // Mutable
DefineSSDParameter(m_searchInternalResultNum, int, 64, "SearchInternalResultNum") // Mutable
DefineSSDParameter(m_searchPostingPageLimit, int, 3, "SearchPostingPageLimit") // Mutable
DefineSSDParameter(m_rerank, int, 0, "Rerank")
DefineSSDParameter(m_enableADC, bool, false, "EnableADC")
DefineSSDParameter(m_recall_analysis, bool, false, "RecallAnalysis")
DefineSSDParameter(m_debugBuildInternalResultNum, int, 64, "DebugBuildInternalResultNum")
DefineSSDParameter(m_iotimeout, int, 30, "IOTimeout") // Mutable

// Calculating
// TruthFilePrefix
DefineSSDParameter(m_truthFilePrefix, std::string, std::string(""), "TruthFilePrefix")
// CalTruth
DefineSSDParameter(m_calTruth, bool, true, "CalTruth") // Mutable
DefineSSDParameter(m_onlySearchFinalBatch, bool, false, "OnlySearchFinalBatch")
// Search multiple times for stable result
DefineSSDParameter(m_searchTimes, int, 1, "SearchTimes")
// Frontend search threadnum
DefineSSDParameter(m_searchThreadNum, int, 2, "SearchThreadNum") // Mutable
// Show tradeoff of latency and acurracy
DefineSSDParameter(m_minInternalResultNum, int, -1, "MinInternalResultNum")
DefineSSDParameter(m_stepInternalResultNum, int, -1, "StepInternalResultNum")
DefineSSDParameter(m_maxInternalResultNum, int, -1, "MaxInternalResultNum")

// Updating(SPFresh Update Test)
// For update mode: current only update
DefineSSDParameter(m_update, bool, false, "Update")
// For Test Mode
DefineSSDParameter(m_inPlace, bool, true, "InPlace")
DefineSSDParameter(m_outOfPlace, bool, false, "OutOfPlace")
// latency limit
DefineSSDParameter(m_latencyLimit, float, 10.0, "LatencyLimit") // Mutable
// Update batch size
DefineSSDParameter(m_step, int, 0, "Step")
// Frontend update threadnum
DefineSSDParameter(m_insertThreadNum, int, 1, "InsertThreadNum") // Mutable
// Update limit
DefineSSDParameter(m_endVectorNum, int, -1, "EndVectorNum")
// Persistent buffer path
DefineSSDParameter(m_persistentBufferPath, std::string, std::string(""), "PersistentBufferPath")
// Background append threadnum
DefineSSDParameter(m_appendThreadNum, int, 1, "AppendThreadNum") // Mutable
// Background reassign threadnum
DefineSSDParameter(m_reassignThreadNum, int, 0, "ReassignThreadNum") // Mutable
// Background process batch size
DefineSSDParameter(m_batch, int, 1000, "Batch")
// Total Vector Path
DefineSSDParameter(m_fullVectorPath, std::string, std::string(""), "FullVectorPath")
// Steady State: update trace
DefineSSDParameter(m_updateFilePrefix, std::string, std::string(""), "UpdateFilePrefix")
// Steady State: update mapping
DefineSSDParameter(m_updateMappingPrefix, std::string, std::string(""), "UpdateMappingPrefix")
// Steady State: days
DefineSSDParameter(m_days, int, 0, "Days")
// Steady State: deleteQPS
DefineSSDParameter(m_deleteQPS, int, -1, "DeleteQPS")
// Steady State: sampling
DefineSSDParameter(m_sampling, int, -1, "Sampling")
// Steady State: showUpdateProgress
DefineSSDParameter(m_showUpdateProgress, bool, true, "ShowUpdateProgress")
// Steady State: Merge Threshold
DefineSSDParameter(m_mergeThreshold, int, 10, "MergeThreshold")
// Steady State: showUpdateProgress
DefineSSDParameter(m_loadAllVectors, bool, false, "LoadAllVectors")
// Steady State: steady state
DefineSSDParameter(m_steadyState, bool, false, "SteadyState")
// Steady State: stress test
DefineSSDParameter(m_stressTest, bool, false, "StressTest")

// SPANN
DefineSSDParameter(m_disableReassign, bool, false, "DisableReassign")
DefineSSDParameter(m_searchDuringUpdate, bool, false, "SearchDuringUpdate")
DefineSSDParameter(m_reassignK, int, 0, "ReassignK")
DefineSSDParameter(m_recovery, bool, false, "Recovery")
DefineSSDParameter(m_maxFileSize, int, 300, "MaxFileSizeGB")
DefineSSDParameter(m_startFileSize, int, 10, "StartFileSizeGB")
DefineSSDParameter(m_growthFileSize, int, 10, "GrowthFileSizeGB")
DefineSSDParameter(m_growThreshold, float, 0.05, "GrowthThreshold")
DefineSSDParameter(m_fDeletePercentageForRefine, float, 0.4F, "DeletePercentageForRefine") // Mutable
DefineSSDParameter(m_oneClusterCutMax, bool, false, "OneClusterCutMax") // Mutable
DefineSSDParameter(m_asyncMergeInSearch, bool, true, "AsyncMergeInSearch") // Mutable
DefineSSDParameter(m_consistencyCheck, bool, false, "ConsistencyCheck") // Mutable
DefineSSDParameter(m_checksumCheck, bool, false, "ChecksumCheck") // Mutable
DefineSSDParameter(m_checksumInRead, bool, false, "ChecksumInRead") // Mutable
// Write-back LRU cache of the original SPFresh FileIO: capacity in GB (0 = off) and shards (each
// shard also owns one AIO channel). The QueryCache refuses CacheSizeGB > 0, because the
// asynchronous native search reads posting blocks directly and would miss cached content.
DefineSSDParameter(m_cacheSize, int, 0, "CacheSizeGB") // Mutable
DefineSSDParameter(m_cacheShards, int, 1, "CacheShards") // Mutable
// PQ side files of a FILEIO index (PQ codebook, VID-ordered codes and posting member lists, built
// by pqsidebuilder beside an unchanged index), used by the selective read (QueryCachePqReadRows):
// the directory (empty keeps the feature off) and the subspace count m the files must use; m must
// divide the vector dimension. The load checks the files against the index and refuses other
// storages, a PQ-row index (QuantizerFilePath) and PreReassign. pqsidebuilder's own [PqSide]
// Subspaces default is also 32, so files built with defaults load as they are.
DefineSSDParameter(m_pqSideDirectory, std::string, std::string(""), "PqSideDirectory")
DefineSSDParameter(m_pqSideSubspaces, int, 32, "PqSideSubspaces")
// In-memory posting reads (search only; default false = the on-disk SPANN read). The index is
// built and stored on disk as always. With true, the search load reads the posting file once and
// keeps every posting's member list and every vector (once, by vector id) in RAM; the CPU search
// then scores rows from there instead of reading posting blocks, and everything else of the
// search is unchanged. Read only when the index is loaded (LoadIndexData); a later change has no
// effect until the next load. Needs Storage=FILEIO, Update=false, CacheSizeGB=0, no compression,
// no PQ-row quantizer, Recovery=false and PreReassign=false; the load fails otherwise.
DefineSSDParameter(m_postingInMemory, bool, false, "PostingInMemory")
// The posting data plane (see inc/Core/SPANN/RemotePostingSource.h).
// KcDataMode: file (default, the local posting file as above), grpc (posting bytes from the
// kcnet store kcstore at KcStoreAddress, object KcPostingObject, inside gRPC replies) or rdma
// (reserved, refused). The remote modes open only the block mapping and metadata of the index:
// the posting file is never opened, created or written, and the mapping and block pool are not
// rewritten when the index closes. They need Update=false, CacheSizeGB=0, Recovery=false,
// PostingInMemory=false and a program that registered the kcnet posting source.
// KcWorkerThreads sets the kcnet client's worker threads (0 = its default, 8).
// Read only when the index is loaded.
DefineSSDParameter(m_kcDataMode, std::string, std::string("file"), "KcDataMode")
DefineSSDParameter(m_kcStoreAddress, std::string, std::string(""), "KcStoreAddress")
DefineSSDParameter(m_kcPostingObject, std::string, std::string("rvector-postings"),
                   "KcPostingObject")
DefineSSDParameter(m_kcWorkerThreads, int, 0, "KcWorkerThreads")
DefineSSDParameter(m_asyncAppendQueueSize, int, 0, "AsyncAppendQueueSize") // Mutable
DefineSSDParameter(m_allowZeroReplica, bool, false, "AllowZeroReplica")
DefineSSDParameter(m_centeringToZero, bool, false, "CenteringToZero")
    
// Iterative
DefineSSDParameter(m_headBatch, int, 32, "IterativeSearchHeadBatch") // Mutable

// GPU head matrix router on GpuDevice: it computes every route of the QueryCache (the routes of
// the miss rows), so the QueryCache does not start without it; there is no CPU routing
// fallback. The native search keeps the CPU BKT head index.
// Layout groups (0 = heads / 700), groups probed per query (at least 1), k-means iterations and
// seed.
DefineSSDParameter(m_headMatrixGroupCount, int, 0, "HeadMatrixGroupCount")
DefineSSDParameter(m_queryCache.headMatrixProbeCount, int, 64, "HeadMatrixProbeCount")
DefineSSDParameter(m_headMatrixKMeansIterations, int, 10, "HeadMatrixKMeansIterations")
DefineSSDParameter(m_headMatrixKMeansSeed, std::uint64_t, 0, "HeadMatrixKMeansSeed")
// Layout file (relative paths are under IndexDirectory), mode auto|build|import, and whether a
// built layout is saved to that file.
DefineSSDParameter(m_headMatrixLayoutFile, std::string, std::string("HeadMatrixLayout.bin"),
                   "HeadMatrixLayoutFile")
DefineSSDParameter(m_headMatrixLayoutMode, std::string, std::string("auto"), "HeadMatrixLayoutMode")
DefineSSDParameter(m_headMatrixLayoutSave, bool, false, "HeadMatrixLayoutSave")

#endif
