// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#ifndef _SPTAG_SPANN_EXTRADYNAMICSEARCHER_H_
#define _SPTAG_SPANN_EXTRADYNAMICSEARCHER_H_

#include "inc/Helper/VectorSetReader.h"
#include "inc/Helper/AsyncFileReader.h"
#include "IExtraSearcher.h"
#include "ExtraStaticSearcher.h"
#include "inc/Core/Common/TruthSet.h"
#include "inc/Helper/KeyValueIO.h"
#include "inc/Helper/ConcurrentSet.h"
#include "inc/Core/Common/FineGrainedLock.h"
#include "inc/Core/Common/Checksum.h"
#include "PersistentBuffer.h"
#include "inc/Core/Common/PostingSizeRecord.h"
#include "ExtraFileController.h"
#include "InMemoryPostingStore.h"
#include "inc/Core/RVector/Posting/PostingSource.h"
#include "inc/Helper/NativeAioBatch.h"
#include "inc/Core/RVector/Pipeline/PostingBlockRuns.h"
#include <chrono>
#include <cstdint>
#include <map>
#include <sstream>
#include <cmath>
#include <cstring>
#include <climits>
#include <future>
#include <numeric>
#include <utility>
#include <random>
#include <limits>
#include <sched.h>
#include <sys/stat.h>



namespace SPTAG::SPANN {
    // RVector types and helpers used by the resumable FILEIO search and the posting source
    // (inc/Core/RVector/Pipeline/*.h and inc/Core/RVector/Posting/*.h).
    using RVECTOR::BlockRun;
    using RVECTOR::CpuSearchState;
    using RVECTOR::kMaxBlocksPerReadRequest;
    using RVECTOR::MarkRowPages;
    using RVECTOR::NativeRowSelection;
    using RVECTOR::PostingFileDescriptor;
    using RVECTOR::PostingSourceRecord;
    using RVECTOR::PostingSourceSnapshot;
    using RVECTOR::SplitIntoBlockRuns;
    using RVECTOR::SplitSelectedBlockRuns;
    using RVECTOR::ValidatePostingSourceRecord;

    template <typename ValueType>
    class ExtraDynamicSearcher : public IExtraSearcher
    {
        struct AppendPair
        {
            std::string BKTID;
            int headID;
            std::string posting;

            AppendPair(std::string p_BKTID = "", int p_headID = -1, std::string p_posting = "") : BKTID(p_BKTID), headID(p_headID), posting(p_posting) {}
            inline bool operator < (const AppendPair& rhs) const
            {
                return std::strcmp(BKTID.c_str(), rhs.BKTID.c_str()) < 0;
            }

            inline bool operator > (const AppendPair& rhs) const
            {
                return std::strcmp(BKTID.c_str(), rhs.BKTID.c_str()) > 0;
            }
        };

        class MergeAsyncJob : public Helper::ThreadPool::Job
        {
        private:
            VectorIndex* m_index;
            ExtraDynamicSearcher<ValueType>* m_extraIndex;
            SizeType headID;
            bool disableReassign;
            std::function<void()> m_callback;
        public:
            MergeAsyncJob(VectorIndex* headIndex, ExtraDynamicSearcher<ValueType>* extraIndex, SizeType headID, bool disableReassign, std::function<void()> p_callback)
                : m_index(headIndex), m_extraIndex(extraIndex), headID(headID), disableReassign(disableReassign), m_callback(std::move(p_callback)) {}

            ~MergeAsyncJob() {}
            inline void exec(IAbortOperation* p_abort) {
                SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Cannot support job.exec(abort)!\n");
            }
            inline void exec(void* p_workSpace, IAbortOperation* p_abort) override {
                ErrorCode ret = m_extraIndex->MergePostings((ExtraWorkSpace*)p_workSpace, m_index, headID, !disableReassign);
                if (ret != ErrorCode::Success)
                    m_extraIndex->m_asyncStatus = ret;
                if (m_callback != nullptr) {
                    m_callback();
                }
            }
        };

        class SplitAsyncJob : public Helper::ThreadPool::Job
        {
        private:
            VectorIndex* m_index;
            ExtraDynamicSearcher<ValueType>* m_extraIndex;
            SizeType headID;
            bool disableReassign;
            std::function<void()> m_callback;
        public:
            SplitAsyncJob(VectorIndex* headIndex, ExtraDynamicSearcher<ValueType>* extraIndex, SizeType headID, bool disableReassign, std::function<void()> p_callback)
                : m_index(headIndex), m_extraIndex(extraIndex), headID(headID), disableReassign(disableReassign), m_callback(std::move(p_callback)) {}

            ~SplitAsyncJob() {}
            inline void exec(IAbortOperation* p_abort) {
                SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Cannot support job.exec(abort)!\n");
            }
            inline void exec(void* p_workSpace, IAbortOperation* p_abort) override {
                ErrorCode ret = m_extraIndex->Split((ExtraWorkSpace*)p_workSpace, m_index, headID, !disableReassign);
                if (ret != ErrorCode::Success)
                    m_extraIndex->m_asyncStatus = ret;
                if (m_callback != nullptr) {
                    m_callback();
                }
            }
        };

        class ReassignAsyncJob : public Helper::ThreadPool::Job
        {
        private:
            VectorIndex* m_index;
            ExtraDynamicSearcher<ValueType>* m_extraIndex;
            std::shared_ptr<std::string> vectorInfo;
            SizeType HeadPrev;
            std::function<void()> m_callback;
        public:
            ReassignAsyncJob(VectorIndex* headIndex, ExtraDynamicSearcher<ValueType>* extraIndex,
                std::shared_ptr<std::string> vectorInfo, SizeType HeadPrev, std::function<void()> p_callback)
                : m_index(headIndex), m_extraIndex(extraIndex), vectorInfo(std::move(vectorInfo)), HeadPrev(HeadPrev), m_callback(std::move(p_callback)) {}

            ~ReassignAsyncJob() {}
            
            inline void exec(IAbortOperation* p_abort) {
                SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Cannot support job.exec(abort)!\n");
            }

            void exec(void* p_workSpace, IAbortOperation* p_abort) override {
                ErrorCode ret = m_extraIndex->Reassign((ExtraWorkSpace*)p_workSpace, m_index, vectorInfo, HeadPrev);
                if (ret != ErrorCode::Success)
                    m_extraIndex->m_asyncStatus = ret;
                if (m_callback != nullptr) {
                    m_callback();
                }
            }
        };

        class SPDKThreadPool : public Helper::ThreadPool
        {
        public:
            void initSPDK(int numberOfThreads, ExtraDynamicSearcher<ValueType>* extraIndex) 
            {
                m_abort.SetAbort(false);
                for (int i = 0; i < numberOfThreads; i++)
                {
                    m_threads.emplace_back([this, extraIndex, i] {
                        // Display label for ps/top/pidstat: "sp-job-NN" (NN = pool thread
                        // index); these threads run the split, merge, reassign and append jobs.
                        Helper::SetCurrentThreadName("sp-job", i);
                        Job *j;
                        ExtraWorkSpace workSpace;
                        extraIndex->InitWorkSpace(&workSpace);
                        while (get(j))
                        {
                            try 
                            {
                                j->exec(&workSpace, &m_abort);
                            }
                            catch (std::exception& e) {
                                SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "ThreadPool: exception in %s %s\n", typeid(*j).name(), e.what());
                            }
                            delete j;
                            currentJobs--;
                        }
                    });
                }
            }
        };

    private:
        // The FILEIO posting store (same object as `db`), or null for other storages. Used by the
        // asynchronous search (block lists and AIO contexts), NativeSearchChannelCapacity and the
        // storage diagnostics.
        FileIO* m_fileIO = nullptr;

        // PostingInMemory: every posting's member list and every vector in RAM, filled once by
        // LoadPostingStore (search load only) and read-only afterwards. Null = the on-disk read.
        // When set, the CPU search scores rows from here and submits no posting reads; the block
        // mapping, the AIO channels and everything else of the searcher stay as they are.
        std::unique_ptr<InMemoryPostingStore> m_postingStore;

        std::shared_ptr<Helper::Concurrent::ConcurrentQueue<int>> m_freeWorkSpaceIds;
        std::atomic<int> m_workspaceCount = 0;

        Helper::Concurrent::ConcurrentPriorityQueue<AppendPair> m_asyncAppendQueue;
        std::mutex m_asyncAppendLock;

        std::shared_ptr<Helper::KeyValueIO> db;

        COMMON::VersionLabel* m_versionMap;
        Options* m_opt;

        std::mutex m_dataAddLock;

        std::mutex m_mergeLock;

        COMMON::FineGrainedRWLock m_rwLocks;

        COMMON::PostingSizeRecord m_postingSizes;

        COMMON::Checksum m_checkSum;
        COMMON::Dataset<ChecksumType> m_checkSums;

        IndexStats m_stat;

        std::shared_ptr<PersistentBuffer> m_wal;

        std::mutex m_runningLock;
        std::unordered_set<SizeType>m_splitList;

        Helper::Concurrent::ConcurrentMap<SizeType, SizeType> m_mergeList;
        std::shared_timed_mutex m_mergeListLock;

    public:
        ExtraDynamicSearcher(SPANN::Options& p_opt) {
            m_opt = &p_opt;
            m_metaDataSize = sizeof(int) + sizeof(uint8_t);
            m_vectorInfoSize = p_opt.m_dim * sizeof(ValueType) + m_metaDataSize;
            p_opt.m_postingPageLimit = max(p_opt.m_postingPageLimit, static_cast<int>((p_opt.m_postingVectorLimit * m_vectorInfoSize + PageSize - 1) / PageSize));
            p_opt.m_searchPostingPageLimit = p_opt.m_postingPageLimit;
            SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Setting index with posting page limit:%d\n", p_opt.m_postingPageLimit);
            m_postingSizeLimit = p_opt.m_postingPageLimit * PageSize / m_vectorInfoSize;
            m_bufferSizeLimit = p_opt.m_bufferLength * PageSize / m_vectorInfoSize;

            if(p_opt.m_storage == Storage::FILEIO) {
                SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "ExtraDynamicSearcher:UseFileIO\n");
                db.reset(new FileIO(p_opt));
                // m_fileIO is set here only (db is assigned only by this constructor), so it stays
                // equal to the FileIO behind db; it is null for every other storage.
                m_fileIO = static_cast<FileIO*>(db.get());
            }
            else {
                // Only the FILEIO backend is part of this tree: the SPDK and RocksDB Storage
                // values are refused here.
                SPTAGLIB_LOG(Helper::LogLevel::LL_Error,
                             "ExtraDynamicSearcher: only Storage=FILEIO is supported\n");
                return;
            }

            
            m_hardLatencyLimit = std::chrono::microseconds((int)(p_opt.m_latencyLimit) * 1000);
            m_mergeThreshold = p_opt.m_mergeThreshold;
            m_checkSum.Initialize(!p_opt.m_checksumCheck, 0, 0);

            // Workspace slot i uses AIO channel i; the channels after these are private to the LRU cache.
            int maxIOThreads = FileIO::WorkspaceChannels(p_opt);
            m_freeWorkSpaceIds.reset(new Helper::Concurrent::ConcurrentQueue<int>());
            for (int i = 0; i < maxIOThreads; i++) {
                m_freeWorkSpaceIds->push(i);
            }
            m_workspaceCount = maxIOThreads;
            SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Posting size limit: %d, search limit: %f, merge threshold: %d\n", m_postingSizeLimit, p_opt.m_latencyLimit, m_mergeThreshold);
        }

        ~ExtraDynamicSearcher() {}

        virtual bool Available() override
        {
            return db->Available();
        }

        //headCandidates: search data structrue for "vid" vector
        //headID: the head vector that stands for vid
        bool IsAssumptionBroken(VectorIndex* p_index, SizeType headID, ValueType* vector, SizeType vid)
        {
            COMMON::QueryResultSet<ValueType> headCandidates(vector, m_opt->m_reassignK);
            std::shared_ptr<std::uint8_t> rec_query;
            if (p_index->m_pQuantizer) {
                rec_query.reset((uint8_t*)ALIGN_ALLOC(p_index->m_pQuantizer->ReconstructSize()), [=](std::uint8_t* ptr) { ALIGN_FREE(ptr); });
                p_index->m_pQuantizer->ReconstructVector((const uint8_t*)headCandidates.GetTarget(), rec_query.get());
                headCandidates.SetTarget((ValueType*)(rec_query.get()), p_index->m_pQuantizer);
            }
            p_index->SearchIndex(headCandidates);
            int replicaCount = 0;
            BasicResult* queryResults = headCandidates.GetResults();
            std::vector<Edge> selections(static_cast<size_t>(m_opt->m_replicaCount));
            for (int i = 0; i < headCandidates.GetResultNum() && replicaCount < m_opt->m_replicaCount; ++i) {
                if (queryResults[i].VID == -1) {
                    break;
                }
                // RNG Check.
                bool rngAccpeted = true;
                for (int j = 0; j < replicaCount; ++j) {
                    float nnDist = p_index->ComputeDistanceBetweenStoredVectors(
                        p_index->GetSample(queryResults[i].VID),
                        p_index->GetSample(selections[j].node));
                    if (nnDist < queryResults[i].Dist) {
                        rngAccpeted = false;
                        break;
                    }
                }
                if (!rngAccpeted)
                    continue;

                selections[replicaCount].node = queryResults[i].VID;
                // SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "head:%d\n", queryResults[i].VID);
                if (selections[replicaCount].node == headID) return false;
                ++replicaCount;
            }
            return true;
        }

        //Measure that in "headID" posting list, how many vectors break their assumption
        int QuantifyAssumptionBroken(VectorIndex* p_index, SizeType headID, std::string& postingList, SizeType SplitHead, std::vector<SizeType>& newHeads, std::set<int>& brokenID, int topK = 0, float ratio = 1.0)
        {
            int assumptionBrokenNum = 0;
            int postVectorNum = postingList.size() / m_vectorInfoSize;
            uint8_t* postingP = reinterpret_cast<uint8_t*>(postingList.data());
            float minDist;
            float maxDist;
            float avgDist = 0;
            std::vector<float> distanceSet;

            for (int j = 0; j < postVectorNum; j++) {
                uint8_t* vectorId = postingP + j * m_vectorInfoSize;
                SizeType vid = *(reinterpret_cast<int*>(vectorId));
                uint8_t version = *(reinterpret_cast<uint8_t*>(vectorId + sizeof(int)));
                float_t dist = p_index->ComputeDistanceBetweenStoredVectors(reinterpret_cast<ValueType*>(vectorId + m_metaDataSize), p_index->GetSample(headID));
                // if (dist < Epsilon) SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "head found: vid: %d, head: %d\n", vid, headID);
                avgDist += dist;
                distanceSet.push_back(dist);
                if (m_versionMap->Deleted(vid) || m_versionMap->GetVersion(vid) != version) continue;
                
                if (brokenID.find(vid) == brokenID.end() && IsAssumptionBroken(p_index, headID, reinterpret_cast<ValueType*>(vectorId + m_metaDataSize), vid)) {
                    assumptionBrokenNum++;
                    brokenID.insert(vid);
                }
            }

            if (assumptionBrokenNum != 0) {
                std::sort(distanceSet.begin(), distanceSet.end());
                minDist = distanceSet[1];
                maxDist = distanceSet.back();
                // SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "distance: min: %f, max: %f, avg: %f, 50th: %f\n", minDist, maxDist, avgDist/postVectorNum, distanceSet[distanceSet.size() * 0.5]);
                // SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "assumption broken num: %d\n", assumptionBrokenNum);
                float_t splitDist = p_index->ComputeDistanceBetweenStoredVectors(p_index->GetSample(SplitHead), p_index->GetSample(headID));

                float_t headToNewHeadDist_1 = p_index->ComputeDistanceBetweenStoredVectors(p_index->GetSample(headID), p_index->GetSample(newHeads[0]));
                float_t headToNewHeadDist_2 = p_index->ComputeDistanceBetweenStoredVectors(p_index->GetSample(headID), p_index->GetSample(newHeads[1]));

                // SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "head to spilt head distance: %f/%d/%.2f\n", splitDist, topK, ratio);
                // SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "head to new head 1 distance: %f, to new head 2 distance: %f\n", headToNewHeadDist_1, headToNewHeadDist_2);
            }

            return assumptionBrokenNum;
        }

        int QuantifySplitCaseA(VectorIndex* p_index, std::vector<SizeType>& newHeads, std::vector<std::string>& postingLists, SizeType SplitHead, int split_order, std::set<int>& brokenID)
        {
            int assumptionBrokenNum = 0;
            assumptionBrokenNum += QuantifyAssumptionBroken(p_index, newHeads[0], postingLists[0], SplitHead, newHeads, brokenID);
            assumptionBrokenNum += QuantifyAssumptionBroken(p_index, newHeads[1], postingLists[1], SplitHead, newHeads, brokenID);
            int vectorNum = (postingLists[0].size() + postingLists[1].size()) / m_vectorInfoSize;
            SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "After Split%d, Top0 nearby posting lists, caseA : %d/%d\n", split_order, assumptionBrokenNum, vectorNum);
            return assumptionBrokenNum;
        }

        //Measure that around "headID", how many vectors break their assumption
        //"headID" is the head vector before split
        void QuantifySplitCaseB(ExtraWorkSpace* p_exWorkSpace, VectorIndex* p_index, SizeType headID, std::vector<SizeType>& newHeads, SizeType SplitHead, int split_order, int assumptionBrokenNum_top0, std::set<int>& brokenID)
        {
            COMMON::QueryResultSet<ValueType> nearbyHeads((ValueType*)(p_index->GetSample(headID)), m_opt->m_reassignK);
            std::shared_ptr<std::uint8_t> rec_query;
            if (p_index->m_pQuantizer) {
                rec_query.reset((uint8_t*)ALIGN_ALLOC(p_index->m_pQuantizer->ReconstructSize()), [=](std::uint8_t* ptr) { ALIGN_FREE(ptr); });
                p_index->m_pQuantizer->ReconstructVector((const uint8_t*)nearbyHeads.GetTarget(), rec_query.get());
                nearbyHeads.SetTarget((ValueType*)(rec_query.get()), p_index->m_pQuantizer);
            }
            p_index->SearchIndex(nearbyHeads);
            std::vector<std::string> postingLists;
            std::string postingList;
            BasicResult* queryResults = nearbyHeads.GetResults();
            int topk = 8;
            int assumptionBrokenNum = assumptionBrokenNum_top0;
            int assumptionBrokenNum_topK = assumptionBrokenNum_top0;
            int i;
            int containedHead = 0;
            if (assumptionBrokenNum_top0 != 0) containedHead++;
            int vectorNum = 0;
            float furthestDist = 0;
            for (i = 0; i < nearbyHeads.GetResultNum(); i++) {
                if (queryResults[i].VID == -1) {
                    break;
                }
                furthestDist = queryResults[i].Dist;
                if (i == topk) {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "After Split%d, Top%d nearby posting lists, caseB : %d in %d/%d\n", split_order, i, assumptionBrokenNum, containedHead, vectorNum);
                    topk *= 2;
                }
                if (queryResults[i].VID == newHeads[0] || queryResults[i].VID == newHeads[1]) continue;
                db->Get(queryResults[i].VID, &postingList, MaxTimeout, &(p_exWorkSpace->m_diskRequests));
                vectorNum += postingList.size() / m_vectorInfoSize;
                int tempNum = QuantifyAssumptionBroken(p_index, queryResults[i].VID, postingList, SplitHead, newHeads, brokenID, i, queryResults[i].Dist / queryResults[1].Dist);
                assumptionBrokenNum += tempNum;
                if (tempNum != 0) containedHead++;
            }
            SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "After Split%d, Top%d nearby posting lists, caseB : %d in %d/%d\n", split_order, i, assumptionBrokenNum, containedHead, vectorNum);
        }

        void QuantifySplit(ExtraWorkSpace* p_exWorkSpace, VectorIndex* p_index, SizeType headID, std::vector<std::string>& postingLists, std::vector<SizeType>& newHeads, SizeType SplitHead, int split_order)
        {
            std::set<int> brokenID;
            brokenID.clear();
            // SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Split Quantify: %d, head1:%d, head2:%d\n", split_order, newHeads[0], newHeads[1]);
            int assumptionBrokenNum = QuantifySplitCaseA(p_index, newHeads, postingLists, SplitHead, split_order, brokenID);
            QuantifySplitCaseB(p_exWorkSpace, p_index, headID, newHeads, SplitHead, split_order, assumptionBrokenNum, brokenID);
        }

        bool CheckIsNeedReassign(VectorIndex* p_index, std::vector<SizeType>& newHeads, ValueType* data, SizeType splitHead, float_t headToSplitHeadDist, float_t currentHeadDist, bool isInSplitHead, SizeType currentHead)
        {

            float_t splitHeadDist = p_index->ComputeDistanceBetweenStoredVectors(data, p_index->GetSample(splitHead));

            if (isInSplitHead) {
                if (splitHeadDist >= currentHeadDist) return false;
            }
            else {
                float_t newHeadDist_1 = p_index->ComputeDistanceBetweenStoredVectors(data, p_index->GetSample(newHeads[0]));
                float_t newHeadDist_2 = p_index->ComputeDistanceBetweenStoredVectors(data, p_index->GetSample(newHeads[1]));
                if (splitHeadDist <= newHeadDist_1 && splitHeadDist <= newHeadDist_2) return false;
                if (currentHeadDist <= newHeadDist_1 && currentHeadDist <= newHeadDist_2) return false;
            }
            return true;
        }

        inline void Serialize(char* ptr, SizeType VID, std::uint8_t version, const void* vector) {
            memcpy(ptr, &VID, sizeof(VID));
            memcpy(ptr + sizeof(VID), &version, sizeof(version));
            memcpy(ptr + m_metaDataSize, vector, m_vectorInfoSize - m_metaDataSize);
        }

        void CalculatePostingDistribution(VectorIndex* p_index)
        {
            int top = m_postingSizeLimit / 10 + 1;
            int page = m_opt->m_postingPageLimit + 1;
            std::vector<int> lengthDistribution(top, 0);
            std::vector<int> sizeDistribution(page + 2, 0);
            int deletedHead = 0;
            for (int i = 0; i < p_index->GetNumSamples(); i++) {
                if (!p_index->ContainSample(i)) deletedHead++;
                lengthDistribution[m_postingSizes.GetSize(i) / 10]++;
                int size = m_postingSizes.GetSize(i) * m_vectorInfoSize;
                if (size < PageSize) {
                    if (size < 512) sizeDistribution[0]++;
                    else if (size < 1024) sizeDistribution[1]++;
                    else sizeDistribution[2]++;
                }
                else {
                    sizeDistribution[size / PageSize + 2]++;
                }
            }
            SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Posting Length (Vector Num):\n");
            for (int i = 0; i < top; ++i)
            {
                SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "%d ~ %d: %d, \n", i * 10, (i + 1) * 10 - 1, lengthDistribution[i]);
            }
            SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Posting Length (Data Size):\n");
            for (int i = 0; i < page + 2; ++i)
            {
                if (i <= 2) {
                    if (i == 0) SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "0 ~ 512 B: %d, \n", sizeDistribution[0] - deletedHead);
                    else if (i == 1) SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "512 B ~ 1 KB: %d, \n", sizeDistribution[1]);
                    else SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "1 KB ~ 4 KB: %d, \n", sizeDistribution[2]);
                }
                else
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "%d ~ %d KB: %d, \n", (i - 2) * 4, (i - 1) * 4, sizeDistribution[i]);
            }
        }

        void PrintErrorInPosting(std::string &posting, SizeType headID)
        {
            SizeType postVectorNum = posting.size() / m_vectorInfoSize;
            uint8_t *vectorId = reinterpret_cast<uint8_t *>(posting.data());
            for (int j = 0; j < postVectorNum; j++, vectorId += m_vectorInfoSize)
            {
                SizeType VID = *((SizeType *)(vectorId));
                if (VID < 0 || VID >= m_versionMap->Count())
                {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error,
                                 "PrintErrorInPosting found wrong VID:%d in headID:%d (should be less than %d)\n", VID,
                                 headID, m_versionMap->Count());
                }
            }
        }

        // TODO
        ErrorCode RefineIndex(std::shared_ptr<VectorIndex>& p_index,
                              bool p_prereassign, std::vector<SizeType> *p_headmapping, std::vector<SizeType> *p_mapping) override
        {
            SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Begin RefineIndex\n");

            COMMON::PostingSizeRecord new_postingSizes;
            COMMON::Dataset<ChecksumType> new_checkSums;
            if (!p_prereassign)
            {
                new_postingSizes.Initialize(p_index->GetNumSamples() - p_index->GetNumDeleted(),
                            p_index->m_iDataBlockSize, p_index->m_iDataCapacity);
                new_checkSums.Initialize(p_index->GetNumSamples() - p_index->GetNumDeleted(), 1,
                                            p_index->m_iDataBlockSize, p_index->m_iDataCapacity);
            }
            std::atomic_bool doneReassign = false;
            Helper::Concurrent::ConcurrentSet<SizeType> mergelist;
            while (!doneReassign) {
                auto preReassignTimeBegin = std::chrono::high_resolution_clock::now();
                std::atomic<ErrorCode> finalcode = ErrorCode::Success;
                doneReassign = true;
                std::vector<std::thread> threads;
                std::atomic_int nextPostingID(0);
                int currentPostingNum = p_index->GetNumSamples();
                int limit = m_postingSizeLimit * m_opt->m_preReassignRatio;
                SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Batch PreReassign, Current PostingNum: %d, Current Limit: %d\n", currentPostingNum, limit);
                auto func = [&]()
                {
                    ErrorCode ret;
                    int index = 0;
                    ExtraWorkSpace workSpace;
                    InitWorkSpace(&workSpace);
                    while (true)
                    {
                        index = nextPostingID.fetch_add(1);
                        if (index < currentPostingNum)
                        {
                            if ((index & ((1 << 14) - 1)) == 0)
                            {
                                SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Sent %.2lf%%...\n", index * 100.0 / currentPostingNum);
                            }
                            if (p_prereassign)
                            {
                                if (m_postingSizes.GetSize(index) >= limit)
                                {
                                    doneReassign = false;
                                    Split(&workSpace, p_index.get(), index, false, p_prereassign);
                                }
                            }
                            else
                            {
                                if (!p_index->ContainSample(index))
                                    continue;

                                // ForceCompaction
                                std::string postingList;
                                if ((ret = db->Get(index, &postingList, MaxTimeout, &(workSpace.m_diskRequests))) !=
                                        ErrorCode::Success ||
                                    !m_checkSum.ValidateChecksum(postingList.c_str(), (int)(postingList.size()),
                                                                *m_checkSums[index]))
                                {
                                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error,
                                                 "RefineIndex failed to get posting %d, required size:%d, read size:%d "
                                                 "checksum issue:%d\n",
                                                 index, (int)(m_postingSizes.GetSize(index) * m_vectorInfoSize),
                                                 (int)(postingList.size()), (int)(ret == ErrorCode::Success));
                                    PrintErrorInPosting(postingList, index);
                                    finalcode = ErrorCode::Fail;
                                    //return;
                                }
                                SizeType postVectorNum = (SizeType)(postingList.size() / m_vectorInfoSize);
                                auto *postingP = reinterpret_cast<uint8_t *>(postingList.data());
                                uint8_t *vectorId = postingP;
                                int vectorCount = 0;
                                for (int j = 0; j < postVectorNum;
                                     j++, vectorId += m_vectorInfoSize)
                                {
                                    uint8_t version = *(vectorId + sizeof(SizeType));
                                    SizeType VID = *((SizeType *)(vectorId));

                                    if (m_versionMap->Deleted(VID) || m_versionMap->GetVersion(VID) != version)
                                        continue;

                                    *((SizeType *)(vectorId)) = (*p_mapping)[VID];
                                    if (j != vectorCount)
                                    {
                                        memcpy(postingP + vectorCount * m_vectorInfoSize, vectorId, m_vectorInfoSize);
                                    }
                                    vectorCount++;
                                }

                                if (vectorCount <= m_mergeThreshold) mergelist.insert(p_headmapping->at(index));

                                postingList.resize(vectorCount * m_vectorInfoSize);
                                if ((ret = db->Put(p_headmapping->at(index), postingList, MaxTimeout,
                                                       &(workSpace.m_diskRequests))) !=
                                    ErrorCode::Success)
                                {
                                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error,
                                                    "RefineIndex Failed to write back compacted posting\n");
                                    finalcode = ret;
                                    return;
                                }
                                new_postingSizes.UpdateSize(p_headmapping->at(index), vectorCount);
                                *new_checkSums[p_headmapping->at(index)] =
                                    m_checkSum.CalcChecksum(postingList.c_str(), (int)(postingList.size()));
                                if (m_opt->m_consistencyCheck && (ret = db->Check(p_headmapping->at(index), new_postingSizes.GetSize(p_headmapping->at(index)) * m_vectorInfoSize, nullptr)) != ErrorCode::Success)
                                {
                                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error,
                                                    "RefineIndex: Check failed after Put %d\n",
                                                    p_headmapping->at(index));
                                    finalcode = ret;
                                    return;
                                }
                            }
                        }
                        else
                        {
                            return;
                        }
                    }
                };
                for (int j = 0; j < m_opt->m_iSSDNumberOfThreads; j++) { threads.emplace_back(func); }
                for (auto& thread : threads) { thread.join(); }
                auto preReassignTimeEnd = std::chrono::high_resolution_clock::now();
                double elapsedSeconds = std::chrono::duration_cast<std::chrono::seconds>(preReassignTimeEnd - preReassignTimeBegin).count();
                SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "rebuild cost: %.2lf s\n", elapsedSeconds);

                if (finalcode != ErrorCode::Success)
                    return finalcode;

                if (p_prereassign)
                {
                    Checkpoint(m_opt->m_indexDirectory);
                    p_index->SaveIndex(m_opt->m_indexDirectory + FolderSep + m_opt->m_headIndexFolder);
                    CalculatePostingDistribution(p_index.get());
                }
                else
                {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Saving posting size\n");
                    std::string p_persistenRecord = m_opt->m_indexDirectory + FolderSep + m_opt->m_ssdInfoFile;
                    new_postingSizes.Save(p_persistenRecord);
                    std::string p_checksumPath = m_opt->m_indexDirectory + FolderSep + m_opt->m_checksumFile;
                    new_checkSums.Save(p_checksumPath);
                    db->Checkpoint(m_opt->m_indexDirectory);

                    if ((finalcode = m_postingSizes.Load(p_persistenRecord, p_index->m_iDataBlockSize,
                                                         p_index->m_iDataCapacity)) != ErrorCode::Success)
                        return finalcode;
                    if ((finalcode = m_checkSums.Load(p_checksumPath, p_index->m_iDataBlockSize,
                                                      p_index->m_iDataCapacity)) != ErrorCode::Success)
                        return finalcode;
                    
                    if ((finalcode = m_versionMap->Load(m_opt->m_indexDirectory + FolderSep + m_opt->m_deleteIDFile,
                                                        p_index->m_iDataBlockSize, p_index->m_iDataCapacity)) !=
                        ErrorCode::Success)
                        return finalcode;
                    if ((finalcode = m_vectorTranslateMap->Load(
                             m_opt->m_indexDirectory + FolderSep + m_opt->m_headIDFile, p_index->m_iDataBlockSize,
                             p_index->m_iDataCapacity)) != ErrorCode::Success)
                        return finalcode;
                    if ((finalcode =
                             VectorIndex::LoadIndex(m_opt->m_indexDirectory + FolderSep + m_opt->m_headIndexFolder,
                                                    p_index)) != ErrorCode::Success)
                        return finalcode;

                    if (mergelist.size() > 0)
                    {
                        for (SizeType pid : mergelist)
                        {
                            MergeAsync(p_index.get(), pid);
                        }
                        Checkpoint(m_opt->m_indexDirectory);
                        p_index->SaveIndex(m_opt->m_indexDirectory + FolderSep + m_opt->m_headIndexFolder);
                        m_vectorTranslateMap->Save(m_opt->m_indexDirectory + FolderSep + m_opt->m_headIDFile);
                    }
                }
                
                SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "SPFresh: ReWriting SSD Info\n");
            }
            return ErrorCode::Success;
        }
        
        ErrorCode Split(ExtraWorkSpace* p_exWorkSpace, VectorIndex* p_index, const SizeType headID, bool reassign = false, bool preReassign = false, bool requirelock = true)
        {
            auto splitBegin = std::chrono::high_resolution_clock::now();
            std::vector<SizeType> newHeadsID;
            std::vector<std::string> newPostingLists;
            ErrorCode ret;
            bool theSameHead = false;
            double elapsedMSeconds;
            {
                std::unique_lock<std::shared_timed_mutex> lock(m_rwLocks[headID], std::defer_lock);
                if (requirelock) lock.lock();

                int retry = 0;
             Retry:
                if (!p_index->ContainSample(headID)) return ErrorCode::Success;

                std::string postingList;
                auto splitGetBegin = std::chrono::high_resolution_clock::now();
                if ((ret=db->Get(headID, &postingList, MaxTimeout, &(p_exWorkSpace->m_diskRequests))) !=
                    ErrorCode::Success || !m_checkSum.ValidateChecksum(postingList.c_str(), (int)(postingList.size()), *m_checkSums[headID]))
                {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error,
                                 "Split fail to get oversized postings: key=%d required size=%d read size=%d checksum "
                                 "issue=%d\n",
                                 headID, (int)(m_postingSizes.GetSize(headID) * m_vectorInfoSize),
                                 (int)(postingList.size()), (int)(ret == ErrorCode::Success));
                    return ret;
                }
                auto splitGetEnd = std::chrono::high_resolution_clock::now();
                elapsedMSeconds = std::chrono::duration_cast<std::chrono::microseconds>(splitGetEnd - splitGetBegin).count();
                m_stat.m_getCost += elapsedMSeconds;
                // reinterpret postingList to vectors and IDs
                auto* postingP = reinterpret_cast<uint8_t*>(postingList.data());
                SizeType postVectorNum = (SizeType)(postingList.size() / m_vectorInfoSize);
               
                //SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "DEBUG: db get Posting %d successfully with length %d real length:%d vectorNum:%d\n", headID, (int)(postingList.size()), m_postingSizes.GetSize(headID), postVectorNum);
                COMMON::Dataset<ValueType> smallSample(postVectorNum, m_opt->m_dim, p_index->m_iDataBlockSize, p_index->m_iDataCapacity, (ValueType*)postingP, true, nullptr, m_metaDataSize, m_vectorInfoSize);
                //COMMON::Dataset<ValueType> smallSample(0, m_opt->m_dim, p_index->m_iDataBlockSize, p_index->m_iDataCapacity);  // smallSample[i] -> VID
                //std::vector<int> localIndicesInsert(postVectorNum);  // smallSample[i] = j <-> localindices[j] = i
                //std::vector<uint8_t> localIndicesInsertVersion(postVectorNum);
                std::vector<int> localIndices;
                localIndices.reserve(postVectorNum);
                uint8_t* vectorId = postingP;
                for (int j = 0; j < postVectorNum; j++, vectorId += m_vectorInfoSize)
                {
                    //LOG(Helper::LogLevel::LL_Info, "vector index/total:id: %d/%d:%d\n", j, m_postingSizes[headID].load(), *(reinterpret_cast<int*>(vectorId)));
                    uint8_t version = *(vectorId + sizeof(int));
                    int VID = *((int*)(vectorId));
                    if (VID < 0 || VID >= m_versionMap->Count())
                    {
                        if (retry < 3)
                        {
                            retry++;
                            goto Retry;
                        }
                        else
                        {
                            SPTAGLIB_LOG(Helper::LogLevel::LL_Error,
                                         "Split fail: Get posting %d fail after 3 times retries.\n", headID);
                            return ErrorCode::DiskIOFail;
                        }
                    }
                        
            //if (VID >= m_versionMap->Count()) SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "DEBUG: vector ID:%d total size:%d\n", VID, m_versionMap->Count());
                    if (m_versionMap->Deleted(VID) || m_versionMap->GetVersion(VID) != version) continue;

                    //localIndicesInsert[index] = VID;
                    //localIndicesInsertVersion[index] = version;
                    //smallSample.AddBatch(1, (ValueType*)(vectorId + m_metaDataSize));
                    localIndices.push_back(j);
                }
                // double gcEndTime = sw.getElapsedMs();
                // m_splitGcCost += gcEndTime;
        
                if (!preReassign && localIndices.size() < m_postingSizeLimit)
                {

                    //SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "DEBUG: in place or not prereassign & index < m_postingSizeLimit. GC begin...\n");
                    char* ptr = (char*)(postingList.c_str());
                    for (int j = 0; j < localIndices.size(); j++, ptr += m_vectorInfoSize)
                    {
                        if (j == localIndices[j]) continue;
                        memcpy(ptr, postingList.c_str() + localIndices[j] * m_vectorInfoSize, m_vectorInfoSize);
                        //Serialize(ptr, localIndicesInsert[j], localIndicesInsertVersion[j], smallSample[j]);
                    }
                    postingList.resize(localIndices.size() * m_vectorInfoSize);
                    if ((ret=db->Put(headID, postingList, MaxTimeout, &(p_exWorkSpace->m_diskRequests))) != ErrorCode::Success) {
                        SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Split Fail to write back postings\n");
                        return ret;
                    }
                    m_postingSizes.UpdateSize(headID, localIndices.size());
                    *m_checkSums[headID] = m_checkSum.CalcChecksum(postingList.c_str(), (int)(postingList.size()));
                    if (m_opt->m_consistencyCheck && (ret = db->Check(headID, m_postingSizes.GetSize(headID) * m_vectorInfoSize, nullptr)) != ErrorCode::Success)
                    {
                        SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Split: Check failed after Put %d\n", headID);
                        return ret;
                    }
                    m_stat.m_garbageNum++;
                    auto GCEnd = std::chrono::high_resolution_clock::now();
                    elapsedMSeconds = std::chrono::duration_cast<std::chrono::microseconds>(GCEnd - splitBegin).count();
                    m_stat.m_garbageCost += elapsedMSeconds;
                    {
                        std::lock_guard<std::mutex> tmplock(m_runningLock);
                        // SPTAGLIB_LOG(Helper::LogLevel::LL_Info,"erase: %d\n", headID);
                        m_splitList.erase(headID);
                    }
                    //SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "GC triggered: %d, new length: %d\n", headID, index);
                    return ErrorCode::Success;
                }

                auto clusterBegin = std::chrono::high_resolution_clock::now();
                // k = 2, maybe we can change the split number, now it is fixed
                SPTAG::COMMON::KmeansArgs<ValueType> args(2, smallSample.C(), (SizeType)localIndices.size(), 1, p_index->GetDistCalcMethod(), p_index->m_pQuantizer);
                std::shuffle(localIndices.begin(), localIndices.end(), std::mt19937(std::random_device()()));

                int numClusters = SPTAG::COMMON::KmeansClustering(smallSample, localIndices, 0, (SizeType)localIndices.size(), args, 1000, 100.0F, false, nullptr);

                auto clusterEnd = std::chrono::high_resolution_clock::now();
                elapsedMSeconds = std::chrono::duration_cast<std::chrono::microseconds>(clusterEnd - clusterBegin).count();
                m_stat.m_clusteringCost += elapsedMSeconds;
                // int numClusters = ClusteringSPFresh(smallSample, localIndices, 0, localIndices.size(), args, 10, false, m_opt->m_virtualHead);
                if (numClusters <= 1)
                {
                    int cut = 1;
                    if (m_opt->m_oneClusterCutMax) cut = m_postingSizeLimit;
                    std::string newpostingList(cut * m_vectorInfoSize, '\0');
                    char* ptr = (char*)(newpostingList.c_str());
                    float totaldist = 0.0f;
                    for (int j = 0; j < cut; j++, ptr += m_vectorInfoSize)
                    {
                        totaldist += p_index->ComputeDistanceBetweenStoredVectors(ptr + m_metaDataSize, args.centers);
                        memcpy(ptr, postingList.c_str() + localIndices[j] * m_vectorInfoSize, m_vectorInfoSize);
                        //Serialize(ptr, localIndicesInsert[j], localIndicesInsertVersion[j], smallSample[j]);
                    }
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Cluserting Failed (The same vector), Cluster total dist:%f Only Keep %d vectors.\n", totaldist, cut);
                   
                    if ((ret=db->Put(headID, newpostingList, MaxTimeout, &(p_exWorkSpace->m_diskRequests))) != ErrorCode::Success) {
                        SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Split fail to override postings cut to limit\n");
                        return ret;
                    }
                    m_postingSizes.UpdateSize(headID, cut);
                    *m_checkSums[headID] =
                        m_checkSum.CalcChecksum(newpostingList.c_str(), (int)(newpostingList.size()));
                    if (m_opt->m_consistencyCheck && (ret = db->Check(headID, m_postingSizes.GetSize(headID) * m_vectorInfoSize, nullptr)) != ErrorCode::Success)
                    {
                        SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Split: Consolidate Check failed after Put %d\n", headID);
                        return ret;
                    }
                    {
                        std::lock_guard<std::mutex> tmplock(m_runningLock);
                        m_splitList.erase(headID);
                    }
                    return ErrorCode::Success;
                }

                long long newHeadVID = -1;
                int first = 0;                
                newPostingLists.resize(2);
                for (int k = 0; k < 2; k++) {
                    if (args.counts[k] == 0)    continue;
                    
                    newPostingLists[k].resize(args.counts[k] * m_vectorInfoSize);
                    char* ptr = (char*)(newPostingLists[k].c_str());
                    for (int j = 0; j < args.counts[k]; j++, ptr += m_vectorInfoSize)
                    {
                        memcpy(ptr, postingList.c_str() + localIndices[first + j] * m_vectorInfoSize, m_vectorInfoSize);
                        //Serialize(ptr, localIndicesInsert[localIndices[first + j]], localIndicesInsertVersion[localIndices[first + j]], smallSample[localIndices[first + j]]);
                    }
                    if (!theSameHead && p_index->ComputeDistanceBetweenStoredVectors(args.centers + k * args._D, p_index->GetSample(headID)) < Epsilon) {
                        newHeadsID.push_back(headID);
                        newHeadVID = headID;
                        theSameHead = true;
                        auto splitPutBegin = std::chrono::high_resolution_clock::now();
                        if (!preReassign && (ret=db->Put(newHeadVID, newPostingLists[k], MaxTimeout, &(p_exWorkSpace->m_diskRequests))) != ErrorCode::Success) {
                            SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Fail to override postings\n");
                            return ret;
                        }
                        m_postingSizes.UpdateSize(newHeadVID, args.counts[k]);
                        *m_checkSums[newHeadVID] =
                            m_checkSum.CalcChecksum(newPostingLists[k].c_str(), (int)(newPostingLists[k].size()));
                        if (m_opt->m_consistencyCheck && (ret = db->Check(newHeadVID, m_postingSizes.GetSize(newHeadVID) * m_vectorInfoSize, nullptr)) != ErrorCode::Success)
                        {
                            SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Split: Cluster Write Check failed after Put %d\n", newHeadVID);
                            return ret;
                        }
                        auto splitPutEnd = std::chrono::high_resolution_clock::now();
                        elapsedMSeconds = std::chrono::duration_cast<std::chrono::microseconds>(splitPutEnd - splitPutBegin).count();
                        m_stat.m_putCost += elapsedMSeconds;
                        m_stat.m_theSameHeadNum++;
                    }
                    else {
                        int begin, end = 0;
                        p_index->AddIndexId(args.centers + k * args._D, 1, m_opt->m_dim, begin, end);
                        {
                            std::lock_guard<std::mutex> tmplock(m_runningLock);
                            m_vectorTranslateMap->AddBatch(1);
                        }
                        if (m_opt->m_excludehead)
                        {
                            SizeType VID = *((SizeType*)(postingP + args.clusterIdx[k] * m_vectorInfoSize));
                            uint8_t version = *((uint8_t*)(postingP + args.clusterIdx[k] * m_vectorInfoSize + sizeof(SizeType)));
                            *(m_vectorTranslateMap->At(begin)) = VID;
                            m_versionMap->IncVersion(VID, &version);
                        }
                        else
                        {
                            *(m_vectorTranslateMap->At(begin)) = MaxSize;
                        }
                        newHeadVID = begin;
                        newHeadsID.push_back(begin);
                        auto splitPutBegin = std::chrono::high_resolution_clock::now();
                        if (!preReassign && (ret=db->Put(newHeadVID, newPostingLists[k], MaxTimeout, &(p_exWorkSpace->m_diskRequests))) != ErrorCode::Success) {
                            SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Fail to add new postings\n");
                            return ret;
                        }                        
                        auto splitPutEnd = std::chrono::high_resolution_clock::now();
                        elapsedMSeconds = std::chrono::duration_cast<std::chrono::microseconds>(splitPutEnd - splitPutBegin).count();
                        m_stat.m_putCost += elapsedMSeconds;

                        std::lock_guard<std::mutex> tmplock(m_dataAddLock);
                        if (m_postingSizes.AddBatch(1) == ErrorCode::MemoryOverFlow || m_checkSums.AddBatch(1) == ErrorCode::MemoryOverFlow)
                        {
                            SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "MemoryOverFlow: NnewHeadVID: %d, Map Size:%d\n",
                                         newHeadVID, m_postingSizes.BufferSize());
                            return ErrorCode::MemoryOverFlow;
                        }
                        m_postingSizes.UpdateSize(newHeadVID, args.counts[k]);
                        *m_checkSums[newHeadVID] =
                            m_checkSum.CalcChecksum(newPostingLists[k].c_str(), (int)(newPostingLists[k].size()));
                        if (m_opt->m_consistencyCheck && (ret = db->Check(newHeadVID, m_postingSizes.GetSize(newHeadVID) * m_vectorInfoSize, nullptr)) != ErrorCode::Success)
                        {
                            SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Split: Cluster Write Check failed after Put %d\n", newHeadVID);
                            return ret;
                        }
                         
                        auto updateHeadBegin = std::chrono::high_resolution_clock::now();
                        p_index->AddIndexIdx(begin, end);
                        auto updateHeadEnd = std::chrono::high_resolution_clock::now();
                        elapsedMSeconds = std::chrono::duration_cast<std::chrono::milliseconds>(updateHeadEnd - updateHeadBegin).count();
                        m_stat.m_updateHeadCost += elapsedMSeconds;
                    }
                    //SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Head id: %d split into : %d, length: %d\n", headID, newHeadVID, args.counts[k]);
                    first += args.counts[k];
                }
                if (!theSameHead) {
                    p_index->DeleteIndex(headID);
                    m_postingSizes.UpdateSize(headID, 0);
                    *m_checkSums[headID] = 0;
                    if ((ret=db->Delete(headID)) != ErrorCode::Success)
                    {
                        SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Fail to delete old posting in Split\n");
                        return ret;
                    }
                }
            }
            {
                std::lock_guard<std::mutex> tmplock(m_runningLock);
                //SPTAGLIB_LOG(Helper::LogLevel::LL_Info,"erase: %d\n", headID);
                m_splitList.erase(headID);
            }
            m_stat.m_splitNum++;
            if (reassign) {
                auto reassignScanBegin = std::chrono::high_resolution_clock::now();

                CollectReAssign(p_exWorkSpace, p_index, headID, newPostingLists, newHeadsID, theSameHead);

                auto reassignScanEnd = std::chrono::high_resolution_clock::now();
                elapsedMSeconds = std::chrono::duration_cast<std::chrono::milliseconds>(reassignScanEnd - reassignScanBegin).count();

                m_stat.m_reassignScanCost += elapsedMSeconds;
            }
            auto splitEnd = std::chrono::high_resolution_clock::now();
            elapsedMSeconds = std::chrono::duration_cast<std::chrono::milliseconds>(splitEnd - splitBegin).count();
            m_stat.m_splitCost += elapsedMSeconds;
            return ErrorCode::Success;
        }

        ErrorCode MergePostings(ExtraWorkSpace *p_exWorkSpace, VectorIndex* p_index, SizeType headID, bool reassign = false)
        {
            {
                if (!m_mergeLock.try_lock()) {
                    auto* curJob = new MergeAsyncJob(p_index, this, headID, reassign, nullptr);
                    m_splitThreadPool->add(curJob);
                    return ErrorCode::Success;
                }
                std::unique_lock<std::shared_timed_mutex> lock(m_rwLocks[headID]);

                if (!p_index->ContainSample(headID)) {
                    m_mergeLock.unlock();
                    return ErrorCode::Success;
                }

                std::string mergedPostingList;
                std::set<SizeType> vectorIdSet;

                std::string currentPostingList;
                ErrorCode ret;
                if ((ret = db->Get(headID, &currentPostingList, MaxTimeout, &(p_exWorkSpace->m_diskRequests))) !=
                        ErrorCode::Success ||
                    !m_checkSum.ValidateChecksum(currentPostingList.c_str(), (int)(currentPostingList.size()), *m_checkSums[headID]))
                {
                    SPTAGLIB_LOG(
                        Helper::LogLevel::LL_Error,
                        "Fail to get original merge postings: %d, required size:%d, get size:%d, checksum issue:%d\n",
                        headID, (int)(m_postingSizes.GetSize(headID) * m_vectorInfoSize),
                        (int)(currentPostingList.size()), (int)(ret == ErrorCode::Success));
                    PrintErrorInPosting(currentPostingList, headID);
                    m_mergeLock.unlock();
                    return ret;
                }

                auto* postingP = reinterpret_cast<uint8_t*>(currentPostingList.data());
                size_t postVectorNum = currentPostingList.size() / m_vectorInfoSize;
                int currentLength = 0;
                uint8_t* vectorId = postingP;
                for (int j = 0; j < postVectorNum; j++, vectorId += m_vectorInfoSize)
                {
                    int VID = *((int*)(vectorId));
                    uint8_t version = *(vectorId + sizeof(int));
                    if (m_versionMap->Deleted(VID) || m_versionMap->GetVersion(VID) != version) continue;
                    vectorIdSet.insert(VID);
                    mergedPostingList += currentPostingList.substr(j * m_vectorInfoSize, m_vectorInfoSize);
                    currentLength++;
                }
                int totalLength = currentLength;

                if (currentLength > m_mergeThreshold)
                {
                    if ((ret=db->Put(headID, mergedPostingList, MaxTimeout, &(p_exWorkSpace->m_diskRequests))) != ErrorCode::Success) {
                        SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Merge Fail to write back postings\n");
                        m_mergeLock.unlock();
                        return ret;
                    }

                    m_postingSizes.UpdateSize(headID, currentLength);
                    *m_checkSums[headID] =
                        m_checkSum.CalcChecksum(mergedPostingList.c_str(), (int)(mergedPostingList.size()));

                    if (m_opt->m_consistencyCheck && (ret = db->Check(headID, m_postingSizes.GetSize(headID) * m_vectorInfoSize, nullptr)) != ErrorCode::Success)
                    {
                        SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Merge: Check failed after Put %d\n", headID);
                        m_mergeLock.unlock();
                        return ret;
                    }
                    {
                        std::unique_lock<std::shared_timed_mutex> lock(m_mergeListLock);
                        m_mergeList.unsafe_erase(headID);
                    }
                    m_mergeLock.unlock();
                    return ErrorCode::Success;
                }

                COMMON::QueryResultSet<ValueType> queryResults((ValueType*)(p_index->GetSample(headID)), m_opt->m_internalResultNum);
                std::shared_ptr<std::uint8_t> rec_query;
                if (p_index->m_pQuantizer) {
                    rec_query.reset((uint8_t*)ALIGN_ALLOC(p_index->m_pQuantizer->ReconstructSize()), [=](std::uint8_t* ptr) { ALIGN_FREE(ptr); });
                    p_index->m_pQuantizer->ReconstructVector((const uint8_t*)queryResults.GetTarget(), rec_query.get());
                    queryResults.SetTarget((ValueType*)(rec_query.get()), p_index->m_pQuantizer);
                }
                p_index->SearchIndex(queryResults);

                std::string nextPostingList;
                for (int i = 1; i < queryResults.GetResultNum(); ++i)
                {
                    BasicResult* queryResult = queryResults.GetResult(i);
                    int nextLength = m_postingSizes.GetSize(queryResult->VID);
                    bool listContains = false;
                    {
                        std::shared_lock<std::shared_timed_mutex> anotherLock(m_mergeListLock);
                        listContains = (m_mergeList.find(queryResult->VID) != m_mergeList.end());
                    }
                    if (currentLength + nextLength < m_postingSizeLimit && !listContains)
                    {
                        {
                            std::unique_lock<std::shared_timed_mutex> anotherLock(m_rwLocks[queryResult->VID], std::defer_lock);
                            // SPTAGLIB_LOG(Helper::LogLevel::LL_Info,"Locked: %d, to be lock: %d\n", headID, queryResult->VID);
                            if (m_rwLocks.hash_func(queryResult->VID) != m_rwLocks.hash_func(headID)) anotherLock.lock();
                            if (!p_index->ContainSample(queryResult->VID)) continue;
                            if ((ret=db->Get(queryResult->VID, &nextPostingList, MaxTimeout, &(p_exWorkSpace->m_diskRequests))) != ErrorCode::Success || 
                                !m_checkSum.ValidateChecksum(nextPostingList.c_str(), (int)(nextPostingList.size()), *m_checkSums[queryResult->VID])) {
                                SPTAGLIB_LOG(Helper::LogLevel::LL_Error,
                                             "Fail to get to be merged postings: %d, required size:%d get size:%d, "
                                             "checksum issue:%d\n",
                                             queryResult->VID,
                                             (int)(m_postingSizes.GetSize(queryResult->VID) * m_vectorInfoSize),
                                             (int)(nextPostingList.size()), (int)(ret == ErrorCode::Success));
                                PrintErrorInPosting(nextPostingList, queryResult->VID);
                                m_mergeLock.unlock();
                                return ret;
                            }
                            postingP = reinterpret_cast<uint8_t*>(nextPostingList.data());
                            postVectorNum = nextPostingList.size() / m_vectorInfoSize;
                            nextLength = 0;
                            vectorId = postingP;
                            for (int j = 0; j < postVectorNum; j++, vectorId += m_vectorInfoSize)
                            {
                                int VID = *((int*)(vectorId));
                                uint8_t version = *(vectorId + sizeof(int));
                                if (m_versionMap->Deleted(VID) || m_versionMap->GetVersion(VID) != version) continue;
                                if (vectorIdSet.find(VID) == vectorIdSet.end()) {
                                    mergedPostingList += nextPostingList.substr(j * m_vectorInfoSize, m_vectorInfoSize);
                                    totalLength++;
                                }
                                nextLength++;
                            }
                            if (currentLength > nextLength) 
                            {
                                p_index->DeleteIndex(queryResult->VID);
                                if ((ret=db->Put(headID, mergedPostingList, MaxTimeout, &(p_exWorkSpace->m_diskRequests))) != ErrorCode::Success) {
                                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "MergePostings fail to override postings after merge\n");
                                    m_mergeLock.unlock();
                                    return ret;
                                }
                                m_postingSizes.UpdateSize(queryResult->VID, 0);
                                *m_checkSums[queryResult->VID] = 0;
                                m_postingSizes.UpdateSize(headID, totalLength);
                                *m_checkSums[headID] =
                                    m_checkSum.CalcChecksum(mergedPostingList.c_str(), (int)(mergedPostingList.size()));
                                if (m_opt->m_consistencyCheck && (ret = db->Check(headID, m_postingSizes.GetSize(headID) * m_vectorInfoSize, nullptr)) != ErrorCode::Success)
                                {
                                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "MergePostings fail to check old posting %d in Merge\n", headID);
                                    m_mergeLock.unlock();
                                    return ret;
                                }
                                if ((ret=db->Delete(queryResult->VID)) != ErrorCode::Success)
                                {
                                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Fail to delete old posting in Merge\n");
                                    m_mergeLock.unlock();
                                    return ret;
                                }
                            } else
                            {
                                p_index->DeleteIndex(headID);
                                if ((ret=db->Put(queryResult->VID, mergedPostingList, MaxTimeout, &(p_exWorkSpace->m_diskRequests))) != ErrorCode::Success) {
                                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "MergePostings fail to override postings after merge\n");
                                    m_mergeLock.unlock();
                                    return ret;
                                }
                                m_postingSizes.UpdateSize(queryResult->VID, totalLength);
                                *m_checkSums[queryResult->VID] =
                                    m_checkSum.CalcChecksum(mergedPostingList.c_str(), (int)(mergedPostingList.size()));
                                m_postingSizes.UpdateSize(headID, 0);
                                *m_checkSums[headID] = 0;
                                if (m_opt->m_consistencyCheck && (ret = db->Check(queryResult->VID, m_postingSizes.GetSize(queryResult->VID) * m_vectorInfoSize, nullptr)) != ErrorCode::Success)
                                {
                                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "MergePostings fail to check nearby posting %d in Merge\n", queryResult->VID);
                                    m_mergeLock.unlock();
                                    return ret;
                                }
                                if ((ret = db->Delete(headID)) != ErrorCode::Success)
                                {
                                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Fail to delete old posting in Merge\n");
                                    m_mergeLock.unlock();
                                    return ret;
                                }
                            }
                            if (m_rwLocks.hash_func(queryResult->VID) != m_rwLocks.hash_func(headID)) anotherLock.unlock();
                        }

                        // SPTAGLIB_LOG(Helper::LogLevel::LL_Info,"Release: %d, Release: %d\n", headID, queryResult->VID);
                        lock.unlock();
                        m_mergeLock.unlock();

                        if (reassign) 
                        {
                            SizeType deletedHead = -1;
                            /* ReAssign */
                            if (currentLength > nextLength) 
                            {
                                /* ReAssign queryResult->VID*/
                                postingP = reinterpret_cast<uint8_t*>(nextPostingList.data());
                                for (int j = 0; j < nextLength; j++) {
                                    uint8_t* vectorId = postingP + j * m_vectorInfoSize;
                                    // SizeType vid = *(reinterpret_cast<SizeType*>(vectorId));
                                    ValueType* vector = reinterpret_cast<ValueType*>(vectorId + m_metaDataSize);
                                    float origin_dist = p_index->ComputeDistanceBetweenStoredVectors(p_index->GetSample(queryResult->VID), vector);
                                    float current_dist = p_index->ComputeDistanceBetweenStoredVectors(p_index->GetSample(headID), vector);
                                    if (current_dist > origin_dist)
                                        ReassignAsync(p_index, std::make_shared<std::string>((char*)vectorId, m_vectorInfoSize), headID);
                                }
                                deletedHead = queryResult->VID;
                            } else
                            {
                                /* ReAssign headID*/
                                postingP = reinterpret_cast<uint8_t*>(currentPostingList.data());
                                for (int j = 0; j < currentLength; j++) {
                                    uint8_t* vectorId = postingP + j * m_vectorInfoSize;
                                    // SizeType vid = *(reinterpret_cast<SizeType*>(vectorId));
                                    ValueType* vector = reinterpret_cast<ValueType*>(vectorId + m_metaDataSize);
                                    float origin_dist = p_index->ComputeDistanceBetweenStoredVectors(p_index->GetSample(headID), vector);
                                    float current_dist = p_index->ComputeDistanceBetweenStoredVectors(p_index->GetSample(queryResult->VID), vector);
                                    if (current_dist > origin_dist)
                                        ReassignAsync(p_index, std::make_shared<std::string>((char*)vectorId, m_vectorInfoSize), queryResult->VID);
                                }
                                deletedHead = headID;
                            }

                            if (m_opt->m_excludehead)
                            {
                                SizeType vid = (SizeType)(*(m_vectorTranslateMap->At(deletedHead)));
                                if (vid != MaxSize && !m_versionMap->Deleted(vid))
                                {
                                    std::shared_ptr<std::string> vectorinfo =
                                        std::make_shared<std::string>(m_vectorInfoSize, ' ');
                                    Serialize(vectorinfo->data(), vid, m_versionMap->GetVersion(vid),
                                              p_index->GetSample(deletedHead));
                                    ReassignAsync(p_index, vectorinfo, -1);
                                }
                            }
                        }

                        {
                            std::unique_lock<std::shared_timed_mutex> lock(m_mergeListLock);
                            m_mergeList.unsafe_erase(headID);
                        }
                        m_stat.m_mergeNum++;

                        return ErrorCode::Success;
                    }
                }
                mergedPostingList.resize(currentLength * m_vectorInfoSize);
                if ((ret=db->Put(headID, mergedPostingList, MaxTimeout, &(p_exWorkSpace->m_diskRequests))) != ErrorCode::Success) {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Merge Fail to write back postings\n");
                    return ret;
                }

                m_postingSizes.UpdateSize(headID, currentLength);
                *m_checkSums[headID] =
                    m_checkSum.CalcChecksum(mergedPostingList.c_str(), (int)(mergedPostingList.size()));

                if (m_opt->m_consistencyCheck && (ret = db->Check(headID, m_postingSizes.GetSize(headID) * m_vectorInfoSize, nullptr)) != ErrorCode::Success)
                {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Merge: Check failed after put original posting %d\n", headID);
                    return ret;
                }
                {
                    std::unique_lock<std::shared_timed_mutex> lock(m_mergeListLock);
                    m_mergeList.unsafe_erase(headID);
                }
                m_mergeLock.unlock();
            }
            return ErrorCode::Success;
        }

        inline void SplitAsync(VectorIndex* p_index, SizeType headID, std::function<void()> p_callback = nullptr)
        {
            // SPTAGLIB_LOG(Helper::LogLevel::LL_Info,"Into SplitAsync, current headID: %d, size: %d\n", headID, m_postingSizes.GetSize(headID));
            // tbb::concurrent_hash_map<SizeType, SizeType>::const_accessor headIDAccessor;
            // if (m_splitList.find(headIDAccessor, headID)) {
            //     return;
            // }
            // tbb::concurrent_hash_map<SizeType, SizeType>::value_type workPair(headID, headID);
            // m_splitList.insert(workPair);
            {
                std::lock_guard<std::mutex> tmplock(m_runningLock);

                if (m_splitList.find(headID) != m_splitList.end()) {
                    // SPTAGLIB_LOG(Helper::LogLevel::LL_Info,"Already in queue\n");
                    return;
                }
                m_splitList.insert(headID);
            }

            auto* curJob = new SplitAsyncJob(p_index, this, headID, m_opt->m_disableReassign, p_callback);
            m_splitThreadPool->add(curJob);
            // SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Add to thread pool\n");
        }

        inline void MergeAsync(VectorIndex* p_index, SizeType headID, std::function<void()> p_callback = nullptr)
        {
            Helper::Concurrent::ConcurrentMap<SizeType, SizeType>::value_type workPair(headID, headID);
            {
                std::shared_lock<std::shared_timed_mutex> lock(m_mergeListLock);
                auto res = m_mergeList.insert(workPair);
                if (!res.second)
                {
                    // Already in queue
                    return;
                }
            }

            auto* curJob = new MergeAsyncJob(p_index, this, headID, m_opt->m_disableReassign, p_callback);
            m_splitThreadPool->add(curJob);
        }

        inline void ReassignAsync(VectorIndex* p_index, std::shared_ptr<std::string> vectorInfo, SizeType HeadPrev, std::function<void()> p_callback = nullptr)
        {
            auto* curJob = new ReassignAsyncJob(p_index, this, std::move(vectorInfo), HeadPrev, p_callback);
            m_splitThreadPool->add(curJob);
        }

        ErrorCode CollectReAssign(ExtraWorkSpace *p_exWorkSpace, VectorIndex *p_index, SizeType headID,
                                  std::vector<std::string> &postingLists, std::vector<SizeType> &newHeadsID,
                                  bool theSameHead)
        {
            auto headVector = reinterpret_cast<const ValueType*>(p_index->GetSample(headID));
            if (m_opt->m_excludehead && !theSameHead)
            {
                SizeType vid = (SizeType)(*(m_vectorTranslateMap->At(headID)));
                if (vid != MaxSize && !m_versionMap->Deleted(vid))
                {
                    std::shared_ptr<std::string> vectorinfo = std::make_shared<std::string>(m_vectorInfoSize, ' ');
                    Serialize(vectorinfo->data(), vid, m_versionMap->GetVersion(vid), headVector);
                    ReassignAsync(p_index, vectorinfo, -1);
                }
            }
            std::vector<float> newHeadsDist;
            std::set<SizeType> reAssignVectorsTopK;
            newHeadsDist.push_back(p_index->ComputeDistanceBetweenStoredVectors(p_index->GetSample(headID), p_index->GetSample(newHeadsID[0])));
            newHeadsDist.push_back(p_index->ComputeDistanceBetweenStoredVectors(p_index->GetSample(headID), p_index->GetSample(newHeadsID[1])));
            for (int i = 0; i < postingLists.size(); i++) {
                auto& postingList = postingLists[i];
                size_t postVectorNum = postingList.size() / m_vectorInfoSize;
                auto* postingP = reinterpret_cast<uint8_t*>(postingList.data());
                for (int j = 0; j < postVectorNum; j++) {
                    uint8_t* vectorId = postingP + j * m_vectorInfoSize;
                    SizeType vid = *(reinterpret_cast<SizeType*>(vectorId));
                    // SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "VID: %d, Head: %d\n", vid, newHeadsID[i]);
                    uint8_t version = *(reinterpret_cast<uint8_t*>(vectorId + sizeof(int)));
                    ValueType* vector = reinterpret_cast<ValueType*>(vectorId + m_metaDataSize);
                    if (reAssignVectorsTopK.find(vid) == reAssignVectorsTopK.end() && !m_versionMap->Deleted(vid) && m_versionMap->GetVersion(vid) == version) {
                        m_stat.m_reAssignScanNum++;
                        float dist = p_index->ComputeDistanceBetweenStoredVectors(p_index->GetSample(newHeadsID[i]), vector);
                        if (CheckIsNeedReassign(p_index, newHeadsID, vector, headID, newHeadsDist[i], dist, true, newHeadsID[i])) {
                            ReassignAsync(p_index, std::make_shared<std::string>((char*)vectorId, m_vectorInfoSize), newHeadsID[i]);
                            reAssignVectorsTopK.insert(vid);
                        }
                    }
                }
            }
            if (m_opt->m_reassignK > 0) {
                std::vector<SizeType> HeadPrevTopK;
                newHeadsDist.clear();
                newHeadsDist.resize(0);
                COMMON::QueryResultSet<ValueType> nearbyHeads((ValueType*)headVector, m_opt->m_reassignK);
                std::shared_ptr<std::uint8_t> rec_query;
                if (p_index->m_pQuantizer) {
                    rec_query.reset((uint8_t*)ALIGN_ALLOC(p_index->m_pQuantizer->ReconstructSize()), [=](std::uint8_t* ptr) { ALIGN_FREE(ptr); });
                    p_index->m_pQuantizer->ReconstructVector((const uint8_t*)nearbyHeads.GetTarget(), rec_query.get());
                    nearbyHeads.SetTarget((ValueType*)(rec_query.get()), p_index->m_pQuantizer);
                }
                p_index->SearchIndex(nearbyHeads);
                BasicResult* queryResults = nearbyHeads.GetResults();
                for (int i = 0; i < nearbyHeads.GetResultNum(); i++) {
                    auto vid = queryResults[i].VID;
                    if (vid == -1) break;

                    if (find(newHeadsID.begin(), newHeadsID.end(), vid) == newHeadsID.end()) {
                        HeadPrevTopK.push_back(vid);
                        newHeadsID.push_back(vid);
                        newHeadsDist.push_back(queryResults[i].Dist);
                    }
                }
                auto reassignScanIOBegin = std::chrono::high_resolution_clock::now();
                ErrorCode ret;
                if ((ret = db->MultiGet(HeadPrevTopK, p_exWorkSpace->m_pageBuffers, m_hardLatencyLimit,
                                        &(p_exWorkSpace->m_diskRequests))) != ErrorCode::Success ||
                    !ValidatePostings(HeadPrevTopK, p_exWorkSpace->m_pageBuffers))
                {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "ReAssign can't get all the near postings\n");
                    return ret;
                }

                auto reassignScanIOEnd = std::chrono::high_resolution_clock::now();
                auto elapsedMSeconds = std::chrono::duration_cast<std::chrono::microseconds>(reassignScanIOEnd - reassignScanIOBegin).count();
                m_stat.m_reassignScanIOCost += elapsedMSeconds;

                for (int i = 0; i < HeadPrevTopK.size(); i++)
                {
                    auto &buffer = (p_exWorkSpace->m_pageBuffers[i]);
                    size_t postVectorNum = (int)(buffer.GetAvailableSize() / m_vectorInfoSize);
                    auto *postingP = buffer.GetBuffer();
                    for (int j = 0; j < postVectorNum; j++) {
                        uint8_t* vectorId = postingP + j * m_vectorInfoSize;
                        SizeType vid = *(reinterpret_cast<SizeType*>(vectorId));
                        // SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "%d: VID: %d, Head: %d, size:%d/%d\n", i, vid, HeadPrevTopK[i], postingLists.size(), HeadPrevTopK.size());
                        uint8_t version = *(reinterpret_cast<uint8_t*>(vectorId + sizeof(SizeType)));
                        ValueType* vector = reinterpret_cast<ValueType*>(vectorId + m_metaDataSize);
                        if (reAssignVectorsTopK.find(vid) == reAssignVectorsTopK.end() && !m_versionMap->Deleted(vid) && m_versionMap->GetVersion(vid) == version) {
                            m_stat.m_reAssignScanNum++;
                            float dist = p_index->ComputeDistanceBetweenStoredVectors(p_index->GetSample(HeadPrevTopK[i]), vector);
                            if (CheckIsNeedReassign(p_index, newHeadsID, vector, headID, newHeadsDist[i], dist, false, HeadPrevTopK[i])) {
                                ReassignAsync(p_index, std::make_shared<std::string>((char*)vectorId, m_vectorInfoSize), HeadPrevTopK[i]);
                                reAssignVectorsTopK.insert(vid);
                            }
                        }
                    }
                }
            }
            return ErrorCode::Success;
        }

        bool RNGSelection(std::vector<Edge>& selections, ValueType* queryVector, VectorIndex* p_index, SizeType p_fullID, int& replicaCount, int checkHeadID = -1)
        {
            COMMON::QueryResultSet<ValueType> queryResults(queryVector, m_opt->m_internalResultNum);
            std::shared_ptr<std::uint8_t> rec_query;
            if (p_index->m_pQuantizer) {
                rec_query.reset((uint8_t*)ALIGN_ALLOC(p_index->m_pQuantizer->ReconstructSize()), [=](std::uint8_t* ptr) { ALIGN_FREE(ptr); });
                p_index->m_pQuantizer->ReconstructVector((const uint8_t*)queryResults.GetTarget(), rec_query.get());
                queryResults.SetTarget((ValueType*)(rec_query.get()), p_index->m_pQuantizer);
            }
            p_index->SearchIndex(queryResults);

            replicaCount = 0;
            for (int i = 0; i < queryResults.GetResultNum() && replicaCount < m_opt->m_replicaCount; ++i)
            {
                BasicResult* queryResult = queryResults.GetResult(i);
                if (queryResult->VID == -1) {
                    break;
                }
                // RNG Check.
                bool rngAccpeted = true;
                for (int j = 0; j < replicaCount; ++j)
                {
                    float nnDist = p_index->ComputeDistanceBetweenStoredVectors(p_index->GetSample(queryResult->VID),
                        p_index->GetSample(selections[j].node));
                    if (m_opt->m_rngFactor * nnDist <= queryResult->Dist)
                    {
                        rngAccpeted = false;
                        break;
                    }
                }
                if (!rngAccpeted) continue;
                selections[replicaCount].node = queryResult->VID;
                selections[replicaCount].tonode = p_fullID;
                selections[replicaCount].distance = queryResult->Dist;
                if (selections[replicaCount].node == checkHeadID) {
                    return false;
                }
                ++replicaCount;
            }
            return true;
        }

        void InitWorkSpace(ExtraWorkSpace* p_exWorkSpace, bool clear = false) override
        {
            if (clear) {
                p_exWorkSpace->Clear(m_opt->m_searchInternalResultNum, (max(m_opt->m_postingPageLimit, m_opt->m_searchPostingPageLimit) + m_opt->m_bufferLength) << PageSizeEx, true, m_opt->m_enableDataCompression);
            }
            else {
                p_exWorkSpace->Initialize(m_opt->m_maxCheck, m_opt->m_hashExp, max(m_opt->m_searchInternalResultNum, m_opt->m_reassignK), (max(m_opt->m_postingPageLimit, m_opt->m_searchPostingPageLimit) + m_opt->m_bufferLength) << PageSizeEx, true, m_opt->m_enableDataCompression);
                int wid = 0;
                if (m_freeWorkSpaceIds == nullptr || !m_freeWorkSpaceIds->try_pop(wid))
                {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "FreeWorkSpaceIds is not initalized or the workspace number is not enough! Please increase iothread number.\n");
                    p_exWorkSpace->m_diskRequests[0].m_status = -1;
                    return;
                }
                p_exWorkSpace->m_diskRequests[0].m_status = wid;
                p_exWorkSpace->m_callback = [m_freeWorkSpaceIds = m_freeWorkSpaceIds, wid] () {
                    if (m_freeWorkSpaceIds) m_freeWorkSpaceIds->push(wid);
                };
            }
        }

        ErrorCode AsyncAppend(ExtraWorkSpace* p_exWorkSpace, VectorIndex* p_index, SizeType headID, int appendNum, std::string& appendPosting, int reassignThreshold = 0)
        {
            if (m_asyncAppendQueue.size() >= m_opt->m_asyncAppendQueueSize) {
                std::lock_guard<std::mutex> lock(m_asyncAppendLock);
                if (m_asyncAppendQueue.size() < m_opt->m_asyncAppendQueueSize) {
                    m_asyncAppendQueue.push(AppendPair(p_index->GetPriorityID(headID), headID, appendPosting));
                    return ErrorCode::Success;
                }

                AppendPair workPair;
                ErrorCode ret;
                while (m_asyncAppendQueue.try_pop(workPair)) {
                    if ((ret = Append(p_exWorkSpace, p_index, workPair.headID, 1, workPair.posting, reassignThreshold)) != ErrorCode::Success) {
                        SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "AsyncAppend: Append failed in async queue processing, headID: %d\n", workPair.headID);
                        return ret;
                    }
                }
            } else {
                m_asyncAppendQueue.push(AppendPair(p_index->GetPriorityID(headID), headID, appendPosting));
            }
            return ErrorCode::Success;
        }

        ErrorCode Append(ExtraWorkSpace* p_exWorkSpace, VectorIndex* p_index, SizeType headID, int appendNum, std::string& appendPosting, int reassignThreshold = 0)
        {
            auto appendBegin = std::chrono::high_resolution_clock::now();
            if (appendPosting.empty()) {
                SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Error! empty append posting!\n");
            }

            if (appendNum == 0) {
                SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Error!, headID :%d, appendNum:%d\n", headID, appendNum);
            }

        checkDeleted:
            if (!p_index->ContainSample(headID)) {
                for (int i = 0; i < appendNum; i++)
                {
                    uint32_t idx = i * m_vectorInfoSize;
                    SizeType VID = *(int*)(&appendPosting[idx]);
                    uint8_t version = *(uint8_t*)(&appendPosting[idx + sizeof(int)]);
                    auto vectorInfo = std::make_shared<std::string>(appendPosting.c_str() + idx, m_vectorInfoSize);
                    if (m_versionMap->GetVersion(VID) == version) {
                        // SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Head Miss To ReAssign: VID: %d, current version: %d\n", *(int*)(&appendPosting[idx]), version);
                        m_stat.m_headMiss++;
                        ReassignAsync(p_index, vectorInfo, headID);
                    }
                    // SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Head Miss Do Not To ReAssign: VID: %d, version: %d, current version: %d\n", *(int*)(&appendPosting[idx]), m_versionMap->GetVersion(*(int*)(&appendPosting[idx])), version);
                }
                return ErrorCode::Success;
            }
            double appendIOSeconds = 0;
            {
                //std::shared_lock<std::shared_timed_mutex> lock(m_rwLocks[headID]); //ROCKSDB
                std::unique_lock<std::shared_timed_mutex> lock(m_rwLocks[headID]); //SPDK
                ErrorCode ret;
                if (!p_index->ContainSample(headID)) {
                    lock.unlock();
                    goto checkDeleted;
                }
                if (m_postingSizes.GetSize(headID) + appendNum > (m_postingSizeLimit + m_bufferSizeLimit)) {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Warning, "After appending, the number of vectors in %d exceeds the postingsize + buffersize (%d + %d)! Do split now...\n", headID, m_postingSizeLimit, m_bufferSizeLimit);
                    ret = Split(p_exWorkSpace, p_index, headID, !m_opt->m_disableReassign, false, false);
                    if (ret != ErrorCode::Success)
                        SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Split %d failed!\n", headID);
                    lock.unlock();
                    goto checkDeleted;
                }

                auto appendIOBegin = std::chrono::high_resolution_clock::now();
                if ((ret = db->Merge(
                         headID, appendPosting, MaxTimeout, &(p_exWorkSpace->m_diskRequests),
                         [this, prefixChecksum = *m_checkSums[headID]](const void *val, const int size) -> bool {
                    return this->m_checkSum.ValidateChecksum((const char*)val, size, prefixChecksum);
                })) != ErrorCode::Success)
                {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Merge failed for %d! Posting Size:%d, limit: %d\n", headID, m_postingSizes.GetSize(headID), m_postingSizeLimit);
                    GetDBStats();
                    return ret;
                }
                auto appendIOEnd = std::chrono::high_resolution_clock::now();
                appendIOSeconds = std::chrono::duration_cast<std::chrono::microseconds>(appendIOEnd - appendIOBegin).count();
                *m_checkSums[headID] =
                    m_checkSum.AppendChecksum(*m_checkSums[headID], appendPosting.c_str(), (int)(appendPosting.size()));
                m_postingSizes.IncSize(headID, appendNum);
                if (m_opt->m_consistencyCheck && (ret = db->Check(headID, m_postingSizes.GetSize(headID) * m_vectorInfoSize, nullptr)) != ErrorCode::Success)
                {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Append: Check failed after Merge %d, append %d vectors with size %d\n", headID, appendNum, (int)(appendPosting.size()));
                    return ret;
                }
            }
            if (m_postingSizes.GetSize(headID) > (m_postingSizeLimit + reassignThreshold)) {
                // SizeType VID = *(int*)(&appendPosting[0]);
                // SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Split Triggered by inserting VID: %d, reAssign: %d\n", VID, reassignThreshold);
                // GetDBStats();
                // if (m_postingSizes.GetSize(headID) > 120) {
                //     GetDBStats();
                // }
                if (!reassignThreshold) SplitAsync(p_index, headID);
                else Split(p_exWorkSpace, p_index, headID, !m_opt->m_disableReassign);
                // SplitAsync(p_index, headID);
            }
            auto appendEnd = std::chrono::high_resolution_clock::now();
            double elapsedMSeconds = std::chrono::duration_cast<std::chrono::microseconds>(appendEnd - appendBegin).count();
            if (!reassignThreshold) {
                m_stat.m_appendTaskNum++;
                m_stat.m_appendIOCost += appendIOSeconds;
                m_stat.m_appendCost += elapsedMSeconds;
            }
            // } else {
            //     SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "ReAssign Append To: %d\n", headID);
            // }
            return ErrorCode::Success;
        }
        
        ErrorCode Reassign(ExtraWorkSpace* p_exWorkSpace, VectorIndex* p_index, std::shared_ptr<std::string> vectorInfo, SizeType HeadPrev)
        {
            SizeType VID = *((SizeType*)vectorInfo->c_str());
            uint8_t version = *((uint8_t*)(vectorInfo->c_str() + sizeof(VID)));
            // return;
            // SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "ReassignID: %d, version: %d, current version: %d, HeadPrev: %d\n", VID, version, m_versionMap->GetVersion(VID), HeadPrev);
            if (m_versionMap->Deleted(VID) || m_versionMap->GetVersion(VID) != version) {
                return ErrorCode::Success;
            }
            auto reassignBegin = std::chrono::high_resolution_clock::now();

            m_stat.m_reAssignNum++;

            auto selectBegin = std::chrono::high_resolution_clock::now();
            std::vector<Edge> selections(static_cast<size_t>(m_opt->m_replicaCount));
            int replicaCount;
            bool isNeedReassign = RNGSelection(selections, (ValueType*)(vectorInfo->c_str() + m_metaDataSize), p_index, VID, replicaCount, HeadPrev);
            auto selectEnd = std::chrono::high_resolution_clock::now();
            auto elapsedMSeconds = std::chrono::duration_cast<std::chrono::microseconds>(selectEnd - selectBegin).count();
            m_stat.m_selectCost += elapsedMSeconds;

            auto reassignAppendBegin = std::chrono::high_resolution_clock::now();
            // SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Need ReAssign\n");
            if (isNeedReassign && m_versionMap->GetVersion(VID) == version) {
                // SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Update Version: VID: %d, version: %d, current version: %d\n", VID, version, m_versionMap.GetVersion(VID));
                m_versionMap->IncVersion(VID, &version);
                (*vectorInfo)[sizeof(VID)] = version;

                //LOG(Helper::LogLevel::LL_Info, "Reassign: oldVID:%d, replicaCount:%d, candidateNum:%d, dist0:%f\n", oldVID, replicaCount, i, selections[0].distance);
                for (int i = 0; i < replicaCount && m_versionMap->GetVersion(VID) == version; i++) {
                    //LOG(Helper::LogLevel::LL_Info, "Reassign: headID :%d, oldVID:%d, newVID:%d, posting length: %d, dist: %f, string size: %d\n", headID, oldVID, VID, m_postingSizes[headID].load(), selections[i].distance, newPart.size());
                    ErrorCode tmp = Append(p_exWorkSpace, p_index, selections[i].node, 1, *vectorInfo, 3);
                    if (ErrorCode::Success != tmp) {
                        SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Head Miss: VID: %d, current version: %d, another re-assign\n", VID, version);
                        return tmp;
                    }
                }
            }
            auto reassignAppendEnd = std::chrono::high_resolution_clock::now();
            elapsedMSeconds = std::chrono::duration_cast<std::chrono::microseconds>(reassignAppendEnd - reassignAppendBegin).count();
            m_stat.m_reAssignAppendCost += elapsedMSeconds;

            auto reassignEnd = std::chrono::high_resolution_clock::now();
            elapsedMSeconds = std::chrono::duration_cast<std::chrono::microseconds>(reassignEnd - reassignBegin).count();
            m_stat.m_reAssignCost += elapsedMSeconds;
            return ErrorCode::Success;
        }

        bool LoadIndex(Options& p_opt, COMMON::VersionLabel& p_versionMap, COMMON::Dataset<std::uint64_t>& p_vectorTranslateMap,  std::shared_ptr<VectorIndex> m_index) override {
            m_versionMap = &p_versionMap;
            m_opt = &p_opt;
            m_vectorTranslateMap = &p_vectorTranslateMap;
            SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "DataBlockSize: %d, Capacity: %d\n", m_opt->m_datasetRowsInBlock, m_opt->m_datasetCapacity);
            std::string versionmapPath = m_opt->m_indexDirectory + FolderSep + m_opt->m_deleteIDFile;
            std::string postingSizePath = m_opt->m_indexDirectory + FolderSep + m_opt->m_ssdInfoFile;
            std::string checksumPath = m_opt->m_indexDirectory + FolderSep + m_opt->m_checksumFile;
            if (m_opt->m_recovery) {
                versionmapPath = m_opt->m_persistentBufferPath + FolderSep + m_opt->m_deleteIDFile;
                postingSizePath = m_opt->m_persistentBufferPath + FolderSep + m_opt->m_ssdInfoFile;
                checksumPath = m_opt->m_persistentBufferPath + FolderSep + m_opt->m_checksumFile;
                SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Recovery: Loading version map\n");
                m_versionMap->Load(versionmapPath, m_opt->m_datasetRowsInBlock, m_opt->m_datasetCapacity);
                SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Recovery: Loading posting size\n");
                m_postingSizes.Load(postingSizePath, m_opt->m_datasetRowsInBlock, m_opt->m_datasetCapacity);
                SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Recovery: Loading posting checksum\n");
                m_checkSums.Load(checksumPath, m_opt->m_datasetRowsInBlock, m_opt->m_datasetCapacity);

                SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Recovery: Current vector num: %d.\n", m_versionMap->Count());
                SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Recovery:Current posting num: %d.\n", m_postingSizes.GetPostingNum());
            }
            else if (m_opt->m_storage == Storage::FILEIO) {
                if (fileexists((m_opt->m_indexDirectory + FolderSep + m_opt->m_ssdIndex).c_str())) {
                    m_versionMap->Initialize(m_opt->m_vectorSize, m_opt->m_datasetRowsInBlock, m_opt->m_datasetCapacity);
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Copying data from static to SPDK\n");
                    std::shared_ptr<IExtraSearcher> storeExtraSearcher;
                    storeExtraSearcher.reset(new ExtraStaticSearcher<ValueType>());
                    if (!storeExtraSearcher->LoadIndex(*m_opt, *m_versionMap, p_vectorTranslateMap, m_index)) {
                        SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Load Static Index Initialize Error\n");
                        return false;
                    }
                    int totalPostingNum = m_index->GetNumSamples();

                    m_postingSizes.Initialize((SizeType)(totalPostingNum), m_opt->m_datasetRowsInBlock, m_opt->m_datasetCapacity);
                    m_checkSums.Initialize((SizeType)(totalPostingNum), 1, m_opt->m_datasetRowsInBlock,
                                           m_opt->m_datasetCapacity);

                    std::vector<std::thread> threads;
                    std::atomic_size_t vectorsSent(0);
                    ErrorCode ret = ErrorCode::Success;
                    auto func = [&]() {
                        ExtraWorkSpace workSpace;
                        InitWorkSpace(&workSpace);
                        size_t index = 0;
                        while (true)
                        {
                            index = vectorsSent.fetch_add(1);
                            if (index < totalPostingNum)
                            {

                                if ((index & ((1 << 14) - 1)) == 0)
                                {
                                    SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Copy to SPDK: Sent %.2lf%%...\n",
                                                 index * 100.0 / totalPostingNum);
                                }
                                std::string tempPosting;
                                if (storeExtraSearcher->GetWritePosting(&workSpace, index, tempPosting) !=
                                    ErrorCode::Success)
                                {
                                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Static Index Read Posting fail\n");
                                    ret = ErrorCode::Fail;
                                    return;
                                }
                                int vectorNum = (int)(tempPosting.size() / (m_vectorInfoSize - sizeof(uint8_t)));

                                if (vectorNum > m_postingSizeLimit)
                                    vectorNum = m_postingSizeLimit;
                                auto *postingP = reinterpret_cast<char *>(tempPosting.data());
                                std::string newPosting(m_vectorInfoSize * vectorNum, '\0');
                                char *ptr = (char *)(newPosting.c_str());
                                for (int j = 0; j < vectorNum; ++j, ptr += m_vectorInfoSize)
                                {
                                    char *vectorInfo = postingP + j * (m_vectorInfoSize - sizeof(uint8_t));
                                    int VID = *(reinterpret_cast<int *>(vectorInfo));
                                    uint8_t version = m_versionMap->GetVersion(VID);
                                    memcpy(ptr, &VID, sizeof(int));
                                    memcpy(ptr + sizeof(int), &version, sizeof(uint8_t));
                                    memcpy(ptr + sizeof(int) + sizeof(uint8_t), vectorInfo + sizeof(int),
                                           m_vectorInfoSize - sizeof(uint8_t) - sizeof(int));
                                }
                                if (GetWritePosting(&workSpace, index, newPosting, true) != ErrorCode::Success)
                                {
                                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Index Write Posting fail\n");                                  
                                    ret = ErrorCode::Fail;
                                    return;
                                }
                            }
                            else
                            {
                                return;
                            }
                        }
                    };
                for (int j = 0; j < m_opt->m_iSSDNumberOfThreads; j++) { threads.emplace_back(func); }
                for (auto& thread : threads) { thread.join(); }
                if (ret != ErrorCode::Success)
                    return false;
            } else {
                        m_versionMap->Load(versionmapPath, m_opt->m_datasetRowsInBlock, m_opt->m_datasetCapacity);
                        m_postingSizes.Load(postingSizePath, m_opt->m_datasetRowsInBlock, m_opt->m_datasetCapacity);
                        m_checkSums.Load(checksumPath, m_opt->m_datasetRowsInBlock, m_opt->m_datasetCapacity);
            } 
        }
            if (m_opt->m_update) {
                if (m_splitThreadPool == nullptr) {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "SPFresh: initialize thread pools, append: %d, reassign %d\n", m_opt->m_appendThreadNum, m_opt->m_reassignThreadNum);

                    m_splitThreadPool = std::make_shared<SPDKThreadPool>();
                    m_splitThreadPool->initSPDK(m_opt->m_appendThreadNum, this);
                    //m_reassignThreadPool = std::make_shared<SPDKThreadPool>();
                    //m_reassignThreadPool->initSPDK(m_opt->m_reassignThreadNum, this);
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "SPFresh: finish initialization\n");
                }
                
                if (m_opt->m_enableWAL && !m_opt->m_persistentBufferPath.empty()) {
                    // The write-ahead log needs RocksDB, which this tree does not contain, so
                    // a WAL request is refused.
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error,
                                 "SPFresh: the write-ahead log (RocksDB) is not supported\n");
                    return false;
                }
            }

            /** recover the previous WAL **/
            if (m_opt->m_recovery && m_opt->m_enableWAL && m_wal) {
                SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Recovery: WAL\n");
                std::string assignment;
                int countAssignment = 0;
                if (!m_wal->StartToScan(assignment)) {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Recovery: No log\n");
                    return true;
                }
                ExtraWorkSpace workSpace;
                InitWorkSpace(&workSpace);
                do {
                    countAssignment++;
                    if (countAssignment % 10000 == 0) SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Process %d logs\n", countAssignment);
                    char* ptr = (char*)(assignment.c_str());
                    SizeType VID = *(reinterpret_cast<SizeType*>(ptr));
                    if (assignment.size() == m_vectorInfoSize) {
                        if (VID >= m_versionMap->GetVectorNum()) {
                            if (m_versionMap->AddBatch(VID - m_versionMap->GetVectorNum() + 1) != ErrorCode::Success) {
                                SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "MemoryOverFlow: VID: %d, Map Size:%d\n", VID, m_versionMap->BufferSize());
                                return false;
                            }
                        }
                        std::shared_ptr<VectorSet> vectorSet;
                        vectorSet.reset(new BasicVectorSet(ByteArray((std::uint8_t*)ptr + sizeof(SizeType) + sizeof(uint8_t), sizeof(ValueType) * 1 * m_opt->m_dim, false),
                            GetEnumValueType<ValueType>(), m_opt->m_dim, 1));
                        AddIndex(&workSpace, vectorSet, m_index, VID);
                    } else {
                        m_versionMap->Delete(VID);
                    }
                } while (m_wal->NextToScan(assignment));
                SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Recovery: No more to repeat, wait for rebalance\n");
                while(!AllFinished())
                {
                    std::this_thread::sleep_for(std::chrono::milliseconds(20));
                }
            }
            return true;
        }
        bool ValidatePostings(
            std::vector<SizeType> &pids, std::vector<Helper::PageBuffer<std::uint8_t>> &postings)
        {
            if (!m_opt->m_checksumInRead) return true;

            for (int i = 0; i < pids.size(); i++)
            {
                if (!m_checkSum.ValidateChecksum((const char *)(postings[i].GetBuffer()),
                                                 postings[i].GetAvailableSize(), *m_checkSums[pids[i]]))
                {
                    SPTAGLIB_LOG(
                        Helper::LogLevel::LL_Error,
                        "ValidatePostings fail: posting id:%d, required size:%d, buffer size:%d, checksum:%d\n",
                        pids[i], (int)(m_postingSizes.GetSize(pids[i]) * m_vectorInfoSize), (int)(postings[i].GetAvailableSize()), (int)(*m_checkSums[pids[i]]));
                    return false;
                }
            }
            return true;
        }

        bool ValidatePostings(std::vector<SizeType> &pids, std::vector<std::string> &postings)
        {
            if (!m_opt->m_checksumInRead) return true;

            ErrorCode ret;
            for (int i = 0; i < pids.size(); i++)
            {
                if (!m_checkSum.ValidateChecksum(postings[i].c_str(),
                                                 postings[i].size(), *m_checkSums[pids[i]]))
                {
                    SPTAGLIB_LOG(
                        Helper::LogLevel::LL_Error,
                        "ValidatePostings fail: posting id:%d, required size:%d, buffer size:%d, checksum:%d\n",
                        pids[i], (int)(m_postingSizes.GetSize(pids[i]) * m_vectorInfoSize),
                        (int)(postings[i].size()), (int)(*m_checkSums[pids[i]]));
                    PrintErrorInPosting(postings[i], pids[i]);
                    return false;
                }
            }
            return true;
        }

        // PostingInMemory, synchronous search: gives every planned posting's page buffer the
        // posting's byte size from the block mapping (0 for a missing posting, as the FILEIO read
        // does) and counts the rows served from memory. No posting bytes are read or copied.
        void SetInMemoryPostingSizes(ExtraWorkSpace* p_exWorkSpace)
        {
            std::vector<AddressType> blocks;
            std::uint64_t postings = 0;
            std::uint64_t rows = 0;
            std::uint64_t pageBytes = 0;
            for (std::size_t pi = 0; pi < p_exWorkSpace->m_postingIDs.size(); ++pi)
            {
                auto& buffer = p_exWorkSpace->m_pageBuffers[pi];
                std::uint64_t bytes = 0;
                const SizeType postingID = p_exWorkSpace->m_postingIDs[pi];
                if (!m_fileIO->DescribePostingBlocks(postingID, bytes, blocks))
                {
                    buffer.SetAvailableSize(0);
                    continue;
                }
                buffer.SetAvailableSize(static_cast<int>(bytes));
                ++postings;
                rows += bytes / m_vectorInfoSize;
                pageBytes += static_cast<std::uint64_t>(blocks.size()) << PageSizeEx;
            }
            CountInMemoryPostingRead(postings, rows, pageBytes, rows * InMemoryRowTouchBytes());
        }

        // PostingInMemory serves only the planned posting search (SearchIndex and the resumable
        // AsyncSearch). The other posting reads of SPFresh (iterative search, debugging, checks,
        // rewrites) would read the disk file instead; they are refused so that a run with the
        // option never reads postings from the SSD unnoticed. Returns true (and logs) when refused.
        bool RefusedWithPostingStore(const char* p_api) const
        {
            if (!m_postingStore) return false;
            SPTAGLIB_LOG(Helper::LogLevel::LL_Error,
                         "%s is not supported with PostingInMemory=true\n", p_api);
            return true;
        }

        // Bytes the in-memory scorer touches per row: the member-list id and the vector.
        std::uint64_t InMemoryRowTouchBytes() const
        {
            const int vectorBytes = m_vectorInfoSize - m_metaDataSize;
            return sizeof(std::int32_t) + static_cast<std::uint64_t>(vectorBytes);
        }

        // Original SPFresh seed preparation of SearchIndex, shared by the synchronous and the
        // asynchronous search: when the result list already holds the translated head seeds, drop
        // deleted and duplicate seeds and compact the rest to the front.
        void PrepareSeedResults(ExtraWorkSpace* p_exWorkSpace, COMMON::QueryResultSet<ValueType>& queryResults)
        {
            if (queryResults.GetResult(0)->VID != -1)
            {
                int head = 0;
                for (int i = 0; i < queryResults.GetResultNum(); ++i)
                {
                    SPTAG::BasicResult* ri = queryResults.GetResult(i);
                    if (ri->VID != -1 && !m_versionMap->Deleted(ri->VID) && !p_exWorkSpace->m_deduper.CheckAndSet(ri->VID))
                    {
                        if (head != i)
                        {
                            SPTAG::BasicResult* rhead = queryResults.GetResult(head);
                            *rhead = *ri;
                            ri->VID = -1;
                            ri->Dist = MaxDist;
                        }
 
                        ++head;
                    }
                    else
                    {
                        ri->VID = -1;
                        ri->Dist = MaxDist;
                    }
                }
            }
        }

        // Postings of one asynchronous search that are read in part (the selective read of cold
        // postings), indexed like m_postingIDs: only the pages holding `rows[pi]` were read into
        // the posting's buffer (at their usual page positions), so only those rows may be looked at;
        // every other byte of the buffer is stale.
        struct PartialPostingRows
        {
            std::vector<std::uint8_t> partial;            // 1 = SSD posting read in part (or not at all)
            std::vector<std::vector<std::uint32_t>> rows; // ascending chosen source rows
            std::vector<std::vector<std::uint8_t>> pages; // pages read (1) of each partial posting
            std::vector<std::uint32_t> pagesRead;         // number of pages read per partial posting
        };

        // Row views of one read posting, used by ScoreReadPostings. They are the only difference
        // between the on-disk read and PostingInMemory: both give the vector id and the vector of
        // row i (rows in the on-disk order), and every scoring step is shared.
        //
        // On-disk read: the rows [int32 id][version byte][vector] lie back to back in the page
        // buffer.
        struct DiskPostingRows
        {
            const char* data;  // first row of the posting in its page buffer
            int rowBytes;      // m_vectorInfoSize
            int metaBytes;     // m_metaDataSize (id + version)

            int Id(int i) const { return *(reinterpret_cast<const int*>(data + i * rowBytes)); }
            const char* Vector(int i) const { return data + i * rowBytes + metaBytes; }
            // The raw posting bytes handed to NativePostingSearchObserver::postingRead.
            const void* Raw() const { return data; }
        };

        // PostingInMemory: the posting's member list and the store's deduplicated vectors.
        struct MemoryPostingRows
        {
            const std::int32_t* ids;             // the posting's vector ids, on-disk row order
            const InMemoryPostingStore* store;   // vectors addressed by vector id

            int Id(int i) const { return ids[i]; }
            const char* Vector(int i) const
            {
                return reinterpret_cast<const char*>(store->Vector(ids[i]));
            }
            // No raw posting bytes exist in memory; the observer's consumers read rows through the
            // posting source instead (FileIoPostingSource::DecodeRange, NeedsReadBuffer).
            const void* Raw() const { return nullptr; }
        };


        // Scores the postings already read into p_exWorkSpace->m_pageBuffers[0..m_postingIDs.size()).
        // This is the original SPFresh scoring loop of SearchIndex plus the RVector observer hooks;
        // the synchronous SearchIndex and the asynchronous AsyncSearch both call it, so the two read
        // paths cannot diverge in what they score. Counters accumulate into the given references.
        // `partialRows` (asynchronous search only) marks postings read in part: their chosen rows are
        // scored with the same per-row steps, and postingRead is not called for them.
        void ScoreReadPostings(ExtraWorkSpace* p_exWorkSpace, COMMON::QueryResultSet<ValueType>& queryResults,
                               std::shared_ptr<VectorIndex>& p_index, std::set<int>* truth,
                               std::map<int, std::set<int>>* found, int& diskIO, int& diskRead,
                               int& listElements, double& compLatency,
                               const PartialPostingRows* partialRows = nullptr)
        {
            NativePostingSearchObserver* nativeObserver = p_exWorkSpace->m_nativeObserver;
            const auto postingListCount = static_cast<uint32_t>(p_exWorkSpace->m_postingIDs.size());
            for (uint32_t pi = 0; pi < postingListCount; ++pi) {
                auto curPostingID = p_exWorkSpace->m_postingIDs[pi];
                auto& buffer = (p_exWorkSpace->m_pageBuffers[pi]);

                const char* p_postingListFullData = (const char*)(buffer.GetBuffer());
                // The available size is the posting's byte size in both modes (the in-memory
                // search sets it from the block mapping without reading), so the row count is the
                // same.
                int vectorNum = (int)(buffer.GetAvailableSize() / m_vectorInfoSize);

                // The body below is instantiated once per row view (generic lambda), so the
                // on-disk read keeps a straight loop without a per-row branch.
                auto scorePosting = [&](const auto& rows) {
                    // Per-row steps of the original loop, shared by whole and partial postings: the
                    // observer row filter, the deletion check, the deduper, then the distance.
                    // Returns whether the row was scored; `realNum` counts rows that are not
                    // deleted.
                    int realNum = vectorNum;
                    auto scoreRow = [&](int i) {
                        int vectorID = rows.Id(i);

                        // The observer excludes source rows that another engine (the GPU)
                        // already covers. It runs first, as in the static searcher of sptag-gpu,
                        // so an excluded row never touches the deduper.
                        if (nativeObserver && nativeObserver->allowRow &&
                            !nativeObserver->allowRow(curPostingID, static_cast<std::uint64_t>(i)))
                        {
                            listElements--;
                            return;
                        }

                        if (m_versionMap->Deleted(vectorID)) {
                            realNum--;
                            listElements--;
                            return;
                        }
                        if(p_exWorkSpace->m_deduper.CheckAndSet(vectorID)) {
                            listElements--;
                            return;
                        }
                        const char* vector = rows.Vector(i);
                        auto distance2leaf =
                            p_index->ComputeDistance(queryResults.GetQuantizedTarget(), vector);
                        queryResults.AddPoint(vectorID, distance2leaf);
                        if (nativeObserver)
                        {
                            // Count the rows the native search scored.
                            ++nativeObserver->scoredRows;
                        }
                    };

                    if (partialRows != nullptr && pi < partialRows->partial.size() &&
                        partialRows->partial[pi])
                    {
                        // Partially read posting: only the chosen rows hold read bytes. The buffer
                        // is not a whole posting, so postingRead (which hands whole postings to the
                        // promotion capture) is skipped; the pages that were read are what the disk
                        // counters see.
                        const std::uint32_t pagesRead = partialRows->pagesRead[pi];
                        diskIO += static_cast<int>(pagesRead);
                        diskRead +=
                            static_cast<int>(static_cast<std::size_t>(pagesRead) << PageSizeEx);
                        auto compStart = std::chrono::high_resolution_clock::now();
                        for (const std::uint32_t row : partialRows->rows[pi])
                        {
                            // A row outside the posting was never read (Submit refuses such a
                            // choice).
                            if (row >= static_cast<std::uint32_t>(vectorNum)) continue;
                            listElements++;
                            scoreRow(static_cast<int>(row));
                        }
                        auto compEnd = std::chrono::high_resolution_clock::now();
                        using Micros = std::chrono::microseconds;
                        const auto compMicros =
                            std::chrono::duration_cast<Micros>(compEnd - compStart);
                        compLatency += ((double)compMicros.count());
                        return;
                    }

                    if (nativeObserver && nativeObserver->postingRead)
                    {
                        // FILEIO reads whole 4 KB blocks into consecutive pages of the buffer, so
                        // the readable span is the page-rounded posting size. It equals the
                        // readBytes of the posting-source record (CapturePostingSourceMetadata).
                        // The in-memory read reports the same size, so the observer's byte
                        // counts do not depend on where the rows come from.
                        const std::size_t readableBytes =
                            ((buffer.GetAvailableSize() + PageSize - 1) >> PageSizeEx)
                            << PageSizeEx;
                        nativeObserver->postingRead(curPostingID, rows.Raw(), readableBytes);
                    }

                    diskIO += ((buffer.GetAvailableSize() + PageSize - 1) >> PageSizeEx);
                    diskRead += (int)(buffer.GetAvailableSize());

                    listElements += vectorNum;
                    auto compStart = std::chrono::high_resolution_clock::now();
                    for (int i = 0; i < vectorNum; i++) {
                        scoreRow(i);
                    }
                    auto compEnd = std::chrono::high_resolution_clock::now();

                    // Searches issued by the QueryCache runtime carry an observer. They must not
                    // start a SPFresh merge: the GPU path reads postings as a snapshot, and
                    // promotion reads score no rows at all, so a small realNum there says nothing
                    // about the posting.
                    if (m_opt->m_asyncMergeInSearch && realNum <= m_mergeThreshold &&
                        nativeObserver == nullptr)
                        MergeAsync(p_index.get(), curPostingID); // TODO: Control merge

                    const auto compMicros =
                        std::chrono::duration_cast<std::chrono::microseconds>(compEnd - compStart);
                    compLatency += ((double)compMicros.count());

                    if (truth) {
                        for (int i = 0; i < vectorNum; ++i) {
                            int vectorID = rows.Id(i);
                            if (truth->count(vectorID) != 0)
                                (*found)[curPostingID].insert(vectorID);
                        }
                    }
                };

                if (m_postingStore)
                    scorePosting(
                        MemoryPostingRows{m_postingStore->Ids(curPostingID), m_postingStore.get()});
                else
                    scorePosting(
                        DiskPostingRows{p_postingListFullData, m_vectorInfoSize, m_metaDataSize});
            }
        }

        virtual ErrorCode SearchIndex(ExtraWorkSpace* p_exWorkSpace,
            QueryResult& p_queryResults,
            std::shared_ptr<VectorIndex> p_index,
            SearchStats* p_stats, std::set<int>* truth, std::map<int, std::set<int>>* found) override
        {
            if (p_stats) p_stats->m_exSetUpLatency = 0;

            COMMON::QueryResultSet<ValueType>& queryResults = *((COMMON::QueryResultSet<ValueType>*) & p_queryResults);
            PrepareSeedResults(p_exWorkSpace, queryResults);

            int diskRead = 0;
            int diskIO = 0;
            int listElements = 0;

            double compLatency = 0;
            double readLatency = 0;
            std::chrono::microseconds remainLimit;
            if (p_stats) remainLimit = m_hardLatencyLimit - std::chrono::microseconds((int)p_stats->m_totalLatency);
            else remainLimit = m_hardLatencyLimit;

            auto readStart = std::chrono::high_resolution_clock::now();
            if (m_postingStore)
            {
                // PostingInMemory: nothing to read. Only the posting sizes are set (from the block
                // mapping), so the scorer sees the same row counts as after a read; the rows come
                // from the store, whose checksums were checked at load.
                SetInMemoryPostingSizes(p_exWorkSpace);
            }
            else
            {
                const ErrorCode readStatus =
                    db->MultiGet(p_exWorkSpace->m_postingIDs, p_exWorkSpace->m_pageBuffers,
                                 remainLimit, &(p_exWorkSpace->m_diskRequests));
                if (readStatus != ErrorCode::Success ||
                    !ValidatePostings(p_exWorkSpace->m_postingIDs, p_exWorkSpace->m_pageBuffers))
                {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "[SearchIndex] read postings fail!\n");
                    return ErrorCode::DiskIOFail;
                }
            }
            auto readEnd = std::chrono::high_resolution_clock::now();
            readLatency += ((double)std::chrono::duration_cast<std::chrono::microseconds>(readEnd - readStart).count());

            // ScoreReadPostings consults the RVector QueryCache observer of the workspace
            // (request-local, borrowed; nullptr for ordinary searches): it may restrict scoring to
            // some source rows and receives every raw posting read (the GPU promotion path packs
            // postings from these buffers). The QueryCache attaches its observer only to the
            // resumable AsyncSearch, so on this synchronous path it is always nullptr.
            ScoreReadPostings(p_exWorkSpace, queryResults, p_index, truth, found, diskIO, diskRead, listElements,
                              compLatency);

            if (p_stats)
            {
                p_stats->m_compLatency = compLatency / 1000;
                p_stats->m_diskReadLatency = readLatency / 1000;
                p_stats->m_totalListElementsCount = listElements;
                p_stats->m_diskIOCount = diskIO;
                p_stats->m_diskAccessCount = diskRead / 1024;
            }
            queryResults.SetScanned(listElements);
            return ErrorCode::Success;
        }

        // RVector CPU search pipeline (class AsyncSearch below): a resumable FILEIO posting search
        // of one query.
        //
        // Advance() moves it through Submitting -> WaitIO -> Score -> Done without blocking:
        // - Submitting copies the block list of every selected posting (DescribePostingBlocks) and
        //   builds one full-page read per run of blocks that are consecutive in the posting file
        //   (a lone block is a run of one) into the pages that the synchronous FILEIO read would
        //   fill (posting pi, pages b..b+n-1), then hands the reads to a NativeAioBatch on the
        //   workspace's own AIO context (its slot id, as the synchronous read uses).
        // - WaitIO polls the batch until every read completed.
        // - Score validates checksums (when enabled) and runs the shared ScoreReadPostings.
        // The workspace and the result belong to the caller and must outlive the task; the read
        // requests live in the workspace's scratch (below) and outlive the batch (the batch is
        // destroyed first).
        // AsyncSearchScratch: per-query buffers of AsyncSearch::Submit, kept in the workspace
        // (ExtraWorkSpace::m_asyncScratch) and reused by the next query that borrows the same
        // workspace. Sizes are reset per query, capacities are kept. `reads` must not move while
        // reads are in flight: the kernel holds pointers into it; it lives as long as the workspace,
        // which the search task returns to the pool only after its I/O drained.
        struct AsyncSearchScratch
        {
            std::vector<std::vector<AddressType>> blocks;    // block ids per posting
            std::vector<std::uint8_t> cold;                  // 1 = posting read from the SSD
            std::vector<std::vector<BlockRun>> runs;         // consecutive block runs per posting
            std::vector<Helper::AsyncReadRequest> reads;     // one request per run
        };

        // The workspace's scratch, created on its first asynchronous search.
        static AsyncSearchScratch& ScratchOf(ExtraWorkSpace* workspace)
        {
            if (!workspace->m_asyncScratch)
                workspace->m_asyncScratch = std::make_shared<AsyncSearchScratch>();
            return *std::static_pointer_cast<AsyncSearchScratch>(workspace->m_asyncScratch);
        }

        class AsyncSearch final : public CpuSearchTask
        {
          public:
            AsyncSearch(ExtraDynamicSearcher& owner, ExtraWorkSpace* workspace, COMMON::QueryResultSet<ValueType>& result,
                        std::shared_ptr<VectorIndex> head)
                : m_owner(owner), m_workspace(workspace), m_result(result), m_head(std::move(head)),
                  m_scratch(ScratchOf(workspace)), m_reads(m_scratch.reads)
            {
            }

            ~AsyncSearch() override
            {
                // Destroying the batch cancels and drains in-flight reads before m_reads goes away.
                m_io.reset();
            }

            CpuSearchState State() const noexcept override { return m_state; }
            ErrorCode Status() const noexcept override { return m_status; }

            // Marks the task failed and stops the batch; it still has to be advanced to drain.
            void Cancel() noexcept override
            {
                m_canceled = true;
                m_status = ErrorCode::Fail;
                if (m_io) m_io->Cancel();
            }

            bool Advance() noexcept override
            {
                try
                {
                    if (m_state == CpuSearchState::Done) return false;
                    if (m_canceled && !m_io)
                    {
                        m_state = CpuSearchState::Done;
                        return true;
                    }
                    if (m_state == CpuSearchState::Submitting)
                    {
                        Submit();
                        return true;
                    }
                    if (m_state == CpuSearchState::WaitIO)
                    {
                        const bool progressed = m_io->Progress();
                        if (!m_io->Done()) return progressed;
                        if (!m_io->Success()) m_status = ErrorCode::DiskIOFail;
                        m_state = (m_status == ErrorCode::Success) ? CpuSearchState::Score : CpuSearchState::Done;
                        return true;
                    }
                    if (m_state == CpuSearchState::Score)
                    {
                        Score();
                        m_state = CpuSearchState::Done;
                        return true;
                    }
                }
                catch (const std::exception& error)
                {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "FILEIO async search failed: %s\n", error.what());
                    Cancel();
                }
                catch (...)
                {
                    Cancel();
                }
                // After an error the task stays in WaitIO until accepted reads have drained.
                m_state = (m_io && !m_io->Done()) ? CpuSearchState::WaitIO : CpuSearchState::Done;
                return true;
            }

          private:
            // Builds one read request per run of consecutive blocks and starts the batch (see the class comment).
            void Submit()
            {
                m_owner.PrepareSeedResults(m_workspace, m_result);

                // The FILEIO store recorded by the searcher's constructor (null for other storages).
                FileIO* fileIO = m_owner.m_fileIO;
                if (fileIO == nullptr) throw std::runtime_error("asynchronous search requires FILEIO storage");

                // The workspace slot id that InitWorkSpace stored in the first request selects the AIO
                // context, exactly like the synchronous FILEIO read.
                // With a remote data plane (KcDataMode=grpc) the slot
                // still bounds the concurrent searches, but there is no local AIO context.
                RemotePostingSource* remote = fileIO->RemotePostings();
                const int channel = m_workspace->m_diskRequests.empty() ? -1 : m_workspace->m_diskRequests[0].m_status;
                Helper::NativeAioFile file;
                if (channel < 0 ||
                    (remote == nullptr &&
                     !fileIO->NativeAioTarget(channel, file.descriptor, file.context)))
                    throw std::runtime_error("no FILEIO workspace slot or native AIO context for the search");

                // Gather the block lists first so the request array is sized once and never moves.
                // The buffers below are the workspace's reusable scratch.
                const std::size_t postingCount = m_workspace->m_postingIDs.size();
                auto& blocks = m_scratch.blocks;
                blocks.resize(postingCount);

                // Optional selective read: the observer chooses which rows to score.
                // Checksums cover whole postings, so a validating searcher always reads whole.
                NativePostingSearchObserver* observer = m_workspace->m_nativeObserver;
                const bool selective =
                    observer != nullptr && observer->selectColdRows && !m_owner.m_opt->m_checksumInRead;

                // Postings that must come from the SSD, for the optional selective read below.
                auto& cold = m_scratch.cold;
                cold.assign(postingCount, 0);
                for (std::size_t pi = 0; pi < postingCount; ++pi)
                {
                    auto& buffer = m_workspace->m_pageBuffers[pi];
                    const SizeType postingID = m_workspace->m_postingIDs[pi];
                    std::uint64_t bytes = 0;
                    if (!fileIO->DescribePostingBlocks(postingID, bytes, blocks[pi]))
                    {
                        // A missing posting reads as empty, as in the synchronous FILEIO read.
                        blocks[pi].clear();
                        buffer.SetAvailableSize(0);
                        continue;
                    }
                    if ((blocks[pi].size() << PageSizeEx) > static_cast<std::size_t>(buffer.GetPageSize()))
                        throw std::runtime_error("posting larger than the workspace page buffer");
                    buffer.SetAvailableSize(static_cast<int>(bytes));
                    cold[pi] = blocks[pi].empty() ? 0 : 1;
                }

                // The observer chooses which rows of the cold postings to score; cold postings that
                // need only some pages are marked partial.
                if (selective)
                    ChooseColdPages(cold, blocks);

                // PostingInMemory: the block lists, the sizes and the selective-read choice above
                // are made exactly as for a disk read (the observer's counters included); only the
                // reads are not submitted. The rows are scored from the store in the Score state.
                if (m_owner.m_postingStore)
                {
                    CountInMemoryReads(cold, blocks);
                    m_state = CpuSearchState::Score;
                    return;
                }

                // Split every posting into runs of blocks that are consecutive on disk. One read covers
                // a whole run, so a posting costs one request per run instead of one per block. The
                // number of runs is needed first: m_reads is sized once and never moves, because the
                // kernel holds pointers into it while the reads are in flight. A partial posting gets
                // runs over its chosen pages only, still at their page positions in the buffer.
                auto& runs = m_scratch.runs;
                runs.resize(postingCount);
                std::size_t totalRuns = 0;
                for (std::size_t pi = 0; pi < postingCount; ++pi)
                {
                    // The split helpers append, so a reused run list starts empty.
                    runs[pi].clear();
                    if (pi < m_partial.partial.size() && m_partial.partial[pi])
                        SplitSelectedBlockRuns(blocks[pi], m_partial.pages[pi], kMaxBlocksPerReadRequest, runs[pi]);
                    else
                        SplitIntoBlockRuns(blocks[pi], kMaxBlocksPerReadRequest, runs[pi]);
                    totalRuns += runs[pi].size();
                }

                // One full-page O_DIRECT read per run, into the pages of the posting's buffer that
                // belong to the run. The buffer pages are contiguous and the run's blocks are
                // contiguous in the file, so a single request fills exactly the same bytes as one
                // request per block would.
                m_reads.assign(totalRuns, Helper::AsyncReadRequest());
                std::size_t next = 0;
                for (std::size_t pi = 0; pi < postingCount; ++pi)
                {
                    char* base = (char*)(m_workspace->m_pageBuffers[pi].GetBuffer());
                    for (const BlockRun& run : runs[pi])
                    {
                        auto& read = m_reads[next++];
                        // First block id of the run -> byte offset in the posting file.
                        read.m_offset = static_cast<std::uint64_t>(blocks[pi][run.firstIndex]) * PageSize;
                        read.m_readSize = run.blockCount << PageSizeEx;
                        // The run starts at page `firstIndex` of the posting's page buffer.
                        read.m_buffer = base + (run.firstIndex << PageSizeEx);
                        read.m_status = 0; // file index 0 (m_status >> 16): the single FILEIO file
                        read.m_success = false;
                    }
                }

                if (m_reads.empty())
                {
                    m_state = CpuSearchState::Score;
                    return;
                }
                // The same requests (offset = block * PageSize, run
                // bytes, destination = the run's pages of the posting buffer) go to the remote
                // store instead of the local native AIO context.
                const int readCount = static_cast<int>(m_reads.size());
                if (remote != nullptr)
                    m_io = remote->StartBatch(m_reads.data(), readCount);
                else
                    m_io = std::make_unique<Helper::NativeAioBatch>(
                        std::vector<Helper::NativeAioFile>{file}, m_reads.data(), readCount);
                m_state = CpuSearchState::WaitIO;
            }

            // PostingInMemory: counts what this search serves from memory. A whole posting counts
            // all its rows and the pages a disk read would fetch; a partial posting counts its
            // chosen rows and the pages that hold them (as the selective disk read would).
            void CountInMemoryReads(const std::vector<std::uint8_t>& cold,
                                    const std::vector<std::vector<AddressType>>& blocks)
            {
                std::uint64_t postings = 0;
                std::uint64_t rows = 0;
                std::uint64_t pages = 0;
                for (std::size_t pi = 0; pi < cold.size(); ++pi)
                {
                    if (!cold[pi])
                        continue;
                    ++postings;
                    if (pi < m_partial.partial.size() && m_partial.partial[pi])
                    {
                        rows += m_partial.rows[pi].size();
                        pages += m_partial.pagesRead[pi];
                        continue;
                    }
                    const int bytes = m_workspace->m_pageBuffers[pi].GetAvailableSize();
                    rows += static_cast<std::uint64_t>(bytes / m_owner.m_vectorInfoSize);
                    pages += blocks[pi].size();
                }
                CountInMemoryPostingRead(postings, rows, pages << PageSizeEx,
                                         rows * m_owner.InMemoryRowTouchBytes());
            }

            // Selective read of the cold postings. Asks the observer for the rows to score of every
            // cold posting, then, per cold posting:
            // - every page needed (or an unusable choice): read and score it whole, as without the
            //   hook (postingRead included);
            // - some or no pages needed: mark it partial in m_partial with its chosen rows and pages.
            // The observer's cold* counters record the outcome.
            void ChooseColdPages(const std::vector<std::uint8_t>& cold,
                                 const std::vector<std::vector<AddressType>>& blocks)
            {
                NativePostingSearchObserver& observer = *m_workspace->m_nativeObserver;
                const std::size_t postingCount = m_workspace->m_postingIDs.size();

                // Cold postings in plan order.
                std::vector<SizeType> coldIDs;
                std::vector<std::size_t> coldPositions; // position in m_postingIDs of coldIDs[k]
                for (std::size_t pi = 0; pi < postingCount; ++pi)
                {
                    if (cold[pi])
                    {
                        coldIDs.push_back(m_workspace->m_postingIDs[pi]);
                        coldPositions.push_back(pi);
                    }
                }
                if (coldIDs.empty()) return;

                NativeRowSelection selection;
                observer.selectColdRows(coldIDs, selection);
                if (selection.ssdRows.size() != coldIDs.size())
                    throw std::runtime_error("selectColdRows must return one row list per cold posting");

                observer.coldPostings += coldIDs.size();
                m_partial.partial.assign(postingCount, 0);
                m_partial.rows.assign(postingCount, std::vector<std::uint32_t>());
                m_partial.pages.assign(postingCount, std::vector<std::uint8_t>());
                m_partial.pagesRead.assign(postingCount, 0);
                for (std::size_t k = 0; k < coldIDs.size(); ++k)
                {
                    const std::size_t pi = coldPositions[k];
                    const std::size_t pageCount = blocks[pi].size();
                    const auto rowCount = static_cast<std::size_t>(
                        m_workspace->m_pageBuffers[pi].GetAvailableSize() / m_owner.m_vectorInfoSize);
                    std::vector<std::uint32_t>& rows = selection.ssdRows[k];
                    observer.coldPagesTotal += pageCount;

                    // Pages holding the chosen rows. A row outside the posting (for example a member
                    // list that no longer matches the posting) makes the choice unusable: read whole.
                    std::vector<std::uint8_t> pages(pageCount, 0);
                    const bool usable = (rows.empty() || rows.back() < rowCount) &&
                                        MarkRowPages(rows, m_owner.m_vectorInfoSize, pages);
                    const auto needed =
                        static_cast<std::uint32_t>(std::count(pages.begin(), pages.end(), std::uint8_t(1)));
                    if (!usable || needed == pageCount)
                    {
                        ++observer.coldWholeReads;
                        observer.coldPagesRead += pageCount;
                        continue;
                    }

                    // Partial (or skipped) posting: read only `pages`, score only its rows.
                    m_partial.partial[pi] = 1;
                    m_partial.rows[pi] = std::move(rows);
                    m_partial.pages[pi] = std::move(pages);
                    m_partial.pagesRead[pi] = needed;
                    if (needed == 0)
                        ++observer.coldSkipped;
                    else
                        ++observer.coldPartialReads;
                    observer.coldPagesRead += needed;
                    observer.coldPartialPages += needed;
                }
            }

            // Validates and scores the read postings and publishes the counters.
            void Score()
            {
                // The in-memory rows were checked against the posting checksums at load.
                auto& postingIDs = m_workspace->m_postingIDs;
                if (!m_owner.m_postingStore &&
                    !m_owner.ValidatePostings(postingIDs, m_workspace->m_pageBuffers))
                {
                    m_status = ErrorCode::DiskIOFail;
                    return;
                }
                int diskIO = 0;
                int diskRead = 0;
                int listElements = 0;
                double compLatency = 0;
                // ScoreReadPostings also reports I/O counts and latency; the resumable search keeps
                // only the scanned element count. m_partial is passed even when it is empty (no
                // posting read in part): ScoreReadPostings only looks at its entry `pi` when
                // pi < partial.size(), so an empty m_partial scores every posting whole.
                m_owner.ScoreReadPostings(m_workspace, m_result, m_head, nullptr, nullptr, diskIO, diskRead,
                                          listElements, compLatency, &m_partial);
                m_result.SetScanned(listElements);
            }

            ExtraDynamicSearcher& m_owner;
            ExtraWorkSpace* m_workspace;
            COMMON::QueryResultSet<ValueType>& m_result;
            std::shared_ptr<VectorIndex> m_head;
            AsyncSearchScratch& m_scratch;                   // the workspace's reusable buffers
            std::vector<Helper::AsyncReadRequest>& m_reads;  // = m_scratch.reads; referenced by the kernel while in flight
            PartialPostingRows m_partial;                    // partially read SSD postings (empty = none)
            // The common batch interface (native AIO or kcnet).
            std::unique_ptr<Helper::PostingReadBatch> m_io;
            CpuSearchState m_state = CpuSearchState::Submitting;
            ErrorCode m_status = ErrorCode::Success;
            bool m_canceled = false;
        };

        // Starts a resumable search of the postings in p_exWorkSpace->m_postingIDs (CPU pipeline).
        std::unique_ptr<CpuSearchTask> BeginSearchIndex(ExtraWorkSpace* p_exWorkSpace, QueryResult& p_queryResults,
                                                        std::shared_ptr<VectorIndex> p_index) override
        {
            if (NativeSearchChannelCapacity() == 0) return nullptr;
            return std::make_unique<AsyncSearch>(*this, p_exWorkSpace,
                                                 *((COMMON::QueryResultSet<ValueType>*)&p_queryResults),
                                                 std::move(p_index));
        }

        // Concurrent resumable searches are bounded by the workspace slots, each of which owns one
        // AIO context of the posting file. The asynchronous read takes the posting blocks straight
        // from the block mapping, so with the write-back LRU cache on (CacheSizeGB > 0) it could read
        // blocks whose content is still only in the cache: the path is then unavailable (and the
        // QueryCache rejects the setting).
        std::size_t NativeSearchChannelCapacity() const override
        {
            // m_fileIO: the FILEIO store set by the constructor (null for other storages).
            if (m_fileIO == nullptr || m_opt == nullptr || m_opt->m_cacheSize > 0) return 0;
            return (std::min)(static_cast<std::size_t>(m_workspaceCount.load()), m_fileIO->NativeAioChannelCount());
        }

        virtual ErrorCode SearchIndexWithoutParsing(ExtraWorkSpace* p_exWorkSpace)
        {
            if (RefusedWithPostingStore("SearchIndexWithoutParsing")) return ErrorCode::Fail;
            int retry = 0;
            ErrorCode ret = ErrorCode::Undefined;
            while (retry < 2 && ret != ErrorCode::Success)
            {
                ret = db->MultiGet(p_exWorkSpace->m_postingIDs, p_exWorkSpace->m_pageBuffers, m_hardLatencyLimit,
                                   &(p_exWorkSpace->m_diskRequests));
                retry++;
            }
            if (ret == ErrorCode::Success &&
                !ValidatePostings(p_exWorkSpace->m_postingIDs, p_exWorkSpace->m_pageBuffers))
            {
                return ErrorCode::DiskIOFail;
            }
            return ret;
        }

        virtual ErrorCode SearchNextInPosting(ExtraWorkSpace* p_exWorkSpace, QueryResult& p_headResults,
            QueryResult& p_queryResults,
            std::shared_ptr<VectorIndex>& p_index, const VectorIndex* p_spann)
        {
            if (RefusedWithPostingStore("SearchNextInPosting")) return ErrorCode::Fail;
            COMMON::QueryResultSet<ValueType>& headResults = *((COMMON::QueryResultSet<ValueType>*) & p_headResults);
            COMMON::QueryResultSet<ValueType>& queryResults = *((COMMON::QueryResultSet<ValueType>*) & p_queryResults);
            bool foundResult = false;
            BasicResult* head = headResults.GetResult(p_exWorkSpace->m_ri);
            while (!foundResult && p_exWorkSpace->m_pi < p_exWorkSpace->m_postingIDs.size()) {
                if (head && head->VID != -1 && p_exWorkSpace->m_ri <= p_exWorkSpace->m_pi) {
                    if (!m_versionMap->Deleted(head->VID) && !p_exWorkSpace->m_deduper.CheckAndSet(head->VID) &&
                    (p_exWorkSpace->m_filterFunc == nullptr || p_exWorkSpace->m_filterFunc(p_spann->GetMetadata(head->VID)))) {
                        queryResults.AddPoint(head->VID, head->Dist);
                        foundResult = true;
                    }
                    head = headResults.GetResult(++p_exWorkSpace->m_ri);
                    continue;
                }
                auto& buffer = (p_exWorkSpace->m_pageBuffers[p_exWorkSpace->m_pi]);
                char* p_postingListFullData = (char*)(buffer.GetBuffer());
                int vectorNum = (int)(buffer.GetAvailableSize() / m_vectorInfoSize);
                while (p_exWorkSpace->m_offset < vectorNum) {
                    char* vectorInfo = p_postingListFullData + p_exWorkSpace->m_offset * m_vectorInfoSize;
                    p_exWorkSpace->m_offset++;

                    int vectorID = *(reinterpret_cast<int*>(vectorInfo));
                    if (vectorID >= m_versionMap->Count()) return ErrorCode::Key_OverFlow;
                    if (m_versionMap->Deleted(vectorID)) continue;
                    if (p_exWorkSpace->m_deduper.CheckAndSet(vectorID)) continue;
                    if (p_exWorkSpace->m_filterFunc != nullptr && !p_exWorkSpace->m_filterFunc(p_spann->GetMetadata(vectorID))) continue;

                    auto distance2leaf = p_index->ComputeDistance(queryResults.GetQuantizedTarget(), vectorInfo + m_metaDataSize);
                    queryResults.AddPoint(vectorID, distance2leaf);
                    foundResult = true;
                    break;
                }
                if (p_exWorkSpace->m_offset == vectorNum) {
                    p_exWorkSpace->m_pi++;
                    p_exWorkSpace->m_offset = 0;
                }
            }
            while (!foundResult && head && head->VID != -1) {
                if (!m_versionMap->Deleted(head->VID) && !p_exWorkSpace->m_deduper.CheckAndSet(head->VID) &&
                (p_exWorkSpace->m_filterFunc == nullptr || p_exWorkSpace->m_filterFunc(p_spann->GetMetadata(head->VID)))) {
                    queryResults.AddPoint(head->VID, head->Dist);
                    foundResult = true;
                }
                head = headResults.GetResult(++p_exWorkSpace->m_ri);
            }
            if (foundResult) p_queryResults.SetScanned(p_queryResults.GetScanned() + 1);
            return (foundResult) ? ErrorCode::Success : ErrorCode::VectorNotFound;
        }

        virtual ErrorCode SearchIterativeNext(ExtraWorkSpace* p_exWorkSpace, QueryResult& p_headResults,
            QueryResult& p_query,
            std::shared_ptr<VectorIndex> p_index, const VectorIndex* p_spann)
        {
            if (RefusedWithPostingStore("SearchIterativeNext")) return ErrorCode::Fail;
            if (p_exWorkSpace->m_loadPosting) {
                ErrorCode ret = SearchIndexWithoutParsing(p_exWorkSpace);
                if (ret != ErrorCode::Success) return ret;
                p_exWorkSpace->m_ri = 0;
                p_exWorkSpace->m_pi = 0;
                p_exWorkSpace->m_offset = 0;
                p_exWorkSpace->m_loadPosting = false;
            }

            return SearchNextInPosting(p_exWorkSpace, p_headResults, p_query, p_index, p_spann);
        }

        std::string GetPostingListFullData(
            int postingListId,
            size_t p_postingListSize,
            Selection& p_selections,
            std::shared_ptr<VectorSet> p_fullVectors,
            bool p_enableDeltaEncoding = false,
            bool p_enablePostingListRearrange = false,
            const ValueType* headVector = nullptr)
        {
            std::string postingListFullData("");
            std::string vectors("");
            std::string vectorIDs("");
            size_t selectIdx = p_selections.lower_bound(postingListId);
            // iterate over all the vectors in the posting list
            for (int i = 0; i < p_postingListSize; ++i)
            {
                if (p_selections[selectIdx].node != postingListId)
                {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Selection ID NOT MATCH! node:%d offset:%zu\n", postingListId, selectIdx);
                    throw std::runtime_error("Selection ID mismatch");
                }
                std::string vectorID("");
                std::string vector("");

                int vid = p_selections[selectIdx++].tonode;
                vectorID.append(reinterpret_cast<char*>(&vid), sizeof(int));

                ValueType* p_vector = reinterpret_cast<ValueType*>(p_fullVectors->GetVector(vid));
                if (p_enableDeltaEncoding)
                {
                    DimensionType n = p_fullVectors->Dimension();
                    std::vector<ValueType> p_vector_delta(n);
                    for (auto j = 0; j < n; j++)
                    {
                        p_vector_delta[j] = p_vector[j] - headVector[j];
                    }
                    vector.append(reinterpret_cast<char*>(&p_vector_delta[0]), p_fullVectors->PerVectorDataSize());
                }
                else
                {
                    vector.append(reinterpret_cast<char*>(p_vector), p_fullVectors->PerVectorDataSize());
                }

                if (p_enablePostingListRearrange)
                {
                    vectorIDs += vectorID;
                    vectors += vector;
                }
                else
                {
                    postingListFullData += (vectorID + vector);
                }
            }
            if (p_enablePostingListRearrange)
            {
                return vectors + vectorIDs;
            }
            return postingListFullData;
        }

        bool BuildIndex(std::shared_ptr<Helper::VectorSetReader>& p_reader, std::shared_ptr<VectorIndex> p_headIndex, Options& p_opt, COMMON::VersionLabel& p_versionMap, COMMON::Dataset<std::uint64_t>& p_vectorTranslateMap, SizeType upperBound = -1) override {
            m_versionMap = &p_versionMap;
            m_vectorTranslateMap = &p_vectorTranslateMap;
            m_opt = &p_opt;

            int numThreads = m_opt->m_iSSDNumberOfThreads;
            int candidateNum = m_opt->m_internalResultNum;
            std::unordered_map<SizeType, SizeType> headVectorIDS;
            if (m_opt->m_headIDFile.empty()) {
                SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Not found VectorIDTranslate!\n");
                return false;
            }

            for (int i = 0; i < p_vectorTranslateMap.R(); i++)
            {
                headVectorIDS[static_cast<SizeType>(*(p_vectorTranslateMap[i]))] = i;
            }
            SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Loaded %u Vector IDs\n", static_cast<uint32_t>(headVectorIDS.size()));

            SizeType fullCount = 0;
            {
                auto fullVectors = p_reader->GetVectorSet();
                fullCount = fullVectors->Count();
                m_vectorInfoSize = fullVectors->PerVectorDataSize() + m_metaDataSize;
            }
            if (upperBound > 0) fullCount = upperBound;

            // m_metaDataSize = sizeof(int) + sizeof(uint8_t) + sizeof(float);
            m_metaDataSize = sizeof(SizeType) + sizeof(uint8_t);

            SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Build SSD Index.\n");

            Selection selections(static_cast<size_t>(fullCount) * m_opt->m_replicaCount, m_opt->m_tmpdir);
            SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Full vector count:%d Edge bytes:%llu selection size:%zu, capacity size:%zu\n", fullCount, sizeof(Edge), selections.m_selections.size(), selections.m_selections.capacity());
            std::vector<std::atomic_int> replicaCount(fullCount);
            std::vector<std::atomic_int> postingListSize(p_headIndex->GetNumSamples());
            for (auto& pls : postingListSize) pls = 0;
            std::unordered_set<SizeType> emptySet;
            SizeType batchSize = (fullCount + m_opt->m_batches - 1) / m_opt->m_batches;

            auto t1 = std::chrono::high_resolution_clock::now();
            if (p_opt.m_batches > 1)
            {
                if (selections.SaveBatch() != ErrorCode::Success)
                {
                    return false;
                }
            }
            {
                SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Preparation done, start candidate searching.\n");
                SizeType sampleSize = m_opt->m_samples;
                std::vector<SizeType> samples(sampleSize, 0);
                for (int i = 0; i < m_opt->m_batches; i++) {
                    SizeType start = i * batchSize;
                    SizeType end = min(start + batchSize, fullCount);
                    auto fullVectors = p_reader->GetVectorSet(start, end);
                    if (m_opt->m_distCalcMethod == DistCalcMethod::Cosine && !p_reader->IsNormalized()) fullVectors->Normalize(m_opt->m_iSSDNumberOfThreads);

                    if (p_opt.m_batches > 1) {
                        if (selections.LoadBatch(static_cast<size_t>(start) * p_opt.m_replicaCount, static_cast<size_t>(end) * p_opt.m_replicaCount) != ErrorCode::Success)
                        {
                            return false;
                        }
                        emptySet.clear();
                        for (auto& pair : headVectorIDS) {
                            if (pair.first >= start && pair.first < end) emptySet.insert(pair.first - start);
                        }
                    }
                    else {
                        for (auto& pair : headVectorIDS) {
                            emptySet.insert(pair.first);
                        }
                    }

                    int sampleNum = 0;
                    for (int j = start; j < end && sampleNum < sampleSize; j++)
                    {
                        if (headVectorIDS.count(j) == 0) samples[sampleNum++] = j - start;
                    }

                    float acc = 0;
                    for (int j = 0; j < sampleNum; j++)
                    {
                        COMMON::Utils::atomic_float_add(&acc, COMMON::TruthSet::CalculateRecall(p_headIndex.get(), fullVectors->GetVector(samples[j]), candidateNum));
                    }
                    acc = acc / sampleNum;
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Batch %d vector(%d,%d) loaded with %d vectors (%zu) HeadIndex acc @%d:%f.\n", i, start, end, fullVectors->Count(), selections.m_selections.size(), candidateNum, acc);

                    p_headIndex->ApproximateRNG(fullVectors, emptySet, candidateNum, selections.m_selections.data(), m_opt->m_replicaCount, numThreads, m_opt->m_gpuSSDNumTrees, m_opt->m_gpuSSDLeafSize, m_opt->m_rngFactor, m_opt->m_numGPUs);
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Batch %d finished!\n", i);

                    for (SizeType j = start; j < end; j++) {
                        replicaCount[j] = 0;
                        size_t vecOffset = j * (size_t)m_opt->m_replicaCount;
                        if (headVectorIDS.count(j) == 0) {
                            for (int resNum = 0; resNum < m_opt->m_replicaCount && selections[vecOffset + resNum].node != INT_MAX; resNum++) {
                                ++postingListSize[selections[vecOffset + resNum].node];
                                selections[vecOffset + resNum].tonode = j;
                                ++replicaCount[j];
                            }
                        } else if (!p_opt.m_excludehead) {
                                selections[vecOffset].node = headVectorIDS[j];
                                selections[vecOffset].tonode = j;
                                ++postingListSize[selections[vecOffset].node];
                                ++replicaCount[j];
                        }
                    }

                    if (p_opt.m_batches > 1)
                    {
                        if (selections.SaveBatch() != ErrorCode::Success)
                        {
                            return false;
                        }
                    }
                }
            }
            auto t2 = std::chrono::high_resolution_clock::now();
            SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Searching replicas ended. Search Time: %.2lf mins\n", ((double)std::chrono::duration_cast<std::chrono::seconds>(t2 - t1).count()) / 60.0);

            if (p_opt.m_batches > 1)
            {
                if (selections.LoadBatch(0, static_cast<size_t>(fullCount) * p_opt.m_replicaCount) != ErrorCode::Success)
                {
                    return false;
                }
            }

            // Sort results either in CPU or GPU
            VectorIndex::SortSelections(&selections.m_selections, numThreads);

            auto t3 = std::chrono::high_resolution_clock::now();
            SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Time to sort selections:%.2lf sec.\n", ((double)std::chrono::duration_cast<std::chrono::seconds>(t3 - t2).count()) + ((double)std::chrono::duration_cast<std::chrono::milliseconds>(t3 - t2).count()) / 1000);
            SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Posting size limit: %d\n", m_postingSizeLimit);
            {
                std::vector<int> replicaCountDist(m_opt->m_replicaCount + 1, 0);
                for (int i = 0; i < replicaCount.size(); ++i)
                {
                    if (headVectorIDS.count(i) > 0) continue;
                    ++replicaCountDist[replicaCount[i]];
                }

                SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Before Posting Cut:\n");
                for (int i = 0; i < replicaCountDist.size(); ++i)
                {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Replica Count Dist: %d, %d\n", i, replicaCountDist[i]);
                }
            }

            Helper::Concurrent::ConcurrentSet<SizeType> zeroReplicaSet;
            std::atomic_int64_t originalSize(0), relaxSize(0);
            {
                std::vector<std::thread> mythreads;
                mythreads.reserve(m_opt->m_iSSDNumberOfThreads);
                std::atomic_size_t sent(0);
                int relaxLimit = m_postingSizeLimit + m_bufferSizeLimit;
                for (int tid = 0; tid < m_opt->m_iSSDNumberOfThreads; tid++)
                {
                    mythreads.emplace_back([&, tid]() {
                        size_t i = 0;
                        while (true)
                        {
                            i = sent.fetch_add(1);
                            if (i < postingListSize.size())
                            {
                                if (postingListSize[i] <= m_postingSizeLimit)
                                    originalSize += postingListSize[i];
                                else
                                    originalSize += m_postingSizeLimit;

                                if (postingListSize[i] <= relaxLimit)
                                {
                                    relaxSize += postingListSize[i];
                                    continue;
                                }
                                relaxSize += relaxLimit;

                                std::size_t selectIdx =
                                    std::lower_bound(selections.m_selections.begin(), selections.m_selections.end(), i,
                                                     Selection::g_edgeComparer) -
                                    selections.m_selections.begin();

                                for (size_t dropID = relaxLimit;
                                     dropID < postingListSize[i]; ++dropID)
                                {
                                    int tonode = selections.m_selections[selectIdx + dropID].tonode;
                                    --replicaCount[tonode];
                                    if (replicaCount[tonode] == 0)
                                    {
                                        zeroReplicaSet.insert(tonode);
                                    }
                                }
                                postingListSize[i] = relaxLimit;
                            }
                            else
                            {
                                return;
                            }
                        }
                    });
                }
                for (auto &t : mythreads)
                {
                    t.join();
                }
                mythreads.clear();
            }
            {
                std::vector<int> replicaCountDist(m_opt->m_replicaCount + 1, 0);
                for (int i = 0; i < replicaCount.size(); ++i)
                {
                    ++replicaCountDist[replicaCount[i]];
                }

                SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "After Posting Cut:\n");
                for (int i = 0; i < replicaCountDist.size(); ++i)
                {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Replica Count Dist: %d, %d\n", i, replicaCountDist[i]);
                }
            }
            size_t zeroReplicaCount = zeroReplicaSet.size();
            SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Posting cut original:%lld relax:%lld zeroReplicaCount:%zu\n", originalSize.load(),
                         relaxSize.load(), zeroReplicaCount);

    //         if (m_opt->m_outputEmptyReplicaID)
    //         {
    //             std::vector<int> replicaCountDist(m_opt->m_replicaCount + 1, 0);
    //             auto ptr = SPTAG::f_createIO();
    //             if (ptr == nullptr || !ptr->Initialize("EmptyReplicaID.bin", std::ios::binary | std::ios::out)) {
    //                 SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Fail to create EmptyReplicaID.bin!\n");
    //                 return false;
    //             }
    //             for (int i = 0; i < replicaCount.size(); ++i)
    //             {
    //                 if (headVectorIDS.count(i) > 0) continue;

    //                 ++replicaCountDist[replicaCount[i]];

    //                 if (replicaCount[i] < 2)
    //                 {
    //                     long long vid = i;
    //                     if (ptr->WriteBinary(sizeof(vid), reinterpret_cast<char*>(&vid)) != sizeof(vid)) {
    //                         SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Failt to write EmptyReplicaID.bin!");
    //                         return false;
    //                     }
    //                 }
    //             }

    //             SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "After Posting Cut:\n");
    //             for (int i = 0; i < replicaCountDist.size(); ++i)
    //             {
    //                 SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Replica Count Dist: %d, %d\n", i, replicaCountDist[i]);
    //             }
    //         }


            auto t4 = std::chrono::high_resolution_clock::now();
            SPTAGLIB_LOG(SPTAG::Helper::LogLevel::LL_Info, "Time to perform posting cut:%.2lf sec.\n", ((double)std::chrono::duration_cast<std::chrono::seconds>(t4 - t3).count()) + ((double)std::chrono::duration_cast<std::chrono::milliseconds>(t4 - t3).count()) / 1000);

            auto fullVectors = p_reader->GetVectorSet();
            if (m_opt->m_distCalcMethod == DistCalcMethod::Cosine && !p_reader->IsNormalized() && !p_headIndex->m_pQuantizer) fullVectors->Normalize(m_opt->m_iSSDNumberOfThreads);

            SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "SPFresh: initialize versionMap\n");
            m_versionMap->Initialize(fullCount, p_headIndex->m_iDataBlockSize, p_headIndex->m_iDataCapacity);

            SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "SPFresh: Writing values to DB\n");

            m_postingSizes.Initialize((SizeType)(postingListSize.size()), p_headIndex->m_iDataBlockSize,
                                      p_headIndex->m_iDataCapacity);
            for (int i = 0; i < postingListSize.size(); i++)
            {
                m_postingSizes.UpdateSize(i, postingListSize[i].load());
            }

            m_checkSums.Initialize((SizeType)(postingListSize.size()), 1, p_headIndex->m_iDataBlockSize,
                                   p_headIndex->m_iDataCapacity);

            if (ErrorCode::Success != WriteDownAllPostingToDB(selections, fullVectors)) return false;

            if (m_opt->m_update && !m_opt->m_allowZeroReplica && zeroReplicaCount > 0)
            {
                SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "SPFresh: initialize thread pools, append: %d, reassign %d\n", m_opt->m_appendThreadNum, m_opt->m_reassignThreadNum);
                m_splitThreadPool = std::make_shared<SPDKThreadPool>();
                m_splitThreadPool->initSPDK(m_opt->m_appendThreadNum, this);
                SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "SPFresh: finish initialization, zeroReplicaCount:%zu\n", zeroReplicaCount);

                
                int zeroReplicaWorkerNum = (std::max)(1, (std::min)(static_cast<int>(zeroReplicaCount), m_opt->m_appendThreadNum));
                size_t zeroReplicaBatchSize = 4096;
                size_t zeroReplicaQueueLimit = (std::max)(static_cast<size_t>(4), static_cast<size_t>(zeroReplicaWorkerNum) * 2);
                SPTAGLIB_LOG(Helper::LogLevel::LL_Info,
                             "SPFresh: zero-replica refill workers:%d batchSize:%zu queueLimit:%zu\n",
                             zeroReplicaWorkerNum, zeroReplicaBatchSize, zeroReplicaQueueLimit);

                std::mutex zeroReplicaQueueLock;
                std::condition_variable zeroReplicaQueueCv;
                std::deque<std::vector<SizeType>> zeroReplicaQueue;
                bool zeroReplicaQueueDone = false;
                std::atomic<bool> zeroReplicaFailed(false);
                std::atomic<SizeType> zeroReplicaProcessed(0);
                ErrorCode zeroReplicaRet = ErrorCode::Success;

                auto zeroReplicaFail = [&](ErrorCode code, SizeType vid) {
                    bool expected = false;
                    if (zeroReplicaFailed.compare_exchange_strong(expected, true)) {
                        zeroReplicaRet = code;
                        SPTAGLIB_LOG(Helper::LogLevel::LL_Error,
                                     "Fail to add index for zero replica ID: %lld, err=%d\n",
                                     static_cast<std::int64_t>(vid), static_cast<int>(code));
                    }
                    zeroReplicaQueueCv.notify_all();
                };

                auto enqueueZeroReplicaBatch = [&](std::vector<SizeType>& batch) {
                    std::unique_lock<std::mutex> lock(zeroReplicaQueueLock);
                    zeroReplicaQueueCv.wait(lock, [&]() {
                        return zeroReplicaFailed.load() || zeroReplicaQueue.size() < zeroReplicaQueueLimit;
                    });
                    if (zeroReplicaFailed.load()) return;
                    zeroReplicaQueue.emplace_back(std::move(batch));
                    lock.unlock();
                    zeroReplicaQueueCv.notify_one();
                };

                std::vector<std::thread> zeroReplicaWorkers;
                zeroReplicaWorkers.reserve(zeroReplicaWorkerNum);
                for (int workerId = 0; workerId < zeroReplicaWorkerNum; ++workerId)
                {
                    zeroReplicaWorkers.emplace_back([&, workerId]() {
                        ExtraWorkSpace workSpace;
                        InitWorkSpace(&workSpace);
                        while (true)
                        {
                            std::vector<SizeType> batch;
                            {
                                std::unique_lock<std::mutex> lock(zeroReplicaQueueLock);
                                zeroReplicaQueueCv.wait(lock, [&]() {
                                    return zeroReplicaFailed.load() || !zeroReplicaQueue.empty() || zeroReplicaQueueDone;
                                });

                                if (zeroReplicaFailed.load()) return;
                                if (zeroReplicaQueue.empty()) {
                                    if (zeroReplicaQueueDone) return;
                                    continue;
                                }

                                batch = std::move(zeroReplicaQueue.front());
                                zeroReplicaQueue.pop_front();
                            }
                            zeroReplicaQueueCv.notify_one();

                            for (SizeType it : batch)
                            {
                                std::shared_ptr<VectorSet> vectorSet(new BasicVectorSet(ByteArray((std::uint8_t*)fullVectors->GetVector(it), m_vectorInfoSize - m_metaDataSize, false),
                                    GetEnumValueType<ValueType>(), m_opt->m_dim, 1));
                                ErrorCode addRet = AddIndex(&workSpace, vectorSet, p_headIndex, it);
                                if (addRet != ErrorCode::Success) {
                                    zeroReplicaFail(addRet, it);
                                    return;
                                }

                                SizeType processed = zeroReplicaProcessed.fetch_add(1) + 1;
                                if (processed % 1000000 == 0) {
                                    SPTAGLIB_LOG(Helper::LogLevel::LL_Info,
                                                 "SPFresh: zero-replica refill progress %lld/%zu\n",
                                                 static_cast<std::int64_t>(processed), zeroReplicaCount);
                                }
                            }
                        }
                    });
                }

                std::vector<SizeType> zeroReplicaBatch;
                zeroReplicaBatch.reserve(zeroReplicaBatchSize);
                for (SizeType it : zeroReplicaSet)
                {
                    if (zeroReplicaFailed.load()) break;
                    zeroReplicaBatch.push_back(it);
                    if (zeroReplicaBatch.size() >= zeroReplicaBatchSize) {
                        enqueueZeroReplicaBatch(zeroReplicaBatch);
                        zeroReplicaBatch.clear();
                    }
                }
                if (!zeroReplicaFailed.load() && !zeroReplicaBatch.empty()) {
                    enqueueZeroReplicaBatch(zeroReplicaBatch);
                }

                {
                    std::lock_guard<std::mutex> lock(zeroReplicaQueueLock);
                    zeroReplicaQueueDone = true;
                }
                zeroReplicaQueueCv.notify_all();

                for (auto& worker : zeroReplicaWorkers) {
                    worker.join();
                }
                if (zeroReplicaFailed.load()) {
                    return false;
                }
                
                /*
                ExtraWorkSpace workSpace;
                InitWorkSpace(&workSpace);
                for (SizeType it : zeroReplicaSet)
                {
                    std::shared_ptr<VectorSet> vectorSet(new BasicVectorSet(ByteArray((std::uint8_t*)fullVectors->GetVector(it), sizeof(ValueType) * m_opt->m_dim, false),
                        GetEnumValueType<ValueType>(), m_opt->m_dim, 1));
                    if (AddIndex(&workSpace, vectorSet, p_headIndex, it) != ErrorCode::Success) {
                        SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Fail to add index for zero replica ID: %d\n", it);
                        return false;
                    }
                }
                */
                while (!AllFinished())
                {
                    std::this_thread::sleep_for(std::chrono::milliseconds(20));
                }

                std::vector<SizeType> headOldtoNew;
                if (p_headIndex->SaveIndex(m_opt->m_indexDirectory + FolderSep + m_opt->m_headIndexFolder, &headOldtoNew) != ErrorCode::Success) {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Fail to save head index!\n");
                    return false;
                }
                if (!headOldtoNew.empty()) {
                    COMMON::Dataset<SizeType> new_topLocalToGlobalID(p_headIndex->GetNumSamples() - p_headIndex->GetNumDeleted(), 1,
                                                                     p_headIndex->m_iDataBlockSize, p_headIndex->m_iDataCapacity);
                    for (int i = 0; i < m_vectorTranslateMap->R(); i++)
                    {
                        if (p_headIndex->ContainSample(i))
                        {
                            *(new_topLocalToGlobalID[headOldtoNew[i]]) = *(m_vectorTranslateMap->At(i));
                        }
                    }
                    if (new_topLocalToGlobalID.Save(m_opt->m_indexDirectory + FolderSep + m_opt->m_headIDFile) != ErrorCode::Success) {
                        SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Fail to save vector ID translate map!\n");
                        return false;
                    }
                } else {
                    if (m_vectorTranslateMap->Save(m_opt->m_indexDirectory + FolderSep + m_opt->m_headIDFile) != ErrorCode::Success) {
                        SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Fail to save vector ID translate map!\n");
                        return false;
                    }
                }
            }

            SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "SPFresh: Writing SSD Info and checkSum\n");
            m_postingSizes.Save(m_opt->m_indexDirectory + FolderSep + m_opt->m_ssdInfoFile);
            m_checkSums.Save(m_opt->m_indexDirectory + FolderSep + m_opt->m_checksumFile);

            SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "SPFresh: save versionMap\n");
            m_versionMap->Save(m_opt->m_indexDirectory + FolderSep + m_opt->m_deleteIDFile);

            auto t5 = std::chrono::high_resolution_clock::now();
            double elapsedSeconds = std::chrono::duration_cast<std::chrono::seconds>(t5 - t1).count();
            SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Total used time: %.2lf minutes (about %.2lf hours).\n", elapsedSeconds / 60.0, elapsedSeconds / 3600.0);
            return true;
        }

        ErrorCode WriteDownAllPostingToDB(Selection& p_postingSelections, std::shared_ptr<VectorSet> p_fullVectors) {

            std::vector<std::thread> threads;
            std::atomic_size_t vectorsSent(0);
            ErrorCode ret = ErrorCode::Success;
            auto func = [&]()
            {
                ExtraWorkSpace workSpace;
                InitWorkSpace(&workSpace);
                size_t index = 0;
                while (true)
                {
                    index = vectorsSent.fetch_add(1);
                    if (index < m_postingSizes.GetPostingNum()) {
                        std::string postinglist(m_vectorInfoSize * m_postingSizes.GetSize(index), '\0');
                        char* ptr = (char*)postinglist.c_str();
                        std::size_t selectIdx = p_postingSelections.lower_bound((int)index);
                        for (int j = 0; j < m_postingSizes.GetSize(index); ++j)
                        {
                            if (p_postingSelections[selectIdx].node != index) {
                                SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Selection ID NOT MATCH\n");
                                ret = ErrorCode::Fail;
                                return;
                            }
                            SizeType fullID = p_postingSelections[selectIdx++].tonode;
                            // if (id == 0) SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "ID: %d\n", fullID);
                            uint8_t version = m_versionMap->GetVersion(fullID);
                            // First Vector ID, then version, then Vector
                            Serialize(ptr, fullID, version, p_fullVectors->GetVector(fullID));
                            ptr += m_vectorInfoSize;
                        }
                        ErrorCode tmp;
                        if ((tmp = db->Put(index, postinglist, MaxTimeout, &(workSpace.m_diskRequests))) !=
                            ErrorCode::Success)
                        {
                            SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "[WriteDB] Put fail!\n");
                            ret = tmp;
                            return;
                        }
                        *m_checkSums[index] = m_checkSum.CalcChecksum(postinglist.c_str(), (int)(postinglist.size()));
                        if (m_opt->m_consistencyCheck && (tmp = db->Check(index, m_postingSizes.GetSize(index) * m_vectorInfoSize, nullptr)) !=
                            ErrorCode::Success)
                        {
                            SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "WriteDB: Check failed after Put %d\n", index);
                            ret = tmp;
                            return;
                        }
                    }
                    else
                    {
                        return;
                    }
                }
            };

            for (int j = 0; j < m_opt->m_iSSDNumberOfThreads; j++) { threads.emplace_back(func); }
            for (auto& thread : threads) { thread.join(); }
            return ret;
        }

        ErrorCode AddIndex(ExtraWorkSpace* p_exWorkSpace, std::shared_ptr<VectorSet>& p_vectorSet,
            std::shared_ptr<VectorIndex> p_index, SizeType begin) override {

            for (int v = 0; v < p_vectorSet->Count(); v++) {
                SizeType VID = begin + v;
                std::vector<Edge> selections(static_cast<size_t>(m_opt->m_replicaCount));
                int replicaCount;
                RNGSelection(selections, (ValueType*)(p_vectorSet->GetVector(v)), p_index.get(), VID, replicaCount);

                uint8_t version = m_versionMap->GetVersion(VID);
                std::string appendPosting(m_vectorInfoSize, '\0');
                Serialize((char*)(appendPosting.c_str()), VID, version, p_vectorSet->GetVector(v));
                if (m_opt->m_enableWAL && m_wal) {
                    m_wal->PutAssignment(appendPosting);
                }
                for (int i = 0; i < replicaCount; i++)
                {
                    // AppendAsync(selections[i].node, 1, appendPosting_ptr);
                    ErrorCode ret;
                    if (m_opt->m_asyncAppendQueueSize > 0) {
                        if ((ret = AsyncAppend(p_exWorkSpace, p_index.get(), selections[i].node, 1, appendPosting)) != ErrorCode::Success)
                            return ret;
                    } else {
                        if ((ret = Append(p_exWorkSpace, p_index.get(), selections[i].node, 1, appendPosting)) !=
                            ErrorCode::Success)
                            return ret;
                    }
                }
            }
            return ErrorCode::Success;
        }

        ErrorCode DeleteIndex(SizeType p_id) override {
            if (m_opt->m_enableWAL && m_wal) {
                std::string assignment(sizeof(SizeType), '\0');
                memcpy((char*)assignment.c_str(), &p_id, sizeof(SizeType));
                m_wal->PutAssignment(assignment);
            }
            if (m_versionMap->Delete(p_id)) return ErrorCode::Success;
            return ErrorCode::VectorNotFound;
        }

        SizeType SearchVector(ExtraWorkSpace* p_exWorkSpace, std::shared_ptr<VectorSet>& p_vectorSet,
            std::shared_ptr<VectorIndex> p_index, int testNum = 64, SizeType VID = -1) override {
            
            QueryResult queryResults(p_vectorSet->GetVector(0), testNum, false);
            p_index->SearchIndex(queryResults);
            
            std::set<SizeType> checked;
            std::string postingList;
            for (int i = 0; i < queryResults.GetResultNum(); ++i)
            {
                if (db->Get(queryResults.GetResult(i)->VID, &postingList, MaxTimeout,
                            &(p_exWorkSpace->m_diskRequests)) != ErrorCode::Success ||
                    !m_checkSum.ValidateChecksum(postingList.c_str(), (int)(postingList.size()), *m_checkSums[queryResults.GetResult(i)->VID]))
                {
                    continue;
                }
                int vectorNum = (int)(postingList.size() / m_vectorInfoSize);

                for (int j = 0; j < vectorNum; j++) {
                    char* vectorInfo = (char* )postingList.data() + j * m_vectorInfoSize;
                    int vectorID = *(reinterpret_cast<int*>(vectorInfo));
                    if(checked.find(vectorID) != checked.end() || m_versionMap->Deleted(vectorID)) {
                        continue;
                    }
                    checked.insert(vectorID);
                    if (VID != -1 && VID == vectorID) SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Find %d in %dth posting\n", VID, i);
                    auto distance2leaf = p_index->ComputeDistance(queryResults.GetQuantizedTarget(), vectorInfo + m_metaDataSize);
                    if (distance2leaf < 1e-6) return vectorID;
                }
            }
            return -1;
        }

        void ForceGC(ExtraWorkSpace* p_exWorkSpace, VectorIndex* p_index) override {
            for (int i = 0; i < p_index->GetNumSamples(); i++) {
                if (!p_index->ContainSample(i)) continue;
                Split(p_exWorkSpace, p_index, i, false);
            }
        }

        bool AllFinished() { return m_splitThreadPool->allClear(); } // && m_reassignThreadPool->allClear(); }

        // Live rows of every posting, from the posting size record (loaded from ssdinfo). The PQ
        // side files are checked against these counts at load.
        bool GetPostingRowCounts(std::vector<std::int32_t>& p_counts) override
        {
            const SizeType postings = m_postingSizes.GetPostingNum();
            p_counts.resize(static_cast<std::size_t>(postings < 0 ? 0 : postings));
            for (SizeType posting = 0; posting < postings; ++posting)
            {
                p_counts[static_cast<std::size_t>(posting)] = m_postingSizes.GetSize(posting);
            }
            return true;
        }

        // Block pool state and pool-health counters for the "index:" line of
        // Index::GetDiagnostics() ("storage_obs=0" when the store is not the FILEIO store).
        std::string StorageDiagnostics() const override
        {
            std::ostringstream out;
            if (m_fileIO == nullptr)
            {
                out << "storage_obs=0";
                return out.str();
            }
            const BlockPoolStats pool = m_fileIO->BlockPoolStatistics();
            out << "storage_obs=1 storage_disable_checkpoint=" << (pool.disableCheckpoint ? 1 : 0)
                << " storage_pool_available=" << pool.available << " storage_pool_reserve=" << pool.reserve
                << " storage_pool_total=" << pool.total << " storage_pool_max=" << pool.maxBlocks
                << " storage_expansions=" << pool.expansions << " storage_failed_alloc_calls=" << pool.failedAllocCalls
                << " storage_lost_blocks=" << pool.lostBlocks;
            if (m_splitThreadPool != nullptr)
            {
                out << " storage_pool_queue=" << m_splitThreadPool->jobsize()
                    << " storage_pool_running=" << m_splitThreadPool->runningJobs();
            }

            // PostingInMemory: where the search reads posting rows, and what the load found.
            out << " posting_storage=" << (m_postingStore ? "memory" : "disk");
            // The remote data plane, only when one is used.
            if (m_fileIO->RemotePostings() != nullptr)
            {
                out << " posting_data_plane=" << PostingDataModeName(m_fileIO->DataMode());
            }
            if (m_postingStore)
            {
                const InMemoryPostingStoreStats& store = m_postingStore->Stats();
                out << " store_bytes=" << store.storeBytes << " store_postings=" << store.postings
                    << " store_empty_postings=" << store.emptyPostings
                    << " store_rows=" << store.rows
                    << " store_unique_vectors=" << store.uniqueVectors
                    << " store_duplicate_rows=" << store.duplicateRows
                    << " store_missing_vectors=" << store.missingVectors
                    << " store_bytes_read=" << store.bytesRead
                    << " store_load_s=" << store.loadSeconds
                    << " store_load_threads=" << store.threads;
            }
            return out.str();
        }

        // PostingInMemory (search load only, see IExtraSearcher::LoadPostingStore): reads the whole
        // posting file once through the block mapping and keeps every member list and every vector
        // in RAM. The caller (Index::LoadIndexData) has refused the options that do not fit; the
        // checks here cover what only the searcher knows. Runs before any search, so no lock.
        ErrorCode LoadPostingStore() override
        {
            if (m_fileIO == nullptr || m_opt == nullptr || m_versionMap == nullptr)
            {
                SPTAGLIB_LOG(Helper::LogLevel::LL_Error,
                             "PostingInMemory needs a loaded FILEIO index\n");
                return ErrorCode::Fail;
            }
            if (m_opt->m_update || m_opt->m_cacheSize > 0 || m_opt->m_enableDataCompression)
            {
                SPTAGLIB_LOG(Helper::LogLevel::LL_Error,
                             "PostingInMemory needs Update=false, CacheSizeGB=0 and no "
                             "compression\n");
                return ErrorCode::Fail;
            }

            InMemoryPostingStore::LoadRequest request;
            request.postingFile =
                m_opt->m_indexDirectory + FolderSep + m_opt->m_ssdMappingFile + "_postings";
            request.vectorCount = m_versionMap->GetVectorNum();
            request.metaBytes = static_cast<std::size_t>(m_metaDataSize);
            request.vectorBytes = static_cast<std::size_t>(m_vectorInfoSize - m_metaDataSize);

            // Row counts of every posting (ssdinfo, already loaded), index = posting id.
            const SizeType postings = m_postingSizes.GetPostingNum();
            request.rowCounts.resize(static_cast<std::size_t>(postings));
            for (SizeType posting = 0; posting < postings; ++posting)
                request.rowCounts[posting] = m_postingSizes.GetSize(posting);

            // Block lists come from the in-memory block mapping (no I/O).
            request.describe = [this](SizeType posting, std::uint64_t& bytes,
                                      std::vector<std::int64_t>& blocks) {
                return m_fileIO->DescribePostingBlocks(posting, bytes, blocks);
            };

            // The checksums that the disk read would check at search time are checked once here.
            if (m_opt->m_checksumInRead)
            {
                request.validate = [this](SizeType posting, const char* data, std::size_t bytes) {
                    const int length = static_cast<int>(bytes);
                    return m_checkSum.ValidateChecksum(data, length, *m_checkSums[posting]);
                };
            }

            // One reader per CPU this process may run on (the measurement scripts pin the process).
            cpu_set_t allowed;
            CPU_ZERO(&allowed);
            const bool affinityKnown = sched_getaffinity(0, sizeof(allowed), &allowed) == 0;
            request.threads = affinityKnown ? CPU_COUNT(&allowed) : 1;

            SPTAGLIB_LOG(Helper::LogLevel::LL_Info,
                         "PostingInMemory: loading %d postings and %d vectors from %s with %d "
                         "threads\n",
                         (int)postings, (int)request.vectorCount, request.postingFile.c_str(),
                         request.threads);
            auto store = std::make_unique<InMemoryPostingStore>();
            std::string error;
            const ErrorCode status = store->Load(request, error);
            if (status != ErrorCode::Success)
            {
                SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "PostingInMemory: load failed: %s\n",
                             error.c_str());
                return status;
            }

            const InMemoryPostingStoreStats& stats = store->Stats();
            SPTAGLIB_LOG(Helper::LogLevel::LL_Info,
                         "PostingInMemory: loaded rows=%llu unique_vectors=%llu "
                         "duplicate_rows=%llu missing_vectors=%llu empty_postings=%llu "
                         "store_bytes=%llu bytes_read=%llu seconds=%.2f\n",
                         (unsigned long long)stats.rows, (unsigned long long)stats.uniqueVectors,
                         (unsigned long long)stats.duplicateRows,
                         (unsigned long long)stats.missingVectors,
                         (unsigned long long)stats.emptyPostings,
                         (unsigned long long)stats.storeBytes,
                         (unsigned long long)stats.bytesRead, stats.loadSeconds);
            m_postingStore = std::move(store);
            return ErrorCode::Success;
        }

        // True when the search serves posting rows from the in-memory store.
        bool PostingStoreActive() const { return m_postingStore != nullptr; }

        // Posting source (GPU promotion) with PostingInMemory: delivers rows [firstRow, firstRow +
        // rowCount) of the record's posting from the store, with the same checks and the same
        // sink calls (vector id, vector, vector bytes) as DecodePostingRows does from a raw read.
        ErrorCode DecodeStoredPostingRows(const PostingSourceSnapshot& snapshot,
                                          const PostingSourceRecord& record, std::uint64_t firstRow,
                                          std::uint64_t rowCount,
                                          const RVECTOR::PostingRowSink& sink) const
        {
            const SizeType posting = record.postingID;
            const std::uint64_t rows = m_postingStore->RowCount(posting);
            if (firstRow > record.effectiveRows || rowCount > record.effectiveRows - firstRow ||
                record.effectiveRows > rows)
            {
                return ErrorCode::DiskIOFail;
            }
            const std::int32_t* ids = m_postingStore->Ids(posting);

            // Validate every vector id first: nothing is delivered for a bad range.
            for (std::uint64_t row = firstRow; row < firstRow + rowCount; ++row)
            {
                if (ids[row] < 0 || ids[row] >= snapshot.vectorCount)
                    return ErrorCode::Key_OverFlow;
            }
            for (std::uint64_t row = firstRow; row < firstRow + rowCount; ++row)
            {
                const ErrorCode status =
                    sink(ids[row], m_postingStore->Vector(ids[row]), m_postingStore->VectorBytes());
                if (status != ErrorCode::Success) return status;
            }
            return ErrorCode::Success;
        }

        // Number of workspace slots (exclusive AIO contexts) that concurrent searches can borrow.
        // InitWorkSpace fails a search when every slot is in use.
        int GetWorkspaceCount() const { return m_workspaceCount.load(); }
        void ForceCompaction() override { db->ForceCompaction(); }
        void GetDBStats() override { 
            db->GetStat();
            SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "remain splitJobs: %d, reassignJobs: %d, running split: %d, running reassign: %d\n", m_splitThreadPool->jobsize(), 0, m_splitThreadPool->runningJobs(), 0);
        }

        int64_t GetNumBlocks() override
        {
            return db->GetNumBlocks();   
        }

        void GetIndexStats(int finishedInsert, bool cost, bool reset) override { m_stat.PrintStat(finishedInsert, cost, reset); }

        // RVector GPU posting source (live FILEIO): fills the layout of the gathered posting buffer
        // that the native FILEIO read produces, so the QueryCache can decode the raw bytes passed
        // to NativePostingSearchObserver::postingRead. Rows are [VID][version][vector]
        // (m_metaDataSize header). Records are produced on demand by DescribePostingSourceRecord,
        // because SPFresh updates keep changing posting sizes and adding CIDs; postingCount and
        // vectorCount are therefore capacities. The caller sets the deleted flag.
        ErrorCode CapturePostingSourceLayout(PostingSourceSnapshot& snapshot)
        {
            if (m_opt == nullptr || db == nullptr || m_opt->m_storage != Storage::FILEIO)
            {
                return ErrorCode::Fail;
            }

            // Layout of the gathered posting buffer.
            snapshot.valueType = GetEnumValueType<ValueType>();
            snapshot.dimension = m_opt->m_dim;
            snapshot.postingCount = m_opt->m_datasetCapacity;
            snapshot.vectorCount = m_opt->m_datasetCapacity;
            snapshot.rowHeaderBytes = static_cast<std::uint32_t>(m_metaDataSize);

            // A row is the header plus the raw vector; it must match the searcher's row size.
            const std::uint64_t vectorBytes = static_cast<std::uint64_t>(m_opt->m_dim) * sizeof(ValueType);
            if (vectorBytes + static_cast<std::uint64_t>(m_metaDataSize) != static_cast<std::uint64_t>(m_vectorInfoSize))
            {
                return ErrorCode::DimensionSizeMismatch;
            }

            // The single FILEIO posting file. Records describe gathered buffers, not file ranges,
            // so only its existence is checked here. The size is set to the maximum so the generic
            // extent check never rejects a growing file.
            PostingFileDescriptor file;
            file.path = m_opt->m_indexDirectory + FolderSep + m_opt->m_ssdMappingFile + "_postings";
            // With a remote data plane (KcDataMode other than file)
            // the posting file is not local by design; the descriptor's path is never opened
            // (records describe gathered buffers), so the existence check applies only to the
            // local file.
            const bool remotePostings =
                m_fileIO != nullptr && m_fileIO->RemotePostings() != nullptr;
            struct stat fileInfo;
            if (!remotePostings && stat(file.path.c_str(), &fileInfo) != 0)
            {
                return ErrorCode::DiskIOFail;
            }
            file.sizeBytes = static_cast<std::uint64_t>((std::numeric_limits<std::int64_t>::max)());
            snapshot.files.clear();
            snapshot.files.push_back(std::move(file));
            return ErrorCode::Success;
        }

        // Current record of posting `cid` for the live posting source: the page-rounded span that
        // the 4 KB block reads fill and the row count (postings are not written after load).
        ErrorCode DescribePostingSourceRecord(const PostingSourceSnapshot& snapshot, SizeType cid,
                                              PostingSourceRecord& record)
        {
            if (cid < 0 || cid >= m_postingSizes.GetPostingNum())
            {
                return ErrorCode::Key_OverFlow;
            }
            const int rows = m_postingSizes.GetSize(cid);
            if (rows < 0)
            {
                return ErrorCode::Posting_SizeError;
            }
            const std::uint64_t bodyBytes = static_cast<std::uint64_t>(rows) * static_cast<std::uint64_t>(m_vectorInfoSize);

            // Value initialization leaves fileID, alignedOffset and pageOffset at 0, as this store
            // reports them.
            record = PostingSourceRecord();
            record.postingID = cid;
            record.readBytes = ((bodyBytes + PageSize - 1) >> PageSizeEx) << PageSizeEx;
            record.originalBodyBytes = bodyBytes;
            record.originalRows = static_cast<std::uint64_t>(rows);
            record.effectiveRows = static_cast<std::uint64_t>(rows);
            return ValidatePostingSourceRecord(snapshot, record);
        }

        bool CheckValidPosting(SizeType postingID) override {
            return (postingID < m_postingSizes.GetPostingNum()) && (m_postingSizes.GetSize(postingID) > 0);
        }

        virtual ErrorCode CheckPosting(SizeType postingID, std::vector<std::uint8_t> *visited = nullptr,
                                       ExtraWorkSpace *p_exWorkSpace = nullptr) override
        {
            if (RefusedWithPostingStore("CheckPosting")) return ErrorCode::Fail;
            if (postingID < 0 || postingID >= m_postingSizes.GetPostingNum())
            {
                SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "[CheckPosting]: Error postingID %d (should be 0 ~ %d)\n",
                             postingID, m_postingSizes.GetPostingNum());
                return ErrorCode::Key_OverFlow;
            }
            if (m_postingSizes.GetSize(postingID) < 0)
            {
                SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "[CheckPosting]: postingID %d has wrong size:%d\n", postingID,
                             m_postingSizes.GetSize(postingID));
                return ErrorCode::Posting_SizeError;
            }
            ErrorCode ret = db->Check(postingID, m_postingSizes.GetSize(postingID) * m_vectorInfoSize, visited);
            if (ret != ErrorCode::Success)
            {
                SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "[CheckPosting]: postingID %d has wrong meta data\n",
                             postingID);
                return ret;
            }

                        
            if (m_opt->m_checksumInRead && p_exWorkSpace != nullptr)
            {
                std::string posting;
                if ((ret = db->Get(postingID, &posting, MaxTimeout, &(p_exWorkSpace->m_diskRequests))) !=
                        ErrorCode::Success ||
                    !m_checkSum.ValidateChecksum(posting.c_str(), (int)(posting.size()), *m_checkSums[postingID]))
                {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "[CheckPosting] Get checksum fail %d!\n", postingID);
                    PrintErrorInPosting(posting, postingID);
                    return ret;
                }
            }
            return ErrorCode::Success;
        }

        ErrorCode GetWritePosting(ExtraWorkSpace* p_exWorkSpace, SizeType pid, std::string& posting, bool write = false) override {
            if (RefusedWithPostingStore("GetWritePosting")) return ErrorCode::Fail;
            ErrorCode ret;
            if (write) {
                if ((ret = db->Put(pid, posting, MaxTimeout, &(p_exWorkSpace->m_diskRequests))) != ErrorCode::Success)
                {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "[GetWritePosting] Put fail!\n");
                    return ret;
                }
                    
                m_postingSizes.UpdateSize(pid, posting.size() / m_vectorInfoSize);
                *m_checkSums[pid] = m_checkSum.CalcChecksum(posting.c_str(), (int)(posting.size()));
                if (m_opt->m_consistencyCheck && (ret = db->Check(pid, m_postingSizes.GetSize(pid) * m_vectorInfoSize, nullptr)) != ErrorCode::Success)
                {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "[GetWritePosting] Check fail!\n");
                    return ret;
                }
                // SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "PostingSize: %d\n", m_postingSizes.GetSize(pid));
            } else {
                if ((ret = db->Get(pid, &posting, MaxTimeout, &(p_exWorkSpace->m_diskRequests))) != ErrorCode::Success ||
                    !m_checkSum.ValidateChecksum(posting.c_str(), (int)(posting.size()), *m_checkSums[pid])) 
                {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "[GetWritePosting] Get fail!\n");
                    return ret;
                }
            }
            return ErrorCode::Success;
        }

        ErrorCode Checkpoint(std::string prefix) override {
            /**flush SPTAG, versionMap, block mapping, block pool**/
            /** Wait **/
            SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Waiting for index update complete\n");
            while(!AllFinished())
            {
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
            if (m_asyncStatus != ErrorCode::Success)
                return m_asyncStatus;

            std::string p_persistenMap = prefix + FolderSep + m_opt->m_deleteIDFile;
            SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Saving version map\n");
            
            ErrorCode ret;
            if ((ret = m_versionMap->Save(p_persistenMap)) != ErrorCode::Success)
                return ret;

            SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Saving posting size\n");
            std::string p_persistenRecord = prefix + FolderSep + m_opt->m_ssdInfoFile;
            if ((ret = m_postingSizes.Save(p_persistenRecord)) != ErrorCode::Success)
                return ret;

            SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Saving posting checksum\n");
            std::string p_checksumPath = prefix + FolderSep + m_opt->m_checksumFile;
            if ((ret = m_checkSums.Save(p_checksumPath)) != ErrorCode::Success)
                return ret;

            if ((ret = db->Checkpoint(prefix)) != ErrorCode::Success)
                return ret;
            if (m_opt->m_enableWAL && m_wal) {
                /** delete all the previous record **/
                SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Checkpoint done, delete previous record\n");
                m_wal->ClearPreviousRecord();
            }
            return ErrorCode::Success;
        }

        ErrorCode GetPostingDebug(ExtraWorkSpace* p_exWorkSpace, std::shared_ptr<VectorIndex> p_index, SizeType vid, std::vector<SizeType>& VIDs, std::shared_ptr<VectorSet>& vecs) {
            if (RefusedWithPostingStore("GetPostingDebug")) return ErrorCode::Fail;
            std::string posting;
            db->Get(vid, &posting, MaxTimeout, &(p_exWorkSpace->m_diskRequests));
            int vectorNum = (int)(posting.size() / m_vectorInfoSize);
            int vectorNum_real = vectorNum;
            for (int j = 0; j < vectorNum; j++) {
                char* vectorInfo = (char*)posting.data() + j * m_vectorInfoSize;
                int vectorID = *(reinterpret_cast<int*>(vectorInfo));
                uint8_t version = *(reinterpret_cast<uint8_t*>(vectorInfo + sizeof(int)));
                if(m_versionMap->GetVersion(vectorID) != version) {
                    vectorNum_real--;
                }
                
            }
            VIDs.resize(vectorNum_real);
            ByteArray vector_array = ByteArray::Alloc(sizeof(ValueType) * vectorNum_real * m_opt->m_dim);
            vecs.reset(new BasicVectorSet(vector_array, GetEnumValueType<ValueType>(), m_opt->m_dim, vectorNum_real));

            for (int j = 0, i = 0; j < vectorNum; j++) {
                char* vectorInfo = (char*)posting.data() + j * m_vectorInfoSize;
                int vectorID = *(reinterpret_cast<int*>(vectorInfo));
                uint8_t version = *(reinterpret_cast<uint8_t*>(vectorInfo + sizeof(int)));
                if(m_versionMap->GetVersion(vectorID) != version) {
                    continue;
                }
                VIDs[i] = vectorID;
                auto outVec = vecs->GetVector(i);
                memcpy(outVec, (void*)(vectorInfo + sizeof(int) + sizeof(uint8_t)), sizeof(ValueType) * m_opt->m_dim);
                i++;
            }
            return ErrorCode::Success;
        }

    private:

        int m_metaDataSize = 0;
        
        int m_vectorInfoSize = 0;

        int m_postingSizeLimit = INT_MAX;

        int m_bufferSizeLimit = INT_MAX;

        std::chrono::microseconds m_hardLatencyLimit = std::chrono::microseconds(2000);

        int m_mergeThreshold = 10;
        ErrorCode m_asyncStatus = ErrorCode::Success;

        COMMON::Dataset<std::uint64_t>* m_vectorTranslateMap;

        std::shared_ptr<SPDKThreadPool> m_splitThreadPool;
        std::shared_ptr<SPDKThreadPool> m_reassignThreadPool;
    };
} // namespace SPTAG
#endif // _SPTAG_SPANN_EXTRADYNAMICSEARCHER_H_
