#ifndef _SPTAG_SPANN_EXTRAFILECONTROLLER_H_
#define _SPTAG_SPANN_EXTRAFILECONTROLLER_H_
#define USE_ASYNC_IO

#include "inc/Helper/KeyValueIO.h"
#include "inc/Core/Common/Dataset.h"
#include "inc/Core/Common/LabelSet.h"
#include "inc/Core/Common/FineGrainedLock.h"
#include "inc/Core/VectorIndex.h"
#include "inc/Helper/ThreadPool.h"
#include "inc/Helper/ConcurrentSet.h"
#include "inc/Helper/AsyncFileReader.h"
#include "inc/Core/SPANN/Options.h"
// Remote posting data plane (KcDataMode).
#include "inc/Core/SPANN/RemotePostingSource.h"
#include <cstdlib>
#include <memory>
#include <atomic>
#include <mutex>
#include <shared_mutex>
#include <list>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>
namespace SPTAG::SPANN {
    typedef std::int64_t AddressType;

    // A copy of the block pool state and of the cumulative block counters (read without locks, so
    // the numbers of one snapshot are close to each other but not exactly simultaneous).
    struct BlockPoolStats
    {
        std::int64_t available = 0;       // blocks in the free list, ready for GetBlocks
        std::int64_t reserve = 0;         // released blocks waiting for Checkpoint (0 when disabled)
        std::int64_t total = 0;           // blocks the posting file currently has
        std::int64_t maxBlocks = 0;       // cap of the posting file in blocks
        bool disableCheckpoint = false;   // released blocks skip the reserve
        std::int64_t failedAllocCalls = 0; // GetBlocks calls that returned false
        std::int64_t lostBlocks = 0;       // blocks popped by a failed GetBlocks and not given back
        std::int64_t expansions = 0;       // successful ExpandFile calls since the start
    };

    class FileIO : public Helper::KeyValueIO {
        class BlockController {
        public:
            // Number of kernel AIO contexts ("channels") that search, update and background workspaces
            // use: workspace slot i uses channel i. Every concurrent user of a channel must be alone
            // on it, because a batch collects the next completions of its channel by count and would
            // otherwise take the completions of another batch.
            static int WorkspaceChannels(const SPANN::Options& p_opt) {
                return max(p_opt.m_ioThreads, (2 * max(p_opt.m_searchThreadNum, p_opt.m_iSSDNumberOfThreads) +
                                               p_opt.m_insertThreadNum + p_opt.m_reassignThreadNum + p_opt.m_appendThreadNum));
            }

            // Channels reserved after the workspace channels for the write-back LRU cache: shard i
            // of the cache owns channel WorkspaceChannels + i, so its write-backs and loads never
            // share a channel with a workspace or another shard. No channel without a cache. A
            // context costs its event count (64) of the system-wide AIO quota
            // fs.aio-max-nr (65536 = 1024 contexts), so the shard count is limited to
            // kMaxCacheShards (the default CacheShards is 1).
            static constexpr int kMaxCacheShards = 64;
            static int CacheChannels(const SPANN::Options& p_opt) {
                return p_opt.m_cacheSize > 0 ? p_opt.m_cacheShards : 0;
            }

        private:
            char m_filePath[1024];
            std::shared_ptr <Helper::DiskIO> m_fileHandle = nullptr;

            Helper::Concurrent::ConcurrentQueue<AddressType> m_blockAddresses;
            Helper::Concurrent::ConcurrentQueue<AddressType> m_blockAddresses_reserve;
            COMMON::LabelSet m_available;

            std::atomic<int64_t> read_complete_vec = 0;
            std::atomic<int64_t> read_submit_vec = 0;
            std::atomic<int64_t> write_complete_vec = 0;
            std::atomic<int64_t> write_submit_vec = 0;
            std::atomic<int64_t> read_bytes_vec = 0;
            std::atomic<int64_t> write_bytes_vec = 0;
            std::atomic<int64_t> read_blocks_time_vec = 0;

            float m_growthThreshold = 0.05;
            AddressType m_growthBlocks = 0;
            AddressType m_maxBlocks = 0;
            int m_batchSize = 64;
            int m_preIOCompleteCount = 0;
            int64_t m_preIOBytes = 0;
            bool m_disableCheckpoint = false;

            std::chrono::high_resolution_clock::time_point m_startTime;
            std::chrono::time_point<std::chrono::high_resolution_clock> m_preTime = std::chrono::high_resolution_clock::now();

            std::atomic<int64_t> m_batchReadTimes = 0;
            std::atomic<int64_t> m_batchReadTimeouts = 0;

            std::mutex m_expandLock;
            std::atomic<AddressType> m_totalAllocatedBlocks = 0;

            // Cumulative pool-health counters (relaxed adds; read by Statistics()).
            std::atomic<std::int64_t> m_failedAllocCalls = 0;
            std::atomic<std::int64_t> m_lostBlocks = 0;
            std::atomic<std::int64_t> m_expansions = 0;

            // Set by InitializeMetadataOnly; then m_fileHandle stays
            // null and m_metadataChannels is the channel count NativeAioChannelCount reports.
            bool m_metadataOnly = false;
            int m_metadataChannels = 0;

            // Logs and refuses a block read/write of a metadata-only controller (returns false).
            bool RefuseMetadataOnlyIO(const char* p_operation);

        private:
            bool ExpandFile(AddressType blocksToAdd);
            bool NeedsExpansion(int psize);

            // static void Start(void* args);

            // static void FileIoLoop(void *arg);

            // static void FileIoCallback(bool success, void *cb_arg);

            // static void Stop(void* args);

        public:
            bool Initialize(SPANN::Options& p_opt);

            // Initialization of a remote data plane (KcDataMode other
            // than file). Opens nothing: no posting file (so nothing is created or fallocated), no
            // AIO context and no block pool. It only records the number of workspace channels,
            // which NativeAioChannelCount reports so that the QueryCache capacity checks see the
            // same channel count as with the local file. Every block read or write is refused.
            bool InitializeMetadataOnly(SPANN::Options& p_opt);

            // True after InitializeMetadataOnly (no posting file behind this controller).
            bool MetadataOnly() const { return m_metadataOnly; }

            bool GetBlocks(AddressType* p_data, int p_size);

            bool ReleaseBlocks(AddressType* p_data, int p_size);

            bool ReadBlocks(AddressType* p_data, std::string* p_value, const std::chrono::microseconds &timeout, std::vector<Helper::AsyncReadRequest>* reqs);

            bool ReadBlocks(AddressType *p_data, Helper::PageBuffer<std::uint8_t> &p_value, const std::chrono::microseconds &timeout, std::vector<Helper::AsyncReadRequest> *reqs);

            bool ReadBlocks(const std::vector<AddressType*>& p_data, std::vector<std::string>* p_value, const std::chrono::microseconds &timeout, std::vector<Helper::AsyncReadRequest>* reqs);

            bool ReadBlocks(const std::vector<AddressType*>& p_data, std::vector<Helper::PageBuffer<std::uint8_t>>& p_value, const std::chrono::microseconds& timeout, std::vector<Helper::AsyncReadRequest>* reqs);

            bool WriteBlocks(AddressType* p_data, int p_size, const std::string& p_value, const std::chrono::microseconds& timeout, std::vector<Helper::AsyncReadRequest>* reqs);

            bool IOStatistics();

            bool ShutDown();

            int RemainBlocks() {
                return (int)(m_blockAddresses.unsafe_size());
            }

            int ReserveBlocks() {
                return (int)(m_blockAddresses_reserve.unsafe_size());
            }

            int TotalBlocks() {
                return (int)(m_totalAllocatedBlocks.load());
            }

            // Snapshot of the pool state and of the cumulative pool-health counters.
            BlockPoolStats Statistics() {
                BlockPoolStats stats;
                stats.available = m_blockAddresses.unsafe_size();
                stats.reserve = m_blockAddresses_reserve.unsafe_size();
                stats.total = m_totalAllocatedBlocks.load();
                stats.maxBlocks = m_maxBlocks;
                stats.disableCheckpoint = m_disableCheckpoint;
                stats.failedAllocCalls = m_failedAllocCalls.load(std::memory_order_relaxed);
                stats.lostBlocks = m_lostBlocks.load(std::memory_order_relaxed);
                stats.expansions = m_expansions.load(std::memory_order_relaxed);
                return stats;
            }

            // RVector asynchronous search: the posting file descriptor and the native AIO context of
            // one channel (a workspace slot id). Every workspace owns one channel, so a search that
            // submits its reads through NativeAioBatch never shares a context with another search.
            // Returns false when the file is not a native-AIO AsyncFileIO.
            bool NativeAioTarget(int p_channel, int& p_descriptor, aio_context_t& p_context) {
                auto* file = m_asyncFile;
                if (file == nullptr || p_channel < 0 || file->GetIOCPCount() == 0) return false;
                p_descriptor = file->GetFileHandler();
                p_context = file->GetIOCP(p_channel);
                return p_descriptor >= 0 && p_context != 0;
            }

            // Number of native AIO contexts of the posting file (0 when native AIO is not used).
            // A metadata-only controller reports its workspace channel
            // count instead (the remote batches need no context, but the capacity checks do).
            std::size_t NativeAioChannelCount() {
                if (m_metadataOnly) return static_cast<std::size_t>(m_metadataChannels);
                return m_asyncFile == nullptr ? 0 : m_asyncFile->GetIOCPCount();
            }

            // The posting file as a native-AIO AsyncFileIO, or null. m_fileHandle is created once in
            // Initialize, which resolves this pointer right after, so a search does not repeat the
            // dynamic_cast.
            Helper::AsyncFileIO* m_asyncFile = nullptr;

            ErrorCode Checkpoint(std::string prefix) {
                std::string filename = prefix + "_blockpool";
                SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "FileIO::BlockController::Checkpoint - Starting block pool save...\n");

                SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "FileIO::BlockController::Checkpoint - Reload reserved blocks...\n");
                AddressType currBlockAddress = 0;
                int reloadCount = 0;

                while (m_blockAddresses_reserve.try_pop(currBlockAddress)) {
                    m_blockAddresses.push(currBlockAddress);
                    ++reloadCount;
                }
                AddressType blocks = RemainBlocks();
                AddressType totalBlocks = m_totalAllocatedBlocks.load();

                SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "FileIO::BlockController::Checkpoint - Reloaded blocks: %d\n", reloadCount);
                SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "FileIO::BlockController::Checkpoint - Total allocated blocks: %llu\n", static_cast<unsigned long long>(totalBlocks));
                SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "FileIO::BlockController::Checkpoint - Remaining free blocks: %llu\n", static_cast<unsigned long long>(blocks));
                SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "FileIO::BlockController::Checkpoint - Saving to file: %s\n", filename.c_str());

                auto ptr = f_createIO();
                if (ptr == nullptr || !ptr->Initialize(filename.c_str(), std::ios::binary | std::ios::out)) {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "FileIO::BlockController::Checkpoint - Failed to open file: %s\n", filename.c_str());
                    return ErrorCode::FailedCreateFile;
                }
                IOBINARY(ptr, WriteBinary, sizeof(AddressType), reinterpret_cast<char*>(&blocks));
                IOBINARY(ptr, WriteBinary, sizeof(AddressType), reinterpret_cast<char*>(&totalBlocks));
                for (auto it = m_blockAddresses.unsafe_begin(); it != m_blockAddresses.unsafe_end(); it++) {
                    IOBINARY(ptr, WriteBinary, sizeof(AddressType), reinterpret_cast<const char*>(&(*it)));
                }

                SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "FileIO::BlockController::Checkpoint - Save Finish!\n");
                return ErrorCode::Success;
            }

            ErrorCode LoadBlockPool(std::string prefix, AddressType startNumBlocks, bool allowInit, int blockSize, int blockCapacity) {
                std::string blockfile = prefix + "_blockpool";
                if (allowInit && !fileexists(blockfile.c_str())) {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "FileIO::BlockController::LoadBlockPool: initializing fresh pool (no existing file found: %s)\n", blockfile.c_str());
                    m_available.Initialize(startNumBlocks, blockSize, blockCapacity);
                    for(AddressType i = 0; i < startNumBlocks; i++) {
                        m_blockAddresses.push(i);
                        m_available.Insert(i);
                    }
                    m_totalAllocatedBlocks.store(startNumBlocks);

                    SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "FileIO::BlockController::LoadBlockPool: initialized with %llu blocks (%.2f GB)\n", 
                        static_cast<unsigned long long>(startNumBlocks), static_cast<float>(startNumBlocks >> (30 - PageSizeEx)));
                } else {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "FileIO::BlockController::Load blockpool from %s\n", blockfile.c_str());
                    auto ptr = f_createIO();
                    if (ptr == nullptr || !ptr->Initialize(blockfile.c_str(), std::ios::binary | std::ios::in)) {
                        SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Cannot open the blockpool file: %s\n", blockfile.c_str());
                        return ErrorCode::Fail;
                    }

                    AddressType blocks = 0;
                    AddressType totalAllocated = 0;

                    // Read block count
                    IOBINARY(ptr, ReadBinary, sizeof(AddressType), reinterpret_cast<char*>(&blocks));
                    IOBINARY(ptr, ReadBinary, sizeof(AddressType), reinterpret_cast<char*>(&totalAllocated));

                    SPTAGLIB_LOG(Helper::LogLevel::LL_Info,
                        "FileIO::BlockController::LoadBlockPool: reading %llu free blocks into pool (%.2f GB), total allocated: %llu blocks\n",
                        static_cast<unsigned long long>(blocks),
                        static_cast<float>(blocks >> (30 - PageSizeEx)),
                        static_cast<unsigned long long>(totalAllocated));

                    m_available.Initialize(totalAllocated, blockSize, blockCapacity);
                    AddressType currBlockAddress = 0;
                    for (AddressType i = 0; i < blocks; ++i) {
                        IOBINARY(ptr, ReadBinary, sizeof(AddressType), reinterpret_cast<char*>(&currBlockAddress));
                        if (!m_available.Insert(currBlockAddress))
                        {
                            SPTAGLIB_LOG(Helper::LogLevel::LL_Warning, "LoadBlockPool: Double release blockid:%lld\n",
                                         currBlockAddress);
                            continue;
                        }
                        m_blockAddresses.push(currBlockAddress);
                    }

                    m_totalAllocatedBlocks.store(totalAllocated);

                    SPTAGLIB_LOG(Helper::LogLevel::LL_Info,
                        "FileIO::BlockController::LoadBlockPool: block pool initialized. Available: %llu, Total allocated: %llu\n",
                        static_cast<unsigned long long>(blocks),
                        static_cast<unsigned long long>(totalAllocated));
                }
                /*
                int i = 0;
                        for (auto it = m_blockAddresses.unsafe_begin(); it != m_blockAddresses.unsafe_end(); it++) {
                    std::cout << *it << " ";
                    i++;
                    if (i == 10) break;
                }
                std::cout << std::endl;
                */
                return ErrorCode::Success;
            } 
        };

        // Write-back LRU cache of the original SPFresh FileIO. Put/Merge keep the new posting
        // content in the cache and write it to the SSD only when the entry is evicted or flushed
        // (Save). Callers of
        // put/del/merge hold the shard lock (getlock) exclusively; get takes it shared. The
        // RVector asynchronous search reads the posting blocks directly and would miss cached
        // content, so it is disabled while the cache is on (NativeSearchChannelCapacity).
        struct CacheCounters
        {
            int64_t query{};
            int64_t query_hits{};
            int64_t put{};
            int64_t evict{};
        };

        struct CacheEntry
        {
            std::string value;
            std::list<SizeType>::iterator iter;
        };

        class LRUCache {
            int64_t capacity;
            int64_t limit;
            int64_t size;
            std::list<SizeType> keys;  // Page Address
            std::unordered_map<SizeType, CacheEntry> cache;    // Page Address -> Page Address in Cache
            FileIO* fileIO;
            Helper::RequestQueue processIocp;
            std::vector<Helper::AsyncReadRequest> reqs;
            Helper::PageBuffer<std::uint8_t> pageBuffer;
            std::atomic<int64_t> query_counter{};
            std::atomic<int64_t> query_hits_counter{};
            std::atomic<int64_t> put_counter{};
            std::atomic<int64_t> evict_counter{};

        public:
            // `channel` is the private AIO channel of this shard (BlockController::CacheChannels).
            LRUCache(int64_t capacity, int64_t limit, FileIO* fileIO, int channel) {
                this->capacity = capacity;
                this->limit = min(capacity, (limit << PageSizeEx));
                this->size = 0;
                this->fileIO = fileIO;
                this->reqs.resize(limit);
                this->pageBuffer.ReservePageBuffer(limit << PageSizeEx);
                for (uint64_t i = 0; i < limit; i++) {
                    auto& req = this->reqs[i];
                    req.m_buffer = (char *)(this->pageBuffer.GetBuffer() + (i << PageSizeEx));
                    req.m_extension = &processIocp;
                    // The channel is read from the first request of a batch (m_status % channel count).
                    req.m_status = channel;

                    memset(&(req.myiocb), 0, sizeof(struct iocb));
                    req.myiocb.aio_buf = reinterpret_cast<uint64_t>(req.m_buffer);
                    req.myiocb.aio_data = reinterpret_cast<uintptr_t>(&req);
                }
            }

            ~LRUCache() {}

            bool evict(SizeType key, void* value, int vsize, std::unordered_map<SizeType, CacheEntry>::iterator& it) {
                if (value != nullptr) {
                    ++evict_counter;
                    std::string valstr((char*)value, vsize);
                    if (fileIO->Put(key, valstr, MaxTimeout, &reqs, false) != ErrorCode::Success) {
                        SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "LRUCache: evict key:%d value size:%d to file failed\n", key, vsize);
                        return false;
                    }
                }

                size -= it->second.value.size();
                keys.erase(it->second.iter);
                cache.erase(it);
                return true;
            }

            bool get(SizeType key, Helper::PageBuffer<std::uint8_t>& buffer) {
                ++query_counter;
                auto it = cache.find(key);
                if (it == cache.end()) {
                    return false;
                }

                size_t data_size = it->second.value.size();
                buffer.ReservePageBuffer(data_size);
                memcpy(buffer.GetBuffer(), it->second.value.data(), data_size);
                buffer.SetAvailableSize(data_size);
                ++query_hits_counter;
                return true;
            }

            bool get(SizeType key, std::string& value) {
                ++query_counter;
                auto it = cache.find(key);
                if (it == cache.end()) {
                    return false;
                }

                size_t data_size = it->second.value.size();
                value.resize(data_size);
                memcpy(value.data(), it->second.value.data(), data_size);
                ++query_hits_counter;
                return true;
            }

            bool put(SizeType key, void* value, int put_size) {
                ++put_counter;
                auto it = cache.find(key);
                if (it != cache.end()) {
                    if (put_size > limit) {
                        evict(key, it->second.value.data(), it->second.value.size(), it);
                        return false;
                    }
                    keys.splice(keys.begin(), keys, it->second.iter);
                    it->second.iter = keys.begin();

                    int delta_size = put_size - (int)(it->second.value.size());
                    while ((int)(capacity - size) < delta_size && (keys.size() > 1)) {
                        auto last = keys.back();
                        auto lastit = cache.find(last);
                        if (!evict(last, lastit->second.value.data(), lastit->second.value.size(), lastit)) {
                            evict(key, it->second.value.data(), it->second.value.size(), it);
                            return false;
                        }
                    }
                    it->second.value.resize(put_size);
                    memcpy(it->second.value.data(), (char*)value, put_size);
                    size += delta_size;
                    return true;
                }
                if (put_size > limit) {
                    return false;
                }
                while (put_size > (int)(capacity - size) && (!keys.empty())) {
                    auto last = keys.back();
                    auto lastit = cache.find(last);
                    if (!evict(last, lastit->second.value.data(), lastit->second.value.size(), lastit)) {
                        return false;
                    }
                }
                auto keys_it = keys.insert(keys.begin(), key);
                cache.insert({key, {std::string((char *)value, put_size), keys_it}});
                size += put_size;
                return true;
            }

            bool del(SizeType key) {
                auto it = cache.find(key);
                if (it == cache.end()) {
                    return false; // If the key does not exist, return false
                }
                evict(key, nullptr, 0, it);
                return true;
            }

            bool merge(SizeType key, void *value, int merge_size, std::function<bool(const void* val, const int size)> checksum)
            {
                ++put_counter;
                // SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "LRUCache: merge size: %lld\n", merge_size);
                auto it = cache.find(key);
                if (it == cache.end()) {
                    // SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "LRUCache: merge key not found\n");
                    ErrorCode ret;
                    if ((ret = fileIO->Get(key, pageBuffer, MaxTimeout, &reqs, false)) != ErrorCode::Success || 
                        !checksum(pageBuffer.GetBuffer(), pageBuffer.GetAvailableSize())) {
                        SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "LRUCache: merge key %d not found in file or checksum issue = %d\n", key, (int)(ret == ErrorCode::Success));
                        return false;  // If the key does not exist, return false
                    }
                    std::string valstr(pageBuffer.GetAvailableSize() + merge_size, '\0');
                    memcpy(valstr.data(), pageBuffer.GetBuffer(), pageBuffer.GetAvailableSize());
                    memcpy(valstr.data() + pageBuffer.GetAvailableSize(), value, merge_size);
                    while (valstr.size() > (int)(capacity - size) && (!keys.empty()))
                    {
                        auto last = keys.back();
                        auto lastit = cache.find(last);
                        if (!evict(last, lastit->second.value.data(), lastit->second.value.size(), lastit))
                        {
                            return false;
                        }
                    }
                    auto keys_it = keys.insert(keys.begin(), key);
                    cache.insert({key, {valstr, keys_it}});
                    size += valstr.size();
                    return true;
                }

                if (merge_size + it->second.value.size() > limit) {
                    evict(key, it->second.value.data(), it->second.value.size(), it);
                    // SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "LRUCache: merge size exceeded\n");
                    return false;
                }
                keys.splice(keys.begin(), keys, it->second.iter);
                it->second.iter = keys.begin();
                while((int)(capacity - size) < merge_size && (keys.size() > 1)) {
                    auto last = keys.back();
                    auto lastit = cache.find(last);
                    if (!evict(last, lastit->second.value.data(), lastit->second.value.size(), lastit)) {
                        evict(key, it->second.value.data(), it->second.value.size(), it);
                        return false;
                    }
                }
                it->second.value.append((char*)value, merge_size);
                size += merge_size;
                // SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "LRUCache: merge success\n");
                return true;
            }

            CacheCounters get_stat() {
                return CacheCounters{query_counter.load(), query_hits_counter.load(), put_counter.load(), evict_counter.load()};
            }
            
            bool flush() {
                for (auto it = cache.begin(); it != cache.end(); it++) {
                    if (fileIO->Put(it->first, it->second.value, MaxTimeout, &reqs, false) != ErrorCode::Success) {
                        SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "LRUCache: evict key:%d value size:%d to file failed\n", it->first, (int)(it->second.value.size()));
                        return false;
                    }
                }
                cache.clear();
                keys.clear();
                size = 0;
                return true;
            }
            
            int64_t GetApproximateMemoryUsage() const
            {
                return static_cast<int64_t>(size);
            }
        }; 

        class ShardedLRUCache {
            int shards;
            std::vector<LRUCache*> caches;
            std::unique_ptr<std::shared_timed_mutex[]> m_rwMutexs;

        public:
            // Shard i uses AIO channel `firstChannel + i` (BlockController::CacheChannels).
            ShardedLRUCache(int shards, int64_t capacity, int64_t limit, FileIO* fileIO, int firstChannel) : shards(shards) {
                caches.resize(shards);
                m_rwMutexs.reset(new std::shared_timed_mutex[shards]);
                for (int i = 0; i < shards; i++) {
                    caches[i] = new LRUCache(capacity / shards, limit, fileIO, firstChannel + i);
                }
                if (capacity % shards != 0) {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Warning, "LRUCache: capacity is not divisible by shards\n");
                }
            }

            ~ShardedLRUCache() {
                for (int i = 0; i < shards; i++) {
                    delete caches[i];
                }
            }

            bool get(SizeType key, Helper::PageBuffer<std::uint8_t> &buffer)
            {
                SizeType cid = hash(key);
                std::shared_lock<std::shared_timed_mutex> lock(m_rwMutexs[cid]);
                return caches[cid]->get(key, buffer);
            }

            bool get(SizeType key, std::string &value)
            {
                SizeType cid = hash(key);
                std::shared_lock<std::shared_timed_mutex> lock(m_rwMutexs[cid]);
                return caches[cid]->get(key, value);
            }

            bool put(SizeType key, void* value, int put_size) {
                return caches[hash(key)]->put(key, value, put_size);
            }

            bool del(SizeType key) {
                return caches[hash(key)]->del(key);
            }

            bool merge(SizeType key, void *value, int merge_size,
                       std::function<bool(const void *val, const int size)> checksum)
            {
                return caches[hash(key)]->merge(key, value, merge_size, checksum);
            }

            bool flush() {
                for (int i = 0; i < shards; i++) {
                    std::unique_lock<std::shared_timed_mutex> lock(m_rwMutexs[i]);
                    if (!caches[i]->flush()) return false;
                }
                return true;
            }

            std::shared_timed_mutex& getlock(SizeType key)
            {
                return m_rwMutexs[hash(key)];
            }
            
            SizeType hash(SizeType key) const {
                return key % shards;
            }
            
            CacheCounters get_stat() {
                CacheCounters result;
                for (int i = 0; i < shards; i++) {
                    auto stat = caches[i]->get_stat();
                    result.query += stat.query;
                    result.query_hits += stat.query_hits;
                    result.put += stat.put;
                    result.evict += stat.evict;
                }

                return result;
            }

            int64_t GetApproximateMemoryUsage() const
            {
                int64_t result = 0;
                for (int i = 0; i < shards; i++)
                {
                    result += caches[i]->GetApproximateMemoryUsage();
                }
                return result;
            }
        };

    public:
        // Number of AIO channels that the workspaces of a store with these options use (workspace
        // slot i uses channel i); the LRU cache shards use the channels after them.
        static int WorkspaceChannels(const SPANN::Options& p_opt) {
            return BlockController::WorkspaceChannels(p_opt);
        }

        FileIO(SPANN::Options& p_opt) {
            m_mappingPath = p_opt.m_indexDirectory + FolderSep + p_opt.m_ssdMappingFile;
            m_blockLimit = max(p_opt.m_postingPageLimit, p_opt.m_searchPostingPageLimit) + p_opt.m_bufferLength + 1;
            m_bufferLimit = 1024;
            m_shutdownCalled = true;

            // KcDataMode. A remote mode creates the remote posting
            // source here; a bad setting leaves the store unavailable (m_shutdownCalled stays
            // true), so the index load stops with the logged reason. KcDataMode=file changes
            // nothing below.
            if (!ConfigureDataPlane(p_opt)) return;

            // Write-back LRU cache (CacheSizeGB, default 0 = off), as in the original SPFresh.
            m_pShardedLRUCache = nullptr;
            int64_t capacity = static_cast<int64_t>(p_opt.m_cacheSize) << 30;
            if (capacity > 0) {
                // Each shard owns one AIO channel (BlockController::CacheChannels); a shard count
                // outside 1..kMaxCacheShards leaves the store unavailable (m_shutdownCalled stays true).
                if (p_opt.m_cacheShards < 1 || p_opt.m_cacheShards > BlockController::kMaxCacheShards) {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "FileIO: CacheShards must be 1..%d with CacheSizeGB > 0 (got %d)\n",
                                 BlockController::kMaxCacheShards, p_opt.m_cacheShards);
                    return;
                }
                m_pShardedLRUCache = new ShardedLRUCache(p_opt.m_cacheShards, capacity, m_blockLimit, this,
                                                         BlockController::WorkspaceChannels(p_opt));
                SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "FileIO: Using LRU Cache with capacity %d GB, limit %d pages, shards %d\n", p_opt.m_cacheSize, m_blockLimit, p_opt.m_cacheShards);
            }

            if (p_opt.m_recovery) {
                std::string recoverpath = p_opt.m_persistentBufferPath + FolderSep + p_opt.m_ssdMappingFile;
                if (fileexists(recoverpath.c_str())) {
                    Load(recoverpath, 1024 * 1024, MaxSize);
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Load block mapping successfully from %s!\n", recoverpath.c_str());
                }
                else {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Cannot recover block mapping from %s!\n", recoverpath.c_str());
                    return;
                }
            }
            else {
                if (fileexists(m_mappingPath.c_str())) {
                    Load(m_mappingPath, 1024 * 1024, MaxSize);
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Load block mapping successfully from %s!\n", m_mappingPath.c_str());
            /*
                    for (int i = 0; i < 10; i++) {
                        std::cout << "i=" << i << ": ";
                        for (int j = 0; j < 10; j++) {
                            std::cout << m_pBlockMapping[i][j] << " ";
                        }
                        std::cout << std::endl;
                    }
                    for (int i = m_pBlockMapping.R() - 10; i < m_pBlockMapping.R(); i++) {
                        std::cout << "i=" << i << ": ";
                        for (int j = 0; j < 10; j++) {
                            std::cout << m_pBlockMapping[i][j] << " ";
                        }
                        std::cout << std::endl;
                    }
            */
                }
                else {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Initialize block mapping successfully!\n");
                    m_pBlockMapping.Initialize(0, 1, 1024 * 1024, MaxSize);
                }
            }
            for (int i = 0; i < m_bufferLimit; i++) {
                m_buffer.push((uintptr_t)(new AddressType[m_blockLimit]));
            }
            m_compactionThreadPool = std::make_shared<Helper::ThreadPool>();
            // The thread shows up as "fio-compact-00" in ps/top/pidstat (the prefix stays
            // within 12 characters so that the "-NN" suffix fits the 15-character limit).
            m_compactionThreadPool->init(1, "fio-compact");

            // A remote data plane opens no posting file.
            const bool controllerReady = m_remotePostings
                                             ? m_pBlockController.InitializeMetadataOnly(p_opt)
                                             : m_pBlockController.Initialize(p_opt);
            if (!controllerReady) {
                SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Fail to Initialize FileIO!\n");
                return;
            }

            m_shutdownCalled = false;
        }

        // The remote posting source of this store, or null for the
        // local posting file (KcDataMode=file). Set once by the constructor.
        RemotePostingSource* RemotePostings() const { return m_remotePostings.get(); }
        PostingDataMode DataMode() const { return m_dataMode; }

        ~FileIO() {
            ShutDown();
        }

        bool Available() override
        {
            return !m_shutdownCalled;
        }

        void ShutDown() override {
            if (m_shutdownCalled) {
                return;
            }
            m_shutdownCalled = true;
            while (!m_key_reserve.empty())
            {
                SizeType cleanKey = 0xffffffff;
                if (m_key_reserve.try_pop(cleanKey))
                {
                    At(cleanKey) = 0xffffffffffffffff;
                }
            }
            // A remote data plane leaves the index directory untouched
            // (the mapping was only read), so the mapping is not saved again.
            if (!m_mappingPath.empty() && !m_remotePostings) Save(m_mappingPath);
            // TODO: Should we add a lock here?
            for (int i = 0; i < m_pBlockMapping.R(); i++) {
                if (At(i) != 0xffffffffffffffff) {
                    //SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "delete at %d for addr: %llu\n", i, At(i));
                    delete[]((AddressType*)At(i));
                    At(i) = 0xffffffffffffffff;
                }
            }
            while (!m_buffer.empty()) {
                uintptr_t ptr = 0xffffffffffffffff;
                if (m_buffer.try_pop(ptr)) delete[]((AddressType*)ptr);
            }
            m_pBlockController.ShutDown();
            if (m_pShardedLRUCache) {
                delete m_pShardedLRUCache;
                m_pShardedLRUCache = nullptr;
            }
        }

        // RVector asynchronous search: copies the size (bytes) and the 4 KB block ids of posting
        // `p_key` from the block mapping. The copy is taken once, before the reads are submitted, so
        // the caller never holds a pointer into the mapping. Returns false for a missing key.
        bool DescribePostingBlocks(SizeType p_key, std::uint64_t& p_bytes, std::vector<AddressType>& p_blocks) {
            if (p_key < 0 || p_key >= m_pBlockMapping.R()) return false;
            AddressType* addr = (AddressType*)(At(p_key));
            if (((uintptr_t)addr) == 0xffffffffffffffff || addr == nullptr || addr[0] < 0) return false;
            p_bytes = static_cast<std::uint64_t>(addr[0]);
            const std::uint64_t blockCount = (p_bytes + PageSize - 1) >> PageSizeEx;
            p_blocks.assign(addr + 1, addr + 1 + blockCount);   // addr[1..] are the block ids
            return true;
        }

        // Forwards to the block controller (see BlockController::NativeAioTarget).
        bool NativeAioTarget(int p_channel, int& p_descriptor, aio_context_t& p_context) {
            return m_pBlockController.NativeAioTarget(p_channel, p_descriptor, p_context);
        }

        std::size_t NativeAioChannelCount() { return m_pBlockController.NativeAioChannelCount(); }

        inline uintptr_t& At(SizeType key) {
            return *(m_pBlockMapping[key]);
        }
        
        ErrorCode Get(const SizeType key, std::string* value, const std::chrono::microseconds &timeout, std::vector<Helper::AsyncReadRequest>* reqs, bool useCache) {
            SizeType r = m_pBlockMapping.R();
            if (key >= r) {
                SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Key OverFlow! Key:%d R:%d\n", key, r);
                return ErrorCode::Key_OverFlow;
            }
            AddressType* addr = (AddressType*)(At(key));
            if (((uintptr_t)addr) == 0xffffffffffffffff) {
                 SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Key NotFound! Key:%d\n", key);
                return ErrorCode::Key_NotFound;
            }

            int size = (int)(addr[0]);
            if (size < 0) return ErrorCode::Posting_SizeError;

            if (useCache && m_pShardedLRUCache) {
                if (m_pShardedLRUCache->get(key, *value)) {
                    return ErrorCode::Success;
                }
            }
            
            auto result = m_pBlockController.ReadBlocks((AddressType*)At(key), value, timeout, reqs);
            return result ? ErrorCode::Success : ErrorCode::Fail;
        }

        ErrorCode Get(const SizeType key, std::string* value, const std::chrono::microseconds &timeout, std::vector<Helper::AsyncReadRequest>* reqs) override {
            return Get(key, value, timeout, reqs, true);
        }

        ErrorCode Get(const std::string& key, std::string* value, const std::chrono::microseconds& timeout, std::vector<Helper::AsyncReadRequest>* reqs) override {
            return Get(std::stoi(key), value, timeout, reqs, true);
        }

        ErrorCode Get(const SizeType key, Helper::PageBuffer<std::uint8_t> &value,
                      const std::chrono::microseconds &timeout, std::vector<Helper::AsyncReadRequest> *reqs, bool useCache = true) override
        {
            SizeType r = m_pBlockMapping.R();
            if (key >= r)
            {
                SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Key OverFlow! Key:%d R:%d\n", key, r);
                return ErrorCode::Key_OverFlow;
            }
            AddressType *addr = (AddressType *)(At(key));
            if (((uintptr_t)addr) == 0xffffffffffffffff)
            {
                SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Key NotFound! Key:%d\n", key);
                return ErrorCode::Key_NotFound;
            }

            int size = (int)(addr[0]);
            if (size < 0) return ErrorCode::Posting_SizeError;

            if (useCache && m_pShardedLRUCache)
            {
                if (m_pShardedLRUCache->get(key, value))
                {
                    return ErrorCode::Success;
                }
            }

            auto result = m_pBlockController.ReadBlocks((AddressType *)At(key), value, timeout, reqs);
            return result ? ErrorCode::Success : ErrorCode::Fail;
        }

        ErrorCode MultiGet(const std::vector<SizeType>& keys, std::vector<Helper::PageBuffer<std::uint8_t>>& values,
            const std::chrono::microseconds &timeout, std::vector<Helper::AsyncReadRequest>* reqs) override {
            // The synchronous search path with a remote data plane.
            if (m_remotePostings) return RemoteMultiGet(keys, values);
            std::vector<AddressType*> blocks;
            SizeType r;
            int i = 0;
            for (SizeType key : keys) {
                r = m_pBlockMapping.R();
                if (key < r) {
                    if (m_pShardedLRUCache && m_pShardedLRUCache->get(key, values[i]))
                    {
                        blocks.push_back(nullptr);
                    } else {
                        AddressType* addr = (AddressType*)(At(key));
                        blocks.push_back(addr);
                    }
                }
                else {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Fail to read key:%d total key number:%d\n", key, r);
                }
                i++;
            }
            auto result = m_pBlockController.ReadBlocks(blocks, values, timeout, reqs);
            return result ? ErrorCode::Success : ErrorCode::Fail;
        }

        // Block pool state and allocation counters (diagnostics only).
        BlockPoolStats BlockPoolStatistics() { return m_pBlockController.Statistics(); }


        ErrorCode MultiGet(const std::vector<SizeType>& keys, std::vector<std::string>* values,
            const std::chrono::microseconds& timeout, std::vector<Helper::AsyncReadRequest>* reqs) {
            std::vector<AddressType*> blocks;
            SizeType r;
            values->resize(keys.size());
            int i = 0;
            for (SizeType key : keys) {
                r = m_pBlockMapping.R();
                if (key < r) {
                    if (m_pShardedLRUCache && m_pShardedLRUCache->get(key, (*values)[i])) {
                        blocks.push_back(nullptr);
                    }
                    else {
                        AddressType* addr = (AddressType*)(At(key));
                        blocks.push_back(addr);
                    }
                }
                else {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Fail to read key:%d total key number:%d\n", key, r);
                }
                i++;
            }
            auto result = m_pBlockController.ReadBlocks(blocks, values, timeout, reqs);
            return result ? ErrorCode::Success : ErrorCode::Fail;
        }

        ErrorCode MultiGet(const std::vector<std::string>& keys, std::vector<std::string>* values, 
            const std::chrono::microseconds &timeout, std::vector<Helper::AsyncReadRequest>* reqs) override {
            std::vector<SizeType> int_keys;
            for (const auto& key : keys) {
                int_keys.push_back(std::stoi(key));
            }
            return MultiGet(int_keys, values, timeout, reqs);
        }

        /*
        ErrorCode Scan(const SizeType start_key, const int record_count, std::vector<ByteArray> &values, const std::chrono::microseconds &timeout = (std::chrono::microseconds::max)(), std::vector<Helper::AsyncReadRequest>* reqs = nullptr) {
            std::vector<SizeType> keys;
            std::vector<AddressType*> blocks;
            SizeType curr_key = start_key;
            while(keys.size() < record_count && curr_key < m_pBlockMapping.R()) {
                if (At(curr_key) == 0xffffffffffffffff) {
                    curr_key++;
                    continue;
                }
                keys.push_back(curr_key);
                blocks.push_back((AddressType*)At(curr_key));
                curr_key++;
            }
            auto result = m_pBlockController.ReadBlocks(blocks, values, timeout, reqs);
            return result ? ErrorCode::Success : ErrorCode::Fail;
        }
        */

        ErrorCode Put(const SizeType key, const std::string& value, const std::chrono::microseconds& timeout, std::vector<Helper::AsyncReadRequest>* reqs, bool useCache) {
            int blocks = (int)(((value.size() + PageSize - 1) >> PageSizeEx));
            if (blocks >= m_blockLimit) {
                SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Fail to put key:%d value:%lld since value too long!\n", key, value.size());
                return ErrorCode::Posting_OverFlow;
            }
            // Calculate whether more mapping blocks are needed
            int delta = key + 1 - m_pBlockMapping.R();
            if (delta > 0) {
                // std::lock_guard<std::mutex> lock(m_updateMutex);
                m_updateMutex.lock();
                delta = key + 1 - m_pBlockMapping.R();
                if (delta > 0) {
                    m_pBlockMapping.AddBatch(delta);
                }
                m_updateMutex.unlock();
            }

            // The cache shard stays locked for the whole update of this posting.
            std::shared_timed_mutex *lock = nullptr;
            if (useCache && m_pShardedLRUCache)
            {
                lock = &(m_pShardedLRUCache->getlock(key));
                lock->lock();

                if (m_pShardedLRUCache->put(key, (void *)(value.data()), (SPTAG::SizeType)(value.size())))
                {
                    if (At(key) == 0xffffffffffffffff)
                    {
                        uintptr_t tmpblocks = 0xffffffffffffffff;
                        if (m_buffer.unsafe_size() > m_bufferLimit)
                        {
                            while (!m_buffer.try_pop(tmpblocks));
                        }
                        else
                        {
                            tmpblocks = (uintptr_t)(new AddressType[m_blockLimit]);
                        }
                        // The 0th element of the block address list represents the data size; set it to -1.
                        memset((AddressType *)tmpblocks, -1, sizeof(AddressType) * m_blockLimit);
                        At(key) = tmpblocks;
                    }
                    int64_t *postingSize = (int64_t *)At(key);
                    int oldblocks = (*postingSize < 0) ? 0 : ((*postingSize + PageSize - 1) >> PageSizeEx);
                    if (blocks - oldblocks > 0)
                    {
                        if (!m_pBlockController.GetBlocks(postingSize + oldblocks + 1, blocks - oldblocks))
                        {
                            SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "[Put] Not enough blocks in the pool can be allocated!\n");
                            if (lock) lock->unlock();
                            return ErrorCode::DiskIOFail;
                        }
                    }
                    else if (blocks - oldblocks < 0)
                    {
                        if (!m_pBlockController.ReleaseBlocks(postingSize + blocks + 1, oldblocks - blocks))
                        {
                            SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "[Put] Release blocks back to the pool failed!\n");
                            if (lock) lock->unlock();
                            return ErrorCode::DiskIOFail;
                        }
                    }
                    *postingSize = (int64_t)(value.size());
                    lock->unlock();
                    return ErrorCode::Success;
                }
            }
            uintptr_t tmpblocks = 0xffffffffffffffff;
            // If this key has not been assigned mapping blocks yet, allocate a batch.
            if (At(key) == 0xffffffffffffffff) {
                // If there are spare blocks in m_buffer, use them directly; otherwise, allocate a new batch.
                if (m_buffer.unsafe_size() > m_bufferLimit) {
                    while (!m_buffer.try_pop(tmpblocks));
                }
                else {
                    tmpblocks = (uintptr_t)(new AddressType[m_blockLimit]);
                }
                // The 0th element of the block address list represents the data size; set it to -1.
                memset((AddressType*)tmpblocks, -1, sizeof(AddressType) * m_blockLimit);
            } else {
                tmpblocks = At(key);
            }
            int64_t* postingSize = (int64_t*)tmpblocks;
            // If postingSize is less than 0, it means the mapping block is newly allocated—directly
            if (*postingSize < 0) {
                if (!m_pBlockController.GetBlocks(postingSize + 1, blocks))
                {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error,
                                 "[Put] Not enough blocks in the pool can be allocated!\n");
                    if (lock) lock->unlock();
                    return ErrorCode::DiskIOFail;
                }
                *postingSize = value.size();
                if (!m_pBlockController.WriteBlocks(postingSize + 1, blocks, value, timeout, reqs))
                {
                    m_pBlockController.ReleaseBlocks(postingSize + 1, blocks);
                    memset(postingSize + 1, -1, sizeof(AddressType) * blocks);
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "[Put] Write new block failed!\n");
                    if (lock) lock->unlock();
                    return ErrorCode::DiskIOFail;
                }            
                At(key) = tmpblocks;
            }
            else {
                uintptr_t partialtmpblocks = 0xffffffffffffffff;
                // Take a batch of mapping blocks from the buffer, and return a batch back later.
                while (!m_buffer.try_pop(partialtmpblocks));
                // Acquire a new batch of disk blocks and write data directly.
                // To ensure the effectiveness of the checkpoint, new blocks must be allocated for writing here.
                if (!m_pBlockController.GetBlocks((AddressType*)partialtmpblocks + 1, blocks))
                {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "[Put] Not enough blocks in the pool can be allocated!\n");
                    m_buffer.push(partialtmpblocks);
                    if (lock) lock->unlock();
                    return ErrorCode::DiskIOFail;
                }
                *((int64_t*)partialtmpblocks) = value.size();
                if (!m_pBlockController.WriteBlocks((AddressType*)partialtmpblocks + 1, blocks, value, timeout, reqs))
                {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "[Put] Write new block failed!\n");
                    m_pBlockController.ReleaseBlocks((AddressType*)partialtmpblocks + 1, blocks);
                    m_buffer.push(partialtmpblocks);
                    if (lock) lock->unlock();
                    return ErrorCode::DiskIOFail;
                }

                // Release the original blocks
                m_pBlockController.ReleaseBlocks(postingSize + 1, (*postingSize + PageSize - 1) >> PageSizeEx);
                while (InterlockedCompareExchange(&At(key), partialtmpblocks, (uintptr_t)postingSize) != (uintptr_t)postingSize) {
                    postingSize = (int64_t*)At(key);
                }
                m_buffer.push((uintptr_t)postingSize);
            }
            if (lock) lock->unlock();
            return ErrorCode::Success;
        }

        ErrorCode Put(const SizeType key, const std::string& value, const std::chrono::microseconds& timeout, std::vector<Helper::AsyncReadRequest>* reqs) override {
            return Put(key, value, timeout, reqs, true);
        }

        ErrorCode Put(const std::string &key, const std::string& value, const std::chrono::microseconds& timeout, std::vector<Helper::AsyncReadRequest>* reqs) override {
            return Put(std::stoi(key), value, timeout, reqs, true);
        }

        ErrorCode Check(const SizeType key, int size, std::vector<std::uint8_t> *visited) override
        {
            SizeType r = m_pBlockMapping.R();

            if (key >= r || At(key) == 0xffffffffffffffff)
            {
                SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "[Check] Key range error: key: %d, mapping size: %d\n", key, r);
                return ErrorCode::Key_OverFlow;
            }

            int64_t *postingSize = (int64_t *)At(key);
            if ((*postingSize) != size)
            {
                SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "[Check] Key %d failed: postingSize %d is not match real size %d\n", key, (int)(*postingSize), size);
                return ErrorCode::Posting_SizeError;
            }

            int blocks = ((*postingSize + PageSize - 1) >> PageSizeEx);
            for (int i = 1; i <= blocks; i++)
            {
                if (postingSize[i] < 0 || postingSize[i] >= m_pBlockController.TotalBlocks())
                {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error,
                                 "[Check] Key %d failed: error block id %d (should be 0 ~ %d)\n", key,
                                 (int)(postingSize[i]), m_pBlockController.TotalBlocks());
                    return ErrorCode::Block_IDError;
                }
                if (visited == nullptr) continue;

                if (postingSize[i] >= visited->size()) 
                {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "[Check] Key %d failed: BLOCK %lld exceed total block size %zu!\n", key,
                                postingSize[i], visited->size());
                    continue;
                }
                
                if (visited->at(postingSize[i]) > 0)
                {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "[Check] Key %d failed: Block %lld double used!\n", key, postingSize[i]);
                    return ErrorCode::Block_IDError;
                }
                else
                {
                    InterlockedExchange8((char*)(&(visited->at(postingSize[i]))), 1);
                }
            }
            return ErrorCode::Success;
        }

        int64_t GetApproximateMemoryUsage() const override
        {
            int64_t result = m_pBlockMapping.BufferSize();
            if (m_pShardedLRUCache)
            {
                result += m_pShardedLRUCache->GetApproximateMemoryUsage();
            }

            return result;
        }
        
        ErrorCode Merge(const SizeType key, const std::string &value, const std::chrono::microseconds &timeout,
                        std::vector<Helper::AsyncReadRequest> *reqs,
                        std::function<bool(const void *val, const int size)> checksum)
        {
            SizeType r = m_pBlockMapping.R();
            if (key >= r)
            {
                SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Key range error: key: %d, mapping size: %d\n", key, r);
                return ErrorCode::Key_OverFlow;
            }

            // Lock the cache shard of this posting for the whole append.
            std::shared_timed_mutex *lock = nullptr;
            if (m_pShardedLRUCache)
            {
                lock = &(m_pShardedLRUCache->getlock(key));
                lock->lock();
            }

            int64_t* postingSize = (int64_t*)At(key);
            if (((uintptr_t)postingSize) == 0xffffffffffffffff || *postingSize < 0)
            {
                SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "[Merge] Key %d failed: postingSize < 0\n", key);
                if (lock) lock->unlock();
                return ErrorCode::Key_NotFound;
                //return Put(key, value, timeout, reqs);
            }

            auto newSize = *postingSize + value.size();
            int newblocks = ((newSize + PageSize - 1) >> PageSizeEx);
            if (newblocks >= m_blockLimit) {
                SPTAGLIB_LOG(Helper::LogLevel::LL_Error,
                    "[Merge] Key %d failed: new size %lld bytes requires %d blocks (limit: %d)\n",
                    key, static_cast<long long>(newSize), newblocks, m_blockLimit);

                SPTAGLIB_LOG(Helper::LogLevel::LL_Error,
                    "[Merge] Original size: %lld bytes, Merge size: %lld bytes\n",
                    static_cast<long long>(*postingSize), static_cast<long long>(value.size()));
                if (lock) lock->unlock();
                return ErrorCode::Posting_OverFlow;
            }
            // The cache takes the append (a posting that is not cached is loaded from the SSD and
            // verified with `checksum` first); on failure the append goes to the SSD below.
            if (m_pShardedLRUCache && m_pShardedLRUCache->merge(key, (void *)(value.data()), value.size(), checksum))
            {
                int oldblocks = ((*postingSize + PageSize - 1) >> PageSizeEx);
                int allocblocks = newblocks - oldblocks;
                if (allocblocks > 0 && !m_pBlockController.GetBlocks(postingSize + 1 + oldblocks, allocblocks))
                {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "[Merge] Not enough blocks in the pool can be allocated!\n");
                    if (lock) lock->unlock();
                    return ErrorCode::DiskIOFail;
                }
                *postingSize = newSize;
                if (lock) lock->unlock();
                return ErrorCode::Success;
            }

            postingSize = (int64_t *)At(key);
            auto sizeInPage = (*postingSize) % PageSize;    // Actual size of the last block
            int oldblocks = (*postingSize >> PageSizeEx);
            int allocblocks = newblocks - oldblocks;
            // If the last block is not full, we need to read it first, then append the new data, and write it back.
            if (sizeInPage != 0) {
                std::string newValue;
                AddressType readreq[] = { sizeInPage, *(postingSize + 1 + oldblocks) };
                if (!m_pBlockController.ReadBlocks(readreq, &newValue, timeout, reqs))
                {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "[Merge] Cannot read original posting!\n");
                    if (lock) lock->unlock();
                    return ErrorCode::DiskIOFail;
                }
                //std::string lastblock = before.substr(before.size() - sizeInPage);
                //PrintPostingDiff(lastblock, newValue, "0");
                newValue += value;

                uintptr_t tmpblocks = 0xffffffffffffffff;
                while (!m_buffer.try_pop(tmpblocks));
                memcpy((AddressType*)tmpblocks, postingSize, sizeof(AddressType) * (oldblocks + 1));
                if (!m_pBlockController.GetBlocks((AddressType *)tmpblocks + 1 + oldblocks, allocblocks))
                {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "[Merge] Not enough blocks in the pool can be allocated!\n");
                    m_buffer.push(tmpblocks);
                    if (lock) lock->unlock();
                    return ErrorCode::DiskIOFail;
                }   
                if (!m_pBlockController.WriteBlocks((AddressType *)tmpblocks + 1 + oldblocks, allocblocks, newValue,
                                                    timeout, reqs))
                {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error,
                                "[Merge] Write new block failed!\n");
                    m_pBlockController.ReleaseBlocks((AddressType *)tmpblocks + 1 + oldblocks, allocblocks);
                    m_buffer.push(tmpblocks);
                    if (lock) lock->unlock();
                    return ErrorCode::DiskIOFail;
                }
                *((int64_t *)tmpblocks) = newSize;

                // This is also to ensure checkpoint correctness, so we release the partially used block and allocate a new one.
                m_pBlockController.ReleaseBlocks(postingSize + 1 + oldblocks, 1);
                while (InterlockedCompareExchange(&At(key), tmpblocks, (uintptr_t)postingSize) != (uintptr_t)postingSize) {
                    postingSize = (int64_t*)At(key);
                }
                m_buffer.push((uintptr_t)postingSize);
            }
            else {  // Otherwise, directly allocate a new batch of blocks to append after the current ones.
                if (!m_pBlockController.GetBlocks(postingSize + 1 + oldblocks, allocblocks))
                {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error,
                                 "[Merge] Not enough blocks in the pool can be allocated!\n");
                    if (lock) lock->unlock();
                    return ErrorCode::DiskIOFail;
                }
                             
                if (!m_pBlockController.WriteBlocks(postingSize + 1 + oldblocks, allocblocks, value, timeout, reqs))
                {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "[Merge] Write new block failed!\n");
                    m_pBlockController.ReleaseBlocks(postingSize + 1 + oldblocks, allocblocks);
                    if (lock) lock->unlock();
                    return ErrorCode::DiskIOFail;
                }
                *postingSize = newSize;
            }
            if (lock) lock->unlock();
            return ErrorCode::Success;
        }


        ErrorCode Delete(SizeType key) override {
            SizeType r = m_pBlockMapping.R();
            if (key >= r) return ErrorCode::Key_OverFlow;

            // The cached copy of a deleted posting is worthless: drop it without a write-back.
            std::shared_timed_mutex *lock = nullptr;
            if (m_pShardedLRUCache)
            {
                lock = &(m_pShardedLRUCache->getlock(key));
                lock->lock();
                m_pShardedLRUCache->del(key);
            }

            int64_t* postingSize = (int64_t*)At(key);
            if (((uintptr_t)postingSize) == 0xffffffffffffffff || *postingSize < 0)
            {
                if (lock) lock->unlock();
                return ErrorCode::Key_NotFound;
            }

            int blocks = ((*postingSize + PageSize - 1) >> PageSizeEx);
            m_pBlockController.ReleaseBlocks(postingSize + 1, blocks);
            m_buffer.push((uintptr_t)postingSize);
            //m_key_reserve.push(key);
            /*
            while (m_key_reserve.unsafe_size() > m_bufferLimit)
            {
                SizeType cleanKey = 0;
                if (m_key_reserve.try_pop(cleanKey))
                {
                    At(cleanKey) = 0xffffffffffffffff;
                }
            }
            */
            At(key) = 0xffffffffffffffff;
            if (lock) lock->unlock();
            return ErrorCode::Success;
        }

        ErrorCode Delete(const std::string &key) {
            return Delete(std::stoi(key));
        }

        void ForceCompaction() {
            Save(m_mappingPath);
        }

        void GetStat() {
            int remainBlocks = m_pBlockController.RemainBlocks();
            int reserveBlocks = m_pBlockController.ReserveBlocks();
            int totalBlocks = m_pBlockController.TotalBlocks();
            int remainGB = ((long long)(remainBlocks + reserveBlocks) >> (30 - PageSizeEx));
            // int remainGB = remainBlocks >> 20 << 2;
            SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Total %d blocks, Remain %d blocks, Reserve %d blocks, totally %d GB\n", totalBlocks, remainBlocks, reserveBlocks, remainGB);
            if (m_pShardedLRUCache) {
                auto cache_stat = m_pShardedLRUCache->get_stat();
                if (cache_stat.query + cache_stat.put)
                {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "LRUCache query: %lld/%lld (%f), put: %lld/%lld (%f)\n",
                        cache_stat.query_hits,
                        cache_stat.query,
                        cache_stat.query ? cache_stat.query_hits / (float) cache_stat.query : 0.0,
                        cache_stat.evict,
                        cache_stat.put,
                        cache_stat.put ? cache_stat.evict / (float) cache_stat.put : 0.0
                    );
                }
            }
            m_pBlockController.IOStatistics();
        }

        ErrorCode Load(std::string path, SizeType blockSize, SizeType capacity) {
            SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Load mapping From %s\n", path.c_str());
            auto ptr = f_createIO();
            if (ptr == nullptr || !ptr->Initialize(path.c_str(), std::ios::binary | std::ios::in)) return ErrorCode::FailedOpenFile;

            SizeType CR, mycols;
            IOBINARY(ptr, ReadBinary, sizeof(SizeType), (char*)&CR);
            IOBINARY(ptr, ReadBinary, sizeof(SizeType), (char*)&mycols);
            if (mycols > m_blockLimit) m_blockLimit = mycols;

            m_pBlockMapping.Initialize(CR, 1, blockSize, capacity);
            for (int i = 0; i < CR; i++) {
                At(i) = (uintptr_t)(new AddressType[m_blockLimit]);
                IOBINARY(ptr, ReadBinary, sizeof(AddressType) * mycols, (char*)At(i));
            }
            SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Load mapping (%d,%d) Finish!\n", CR, mycols);
            return ErrorCode::Success;
        }
        
        ErrorCode Save(std::string path) {
            SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Save mapping To %s\n", path.c_str());
            if (m_pShardedLRUCache) {
                // Cached postings must reach the SSD before the mapping is saved; flush() writes
                // every entry back and empties the cache.
                if (!m_pShardedLRUCache->flush()) {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Fail to flush cache when saving mapping!\n");
                    return ErrorCode::Fail;
                }
            }

            auto ptr = f_createIO();
            if (ptr == nullptr || !ptr->Initialize(path.c_str(), std::ios::binary | std::ios::out)) return ErrorCode::FailedCreateFile;

            SizeType CR = m_pBlockMapping.R();
            IOBINARY(ptr, WriteBinary, sizeof(SizeType), (char*)&CR);
            IOBINARY(ptr, WriteBinary, sizeof(SizeType), (char*)&m_blockLimit);
            std::vector<AddressType> empty(m_blockLimit, 0xffffffffffffffff);
            for (int i = 0; i < CR; i++) {
                if (At(i) == 0xffffffffffffffff) {
                    IOBINARY(ptr, WriteBinary, sizeof(AddressType) * m_blockLimit, (char*)(empty.data()));
                }
                else {
                    int64_t* postingSize = (int64_t*)At(i);
                    IOBINARY(ptr, WriteBinary, sizeof(AddressType) * m_blockLimit, (char*)postingSize);
                }
            }
            SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Save mapping (%d,%d) Finish!\n", CR, m_blockLimit);
        /*
            for (int i = 0; i < 10; i++) {
                std::cout << "i=" << i << ": ";
                for (int j = 0; j < 10; j++) {
                    std::cout << m_pBlockMapping[i][j] << " ";
                }
                std::cout << std::endl;
            }
            for (int i = m_pBlockMapping.R() - 10; i < m_pBlockMapping.R(); i++) {
                std::cout << "i=" << i << ": ";
                for (int j = 0; j < 10; j++) {
                    std::cout << m_pBlockMapping[i][j] << " ";
                }
                std::cout << std::endl;
            }
        */
            return ErrorCode::Success;
        }

        ErrorCode Checkpoint(std::string prefix) override {
            // A remote data plane has no posting file to checkpoint.
            if (m_remotePostings) {
                SPTAGLIB_LOG(Helper::LogLevel::LL_Error,
                             "FileIO: Checkpoint refused with KcDataMode=%s (read-only)\n",
                             PostingDataModeName(m_dataMode));
                return ErrorCode::Fail;
            }
            std::string filename = prefix + FolderSep + m_mappingPath.substr(m_mappingPath.find_last_of(FolderSep) + 1);
            SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "FileIO: saving block mapping to %s\n", filename.c_str());
            Save(filename);
            return m_pBlockController.Checkpoint(filename + "_postings");
        }

        int64_t GetNumBlocks() override
        {
            return m_pBlockController.TotalBlocks();
        }

    private:
        std::string m_mappingPath;
        SizeType m_blockLimit;
        COMMON::Dataset<uintptr_t> m_pBlockMapping;
        SizeType m_bufferLimit;
        Helper::Concurrent::ConcurrentQueue<uintptr_t> m_buffer;
        Helper::Concurrent::ConcurrentQueue<SizeType> m_key_reserve;

        std::shared_ptr<Helper::ThreadPool> m_compactionThreadPool;
        BlockController m_pBlockController;
        // Write-back LRU cache; null without CacheSizeGB.
        ShardedLRUCache *m_pShardedLRUCache{nullptr};

        bool m_shutdownCalled;
        std::shared_mutex m_updateMutex;

        // Posting data plane. m_dataMode is the parsed KcDataMode;
        // m_remotePostings is null for KcDataMode=file. Both are set only by the constructor.
        PostingDataMode m_dataMode = PostingDataMode::File;
        std::shared_ptr<RemotePostingSource> m_remotePostings;

        // Parses KcDataMode and, for a remote mode, checks the options and creates the remote
        // source through the registered factory. Returns false (logged) on a refused setting.
        bool ConfigureDataPlane(const SPANN::Options& p_opt) {
            const std::string& modeName = p_opt.m_kcDataMode;
            if (!ParsePostingDataMode(modeName, m_dataMode)) {
                SPTAGLIB_LOG(Helper::LogLevel::LL_Error,
                             "FileIO: unknown KcDataMode '%s' (file|grpc|grpc-opt|rdma)\n",
                             modeName.c_str());
                return false;
            }
            if (m_dataMode == PostingDataMode::File) return true;

            // Settings the remote modes cannot serve: writes (updates, recovery, the write-back
            // cache) need the local posting file, rdma is only reserved, and the in-memory store
            // is built from the local posting file.
            const char* refused = nullptr;
            if (m_dataMode == PostingDataMode::Rdma)
                refused = "KcDataMode=rdma is reserved and not implemented";
            else if (p_opt.m_update)
                refused = "remote posting reads need Update=false";
            else if (p_opt.m_cacheSize > 0)
                refused = "remote posting reads need CacheSizeGB=0";
            else if (p_opt.m_recovery)
                refused = "remote posting reads need Recovery=false";
            else if (p_opt.m_kcStoreAddress.empty())
                refused = "a remote KcDataMode needs KcStoreAddress";
            else if (p_opt.m_postingInMemory)
                refused = "PostingInMemory=true needs KcDataMode=file";
            if (refused != nullptr) {
                SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "FileIO: %s\n", refused);
                return false;
            }

            // The factory exists only in programs built with RVECTOR_KC that registered it.
            const RemotePostingSourceFactory& factory = RemotePostingSourceFactorySlot();
            if (!factory) {
                SPTAGLIB_LOG(Helper::LogLevel::LL_Error,
                             "FileIO: KcDataMode=%s needs a program built with RVECTOR_KC=ON that "
                             "registers the kcnet posting source\n", modeName.c_str());
                return false;
            }

            RemotePostingSettings settings;
            settings.mode = m_dataMode;
            settings.address = p_opt.m_kcStoreAddress;
            settings.postingObject = p_opt.m_kcPostingObject;
            settings.workerThreads = p_opt.m_kcWorkerThreads;

            std::string error;
            m_remotePostings = factory(settings, error);
            if (!m_remotePostings) {
                SPTAGLIB_LOG(Helper::LogLevel::LL_Error,
                             "FileIO: remote posting source failed: %s\n", error.c_str());
                return false;
            }
            SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "FileIO: posting data plane %s\n",
                         m_remotePostings->Describe().c_str());
            return true;
        }

        // Synchronous remote read of whole postings into the workspace page buffers, with the
        // result the local MultiGet gives: every buffer's available size is its posting's byte
        // size (0 for a missing posting) and its pages hold the posting's blocks in order. One
        // request per run of consecutive blocks, like the asynchronous search.
        ErrorCode RemoteMultiGet(const std::vector<SizeType>& keys,
                                 std::vector<Helper::PageBuffer<std::uint8_t>>& values) {
            std::vector<Helper::AsyncReadRequest> requests;
            std::vector<AddressType> blocks;
            for (std::size_t i = 0; i < keys.size() && i < values.size(); ++i) {
                std::uint64_t bytes = 0;
                if (!DescribePostingBlocks(keys[i], bytes, blocks)) {
                    values[i].SetAvailableSize(0);
                    continue;
                }
                if ((blocks.size() << PageSizeEx) > values[i].GetPageSize()) {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error,
                                 "FileIO: posting %d does not fit its page buffer\n", (int)keys[i]);
                    return ErrorCode::Fail;
                }
                values[i].SetAvailableSize(bytes);

                // Block b of the posting goes to page b of its buffer; a run of blocks that are
                // consecutive in the posting file is read as one range.
                char* base = reinterpret_cast<char*>(values[i].GetBuffer());
                std::size_t first = 0;
                while (first < blocks.size()) {
                    std::size_t count = 1;
                    while (first + count < blocks.size() &&
                           blocks[first + count] == blocks[first] + static_cast<AddressType>(count))
                        ++count;
                    Helper::AsyncReadRequest request;
                    request.m_offset = static_cast<std::uint64_t>(blocks[first]) * PageSize;
                    request.m_readSize = count << PageSizeEx;
                    request.m_buffer = base + (first << PageSizeEx);
                    request.m_status = 0;
                    request.m_success = false;
                    requests.push_back(request);
                    first += count;
                }
            }
            if (requests.empty()) return ErrorCode::Success;
            const bool ok =
                m_remotePostings->ReadNow(requests.data(), static_cast<int>(requests.size()));
            return ok ? ErrorCode::Success : ErrorCode::DiskIOFail;
        }
    };
}
#endif
