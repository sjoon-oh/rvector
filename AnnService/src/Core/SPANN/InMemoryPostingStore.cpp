// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Load of the in-memory posting store (search option PostingInMemory); see InMemoryPostingStore.h.
#include "inc/Core/SPANN/InMemoryPostingStore.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>

#include <fcntl.h>
#include <unistd.h>

namespace SPTAG::SPANN
{

namespace
{

// The FILEIO block size: posting blocks are 4 KB pages of the posting file.
constexpr std::size_t kBlockBytes = 4096;

// Postings one reader claims at a time: large enough that the shared counter is rarely touched,
// small enough that the last readers finish together.
constexpr SizeType kPostingsPerClaim = 256;

// State of one vector slot while the readers fill the store.
enum : std::uint8_t
{
    kSlotEmpty = 0,   // no posting holding this vector was read yet
    kSlotWriting = 1, // one reader is copying the vector into the slot
    kSlotReady = 2,   // the slot holds the vector
};

// ---- Read counters of the search ---------------------------------------------------------------

// Counters of one thread. Only the owning thread writes them (relaxed load + store, no locked
// instruction); any thread may read them. Cache-line alignment keeps threads apart.
struct alignas(64) ThreadReadCounters
{
    std::atomic<std::uint64_t> postings{0};
    std::atomic<std::uint64_t> rows{0};
    std::atomic<std::uint64_t> pageBytes{0};
    std::atomic<std::uint64_t> touchedBytes{0};
};

// Every thread's counters. Never freed: a thread may exit before the totals are read.
std::mutex &ReadCounterRegistryMutex()
{
    static std::mutex mutex;
    return mutex;
}

std::vector<ThreadReadCounters *> &ReadCounterRegistry()
{
    static std::vector<ThreadReadCounters *> registry;
    return registry;
}

ThreadReadCounters &LocalReadCounters()
{
    // Created and registered on the first count of the thread.
    thread_local ThreadReadCounters *counters = [] {
        auto *created = new ThreadReadCounters();
        std::lock_guard<std::mutex> lock(ReadCounterRegistryMutex());
        ReadCounterRegistry().push_back(created);
        return created;
    }();
    return *counters;
}

// Adds `value` to a counter that only the calling thread writes.
void AddOwned(std::atomic<std::uint64_t> &counter, std::uint64_t value) noexcept
{
    counter.store(counter.load(std::memory_order_relaxed) + value, std::memory_order_relaxed);
}

// ---- Load helpers ----------------------------------------------------------------------------

// pread of exactly `bytes` bytes at `offset`, retrying after signals; false on an error or EOF.
bool PreadExact(int descriptor, char *data, std::size_t bytes, std::uint64_t offset)
{
    while (bytes > 0)
    {
        const ssize_t got = ::pread(descriptor, data, bytes, static_cast<off_t>(offset));
        if (got < 0 && errno == EINTR)
            continue;
        if (got <= 0)
            return false;
        data += got;
        bytes -= static_cast<std::size_t>(got);
        offset += static_cast<std::uint64_t>(got);
    }
    return true;
}

// 4 KB aligned scratch buffer of one reader (O_DIRECT needs aligned buffers and lengths).
struct AlignedBuffer
{
    char *data = nullptr;
    std::size_t bytes = 0;

    ~AlignedBuffer() { std::free(data); }

    // Grows the buffer to at least `wanted` bytes (rounded up to whole blocks).
    bool Reserve(std::size_t wanted)
    {
        if (wanted <= bytes)
            return true;
        const std::size_t rounded = (wanted + kBlockBytes - 1) / kBlockBytes * kBlockBytes;
        void *grown = nullptr;
        if (::posix_memalign(&grown, kBlockBytes, rounded) != 0)
            return false;
        std::free(data);
        data = static_cast<char *>(grown);
        bytes = rounded;
        return true;
    }
};

} // namespace

void CountInMemoryPostingRead(std::uint64_t postings, std::uint64_t rows, std::uint64_t pageBytes,
                              std::uint64_t touchedBytes) noexcept
{
    ThreadReadCounters &counters = LocalReadCounters();
    AddOwned(counters.postings, postings);
    AddOwned(counters.rows, rows);
    AddOwned(counters.pageBytes, pageBytes);
    AddOwned(counters.touchedBytes, touchedBytes);
}

InMemoryPostingReadCounters ReadInMemoryPostingReadCounters() noexcept
{
    InMemoryPostingReadCounters total;
    std::lock_guard<std::mutex> lock(ReadCounterRegistryMutex());
    for (const ThreadReadCounters *counters : ReadCounterRegistry())
    {
        total.postings += counters->postings.load(std::memory_order_relaxed);
        total.rows += counters->rows.load(std::memory_order_relaxed);
        total.pageBytes += counters->pageBytes.load(std::memory_order_relaxed);
        total.touchedBytes += counters->touchedBytes.load(std::memory_order_relaxed);
    }
    return total;
}

ErrorCode InMemoryPostingStore::Load(const LoadRequest &request, std::string &error)
{
    const auto started = std::chrono::steady_clock::now();
    m_loaded = false;
    m_stats = InMemoryPostingStoreStats();

    const std::size_t rowBytes = request.metaBytes + request.vectorBytes;
    const SizeType postingCount = static_cast<SizeType>(request.rowCounts.size());
    if (request.vectorBytes == 0 || request.metaBytes < sizeof(std::int32_t) ||
        request.vectorCount <= 0 || !request.describe)
    {
        error = "invalid in-memory posting store request";
        return ErrorCode::Fail;
    }

    // ---- Phase 1: CSR offsets from the row counts (ssdinfo) -----------------------------------
    m_offsets.assign(std::size_t(postingCount) + 1, 0);
    for (SizeType posting = 0; posting < postingCount; ++posting)
    {
        const std::int32_t rows = request.rowCounts[posting];
        if (rows < 0)
        {
            error = "negative row count for posting " + std::to_string(posting);
            return ErrorCode::Fail;
        }
        m_offsets[posting + 1] = m_offsets[posting] + static_cast<std::uint64_t>(rows);
        if (rows == 0)
            ++m_stats.emptyPostings;
    }
    const std::uint64_t totalRows = m_offsets.back();

    // ---- Phase 2: allocate (new[] = malloc, not zero-filled: only used entries are written) ----
    m_vectorBytes = request.vectorBytes;
    try
    {
        m_ids.reset(new std::int32_t[totalRows == 0 ? 1 : totalRows]);
        m_vectors.reset(new std::uint8_t[std::size_t(request.vectorCount) * m_vectorBytes]);
    }
    catch (const std::bad_alloc &)
    {
        error = "cannot allocate the in-memory posting store";
        return ErrorCode::MemoryOverFlow;
    }

    // Per-vector slot states; zero-initialized (= kSlotEmpty).
    std::unique_ptr<std::atomic<std::uint8_t>[]> slots(
        new std::atomic<std::uint8_t>[std::size_t(request.vectorCount)]());

    // ---- Phase 3: readers -----------------------------------------------------------------
    // O_DIRECT keeps the page cache clean; a file system without O_DIRECT (EINVAL) is read
    // through the page cache instead.
    int descriptor = ::open(request.postingFile.c_str(), O_RDONLY | O_DIRECT);
    if (descriptor < 0 && errno == EINVAL)
        descriptor = ::open(request.postingFile.c_str(), O_RDONLY);
    if (descriptor < 0)
    {
        error = "cannot open " + request.postingFile + ": " + std::strerror(errno);
        return ErrorCode::FailedOpenFile;
    }

    const int threads = (std::max)(1, request.threads);
    std::atomic<SizeType> nextPosting{0};
    std::atomic<bool> failed{false};
    std::atomic<std::uint64_t> bytesRead{0};
    std::atomic<std::uint64_t> duplicateRows{0};
    std::mutex errorMutex;

    // Records the first failure; every reader stops at its next posting.
    auto fail = [&](const std::string &message) {
        std::lock_guard<std::mutex> lock(errorMutex);
        if (!failed.exchange(true))
            error = message;
    };

    auto reader = [&]() {
        AlignedBuffer buffer;
        std::vector<std::int64_t> blocks;
        std::uint64_t localBytes = 0;
        std::uint64_t localDuplicates = 0;

        while (!failed.load(std::memory_order_relaxed))
        {
            // Claim the next range of postings.
            const SizeType first = nextPosting.fetch_add(kPostingsPerClaim);
            if (first >= postingCount)
                break;
            const SizeType last = (std::min)(postingCount, first + kPostingsPerClaim);

            for (SizeType posting = first;
                 posting < last && !failed.load(std::memory_order_relaxed); ++posting)
            {
                const std::uint64_t rows = m_offsets[posting + 1] - m_offsets[posting];
                std::uint64_t bytes = 0;
                blocks.clear();
                const bool present = request.describe(posting, bytes, blocks);

                // A posting without a mapping entry must also have no rows.
                if (!present)
                {
                    if (rows != 0)
                        fail("posting " + std::to_string(posting) + " has " + std::to_string(rows) +
                             " rows but no block mapping");
                    continue;
                }
                if (bytes != rows * rowBytes)
                {
                    fail("posting " + std::to_string(posting) + ": mapping bytes " +
                         std::to_string(bytes) + " != rows " + std::to_string(rows) +
                         " * row size " + std::to_string(rowBytes));
                    continue;
                }
                if (rows == 0)
                    continue;

                const std::size_t blockCount = (bytes + kBlockBytes - 1) / kBlockBytes;
                if (blocks.size() < blockCount || !buffer.Reserve(blockCount * kBlockBytes))
                {
                    fail("posting " + std::to_string(posting) + ": block list or buffer too small");
                    continue;
                }

                // One pread per run of blocks that are consecutive in the file; block i of the
                // posting lands at page i of the buffer.
                std::size_t block = 0;
                while (block < blockCount)
                {
                    const std::int64_t firstBlock = blocks[block];
                    std::size_t run = 1;
                    while (block + run < blockCount &&
                           blocks[block + run] == firstBlock + static_cast<std::int64_t>(run))
                        ++run;
                    if (firstBlock < 0 ||
                        !PreadExact(descriptor, buffer.data + block * kBlockBytes,
                                    run * kBlockBytes,
                                    static_cast<std::uint64_t>(firstBlock) * kBlockBytes))
                    {
                        fail("cannot read posting " + std::to_string(posting) + " from " +
                             request.postingFile);
                        break;
                    }
                    localBytes += run * kBlockBytes;
                    block += run;
                }
                if (failed.load(std::memory_order_relaxed))
                    break;

                if (request.validate && !request.validate(posting, buffer.data, bytes))
                {
                    fail("checksum mismatch in posting " + std::to_string(posting));
                    break;
                }

                // Row r: [int32 vector id][version byte][vector] at r * rowBytes.
                std::int32_t *ids = m_ids.get() + m_offsets[posting];
                for (std::uint64_t row = 0; row < rows; ++row)
                {
                    const char *record = buffer.data + row * rowBytes;
                    std::int32_t vectorID = -1;
                    std::memcpy(&vectorID, record, sizeof(vectorID));
                    if (vectorID < 0 || vectorID >= request.vectorCount)
                    {
                        fail("posting " + std::to_string(posting) + " row " + std::to_string(row) +
                             ": vector id " + std::to_string(vectorID) + " out of range");
                        break;
                    }
                    ids[row] = vectorID;

                    const char *vector = record + request.metaBytes;
                    std::uint8_t *slot = m_vectors.get() + std::size_t(vectorID) * m_vectorBytes;
                    std::atomic<std::uint8_t> &state = slots[vectorID];

                    // The first reader of a vector copies it; later readers compare their copy.
                    std::uint8_t expected = kSlotEmpty;
                    if (state.compare_exchange_strong(expected, kSlotWriting,
                                                      std::memory_order_acquire))
                    {
                        std::memcpy(slot, vector, m_vectorBytes);
                        state.store(kSlotReady, std::memory_order_release);
                        continue;
                    }

                    // Another reader owns the slot; wait until its copy is complete.
                    while (state.load(std::memory_order_acquire) != kSlotReady)
                        std::this_thread::yield();
                    ++localDuplicates;
                    if (std::memcmp(slot, vector, m_vectorBytes) != 0)
                    {
                        fail("vector " + std::to_string(vectorID) +
                             " differs between postings (posting " + std::to_string(posting) +
                             ")");
                        break;
                    }
                }
            }
        }
        bytesRead.fetch_add(localBytes, std::memory_order_relaxed);
        duplicateRows.fetch_add(localDuplicates, std::memory_order_relaxed);
    };

    std::vector<std::thread> readers;
    readers.reserve(std::size_t(threads));
    for (int t = 0; t < threads; ++t)
        readers.emplace_back(reader);
    for (auto &thread : readers)
        thread.join();
    ::close(descriptor);

    if (failed.load())
    {
        m_ids.reset();
        m_vectors.reset();
        m_offsets.clear();
        return ErrorCode::Fail;
    }

    // ---- Phase 4: statistics ----------------------------------------------------------------
    std::uint64_t unique = 0;
    for (SizeType vectorID = 0; vectorID < request.vectorCount; ++vectorID)
    {
        if (slots[vectorID].load(std::memory_order_relaxed) == kSlotReady)
            ++unique;
    }
    m_stats.postings = static_cast<std::uint64_t>(postingCount);
    m_stats.rows = totalRows;
    m_stats.uniqueVectors = unique;
    m_stats.duplicateRows = duplicateRows.load();
    m_stats.missingVectors = static_cast<std::uint64_t>(request.vectorCount) - unique;
    m_stats.bytesRead = bytesRead.load();
    m_stats.storeBytes = m_offsets.size() * sizeof(std::uint64_t) +
                         totalRows * sizeof(std::int32_t) +
                         std::uint64_t(request.vectorCount) * m_vectorBytes;
    m_stats.threads = threads;
    m_stats.loadSeconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    m_loaded = true;
    return ErrorCode::Success;
}

} // namespace SPTAG::SPANN
