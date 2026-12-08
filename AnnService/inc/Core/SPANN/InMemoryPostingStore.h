// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// In-memory posting store of a FILEIO index (search option PostingInMemory).
//
// The index is built and stored on disk as usual. When PostingInMemory=true, the search load reads
// the posting file once and keeps two things in RAM:
// - the member list of every posting: the vector ids of its rows, in the on-disk row order;
// - every vector once, addressed by its vector id (a vector that several postings hold, the
//   replicas, is stored a single time).
// The CPU search then reads rows from here instead of reading posting blocks from the SSD. Nothing
// else of the search changes.
#ifndef _SPTAG_SPANN_INMEMORYPOSTINGSTORE_H_
#define _SPTAG_SPANN_INMEMORYPOSTINGSTORE_H_

#include "inc/Core/Common.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace SPTAG::SPANN
{

// What one load of the store found and how long it took.
struct InMemoryPostingStoreStats
{
    std::uint64_t postings = 0;       // posting slots (head count of the index)
    std::uint64_t emptyPostings = 0;  // postings without rows
    std::uint64_t rows = 0;           // rows of all postings (replicas counted each time)
    std::uint64_t uniqueVectors = 0;  // distinct vector ids found in the postings
    std::uint64_t duplicateRows = 0;  // rows whose vector was already stored (rows - unique)
    std::uint64_t missingVectors = 0; // vector ids below the vector count found in no posting
    std::uint64_t bytesRead = 0;      // bytes read from the posting file (whole 4 KB blocks)
    std::uint64_t storeBytes = 0;     // RAM of the store: offsets + member lists + vectors
    double loadSeconds = 0;           // wall time of Load
    int threads = 0;                  // reader threads of Load
};

// Process-wide counters of the posting rows the search served from the store. Every thread adds
// to its own counters (no shared cache line); a reader sums them, like the native AIO submit
// counters of the disk path.
struct InMemoryPostingReadCounters
{
    std::uint64_t postings = 0;     // postings served from memory
    std::uint64_t rows = 0;         // rows handed to the scorer (all rows, or the chosen ones)
    std::uint64_t pageBytes = 0;    // bytes the disk path would have read (whole 4 KB pages)
    std::uint64_t touchedBytes = 0; // id + vector bytes of those rows
};

// Adds one search's reads to the calling thread's counters.
void CountInMemoryPostingRead(std::uint64_t postings, std::uint64_t rows, std::uint64_t pageBytes,
                              std::uint64_t touchedBytes) noexcept;

// Sum over all threads (monotonic; take differences for a time window).
InMemoryPostingReadCounters ReadInMemoryPostingReadCounters() noexcept;

class InMemoryPostingStore
{
  public:
    // Size in bytes and 4 KB block ids of one posting, taken from the in-memory block mapping of
    // the FILEIO store (no I/O). Returns false for a posting that does not exist.
    using DescribePosting =
        std::function<bool(SizeType, std::uint64_t &, std::vector<std::int64_t> &)>;

    // Optional check of one posting's raw bytes (the checksum of ChecksumInRead).
    using ValidatePosting = std::function<bool(SizeType, const char *, std::size_t)>;

    struct LoadRequest
    {
        std::string postingFile;          // the FILEIO posting file (<mapping>_postings)
        std::vector<std::int32_t> rowCounts; // rows of every posting (ssdinfo), index = posting id
        SizeType vectorCount = 0;         // vector ids are in [0, vectorCount)
        std::size_t metaBytes = 0;        // row header: int32 id + uint8 version
        std::size_t vectorBytes = 0;      // vector bytes of one row
        DescribePosting describe;
        ValidatePosting validate;         // empty = no check
        int threads = 1;
    };

    InMemoryPostingStore() = default;
    InMemoryPostingStore(const InMemoryPostingStore &) = delete;
    InMemoryPostingStore &operator=(const InMemoryPostingStore &) = delete;

    // Reads the whole posting file once and fills the store. On failure `error` says why and the
    // store stays empty. A vector id that appears again must carry the same vector bytes.
    ErrorCode Load(const LoadRequest &request, std::string &error);

    bool Loaded() const noexcept { return m_loaded; }

    // Rows of posting `postingID` (0 for an unknown or empty posting).
    std::uint32_t RowCount(SizeType postingID) const noexcept
    {
        if (postingID < 0 || std::size_t(postingID) + 1 >= m_offsets.size())
            return 0;
        return static_cast<std::uint32_t>(m_offsets[postingID + 1] - m_offsets[postingID]);
    }

    // The member list of the posting: RowCount(postingID) vector ids in the on-disk row order.
    const std::int32_t *Ids(SizeType postingID) const noexcept
    {
        return m_ids.get() + m_offsets[postingID];
    }

    // The vector of `vectorID` (VectorBytes() bytes, as stored in the postings).
    const std::uint8_t *Vector(std::int32_t vectorID) const noexcept
    {
        return m_vectors.get() + std::size_t(vectorID) * m_vectorBytes;
    }

    std::size_t VectorBytes() const noexcept { return m_vectorBytes; }
    const InMemoryPostingStoreStats &Stats() const noexcept { return m_stats; }

  private:
    // CSR layout: posting p owns m_ids[m_offsets[p], m_offsets[p + 1]).
    std::vector<std::uint64_t> m_offsets;

    // Member lists and vectors. Allocated with new[] (no zero fill: the readers write every used
    // entry); new[] goes through malloc, so the glibc huge-page tunable applies to it.
    std::unique_ptr<std::int32_t[]> m_ids;
    std::unique_ptr<std::uint8_t[]> m_vectors;

    std::size_t m_vectorBytes = 0;
    bool m_loaded = false;
    InMemoryPostingStoreStats m_stats;
};

} // namespace SPTAG::SPANN

#endif // _SPTAG_SPANN_INMEMORYPOSTINGSTORE_H_
