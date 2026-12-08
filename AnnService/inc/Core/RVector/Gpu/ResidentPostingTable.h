// Per-epoch table of postings with a GPU-resident copy, built on the host from the active rows'
// candidate lists and uploaded with the epoch metadata. The PQ selection and miss scoring kernels
// look a posting up to learn whether the GPU scores it, how many rows the copy covers (the whole
// posting or a prefix [0, n0)) and where its segments are.
// Open addressing with linear probing: `buckets` holds entry indices (-1 = empty) and its size is
// a power of two >= 2 * entries, so every probe sequence reaches an empty bucket.
#pragma once

#include "inc/Core/Common.h"

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#if defined(__CUDACC__)
#define SPTAG_RESIDENT_POSTING_HD __host__ __device__
#else
#define SPTAG_RESIDENT_POSTING_HD
#endif

namespace SPTAG
{
namespace RVECTOR
{

// One posting with a resident copy (16 bytes). coveredRows: rows the copy holds, from SSD row 0.
// cacheRow / candidateIndex: the lowest active row listing the posting and its candidate index;
// all such rows share one copy (one copy owner per posting), so one location is enough.
struct GpuResidentPostingEntry
{
    SizeType postingID = -1;
    std::uint32_t coveredRows = 0;
    std::uint32_t cacheRow = 0;
    std::uint32_t candidateIndex = 0;
};

// Read-only view: device pointers owned by the epoch in GpuEpoch::ResidentPostings() (valid while
// held and after READY), host copies in tests. An empty table has bucketCount == 0.
struct GpuResidentPostingTableView
{
    const GpuResidentPostingEntry *entries = nullptr;
    const std::int32_t *buckets = nullptr;
    std::uint32_t entryCount = 0;
    std::uint32_t bucketCount = 0;
};

// Home bucket before masking; the final mix spreads consecutive posting IDs.
SPTAG_RESIDENT_POSTING_HD inline std::uint32_t ResidentPostingHash(SizeType postingID)
{
    std::uint32_t hash = static_cast<std::uint32_t>(postingID) * 0x9E3779B1u;
    hash ^= hash >> 15;
    return hash;
}

// Index of `postingID` in table.entries, or -1 without a resident copy. Probes are bounded by
// bucketCount, though an empty bucket (load factor <= 1/2) ends them earlier.
SPTAG_RESIDENT_POSTING_HD inline std::int32_t FindResidentPosting(const GpuResidentPostingTableView &table,
                                                                  SizeType postingID)
{
    if (table.bucketCount == 0)
        return -1;

    // Power-of-two bucket count: `& mask` is the modulo.
    const std::uint32_t mask = table.bucketCount - 1;
    std::uint32_t probe = ResidentPostingHash(postingID) & mask;

    for (std::uint32_t step = 0; step < table.bucketCount; ++step)
    {
        const std::int32_t index = table.buckets[probe];
        if (index < 0)
            return -1;
        if (table.entries[index].postingID == postingID)
            return index;
        probe = (probe + 1) & mask;
    }

    return -1;
}

// Host builder: Reset with an entry upper bound, then Add every candidate in cache-row and
// candidate order. Add keeps a posting's first occurrence, so the table is deterministic.
class ResidentPostingTableBuilder
{
  public:
    // Power of two >= 2 * maxEntries (0 when empty); throws if int32 indices cannot address it.
    static std::uint32_t BucketCountFor(std::uint64_t maxEntries)
    {
        if (maxEntries == 0)
            return 0;
        if (maxEntries > std::uint64_t(std::numeric_limits<std::int32_t>::max()) / 2)
            throw std::invalid_argument("Resident posting table is too large");

        std::uint64_t buckets = 1;
        while (buckets < 2 * maxEntries)
            buckets <<= 1;

        return static_cast<std::uint32_t>(buckets);
    }

    // Starts a new table that can hold up to maxEntries distinct postings.
    void Reset(std::uint64_t maxEntries)
    {
        entries_.clear();
        entries_.reserve(static_cast<std::size_t>(maxEntries));
        buckets_.assign(BucketCountFor(maxEntries), -1);

        maxEntries_ = maxEntries;
        conflicts_ = 0;
    }

    // Records `postingID` at (cacheRow, candidateIndex) with `coveredRows` rows. A repeat keeps the
    // first entry; a repeat with another row count is a conflict (a producer bug; must stay 0).
    void Add(SizeType postingID, std::uint64_t coveredRows, std::uint32_t cacheRow,
             std::uint32_t candidateIndex)
    {
        if (postingID < 0 || coveredRows > std::numeric_limits<std::uint32_t>::max())
            throw std::invalid_argument("Invalid resident posting table entry");

        // Probe from the home bucket until the posting or an empty bucket is found.
        const std::uint32_t mask = static_cast<std::uint32_t>(buckets_.size()) - 1;
        std::uint32_t probe = ResidentPostingHash(postingID) & mask;
        for (std::size_t step = 0; step < buckets_.size(); ++step)
        {
            const std::int32_t index = buckets_[probe];
            if (index < 0)
            {
                // New posting: append the entry and claim the empty bucket.
                if (entries_.size() >= maxEntries_)
                    throw std::invalid_argument("Resident posting table capacity exceeded");

                GpuResidentPostingEntry entry;
                entry.postingID = postingID;
                entry.coveredRows = static_cast<std::uint32_t>(coveredRows);
                entry.cacheRow = cacheRow;
                entry.candidateIndex = candidateIndex;

                buckets_[probe] = static_cast<std::int32_t>(entries_.size());

                entries_.push_back(entry);

                return;
            }

            // Repeated posting: keep the first entry, only compare the copy.
            const auto &first = entries_[index];
            if (first.postingID == postingID)
            {
                if (first.coveredRows != coveredRows)
                    ++conflicts_;
                return;
            }

            probe = (probe + 1) & mask;
        }

        throw std::invalid_argument("Resident posting table capacity exceeded");
    }

    std::uint64_t Conflicts() const
    {
        return conflicts_;
    }

    // Moves the built arrays out (the epoch keeps them as the host source of its H2D copies).
    void Release(std::vector<GpuResidentPostingEntry> &entries, std::vector<std::int32_t> &buckets)
    {
        entries = std::move(entries_);
        buckets = std::move(buckets_);

        entries_.clear();
        buckets_.clear();
        maxEntries_ = 0;
    }

  private:
  
    std::vector<GpuResidentPostingEntry> entries_;
    std::vector<std::int32_t> buckets_;
    
    std::uint64_t maxEntries_ = 0;
    std::uint64_t conflicts_ = 0;
};

} // namespace RVECTOR
} // namespace SPTAG
