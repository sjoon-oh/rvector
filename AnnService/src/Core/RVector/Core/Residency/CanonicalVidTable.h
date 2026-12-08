// Reference-counted canonical VID table of the QueryCache residency manager:
//     VID -> { 64-bit coordinate hash, number of live owners (refs) }
// GPU unique-K dedup needs one VID to mean one coordinate set; coordinates are only compared, so
// a hash replaces a copy. Owners (a row in a resident posting, or a seed of a resident row) hold
// VIDs through a CanonicalVidLease; an entry lives while any owner does.
// Layout: open addressing, linear probing, 16-byte buckets, power-of-two capacity doubled above
// load 0.7, backward-shift deletion (no tombstones). One leaf mutex guards everything.
#pragma once

#include "inc/Core/Common.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

namespace SPTAG
{
namespace RVECTOR
{
namespace residency_detail
{

// ---------------------------------------------------------------------------------------------
// Coordinate hash
// ---------------------------------------------------------------------------------------------

// Fixed hash parameters (the hash is never persisted).
inline constexpr std::uint64_t CanonicalHashSeed = 0xa0761d6478bd642fULL;
inline constexpr std::uint64_t CanonicalHashMultiplier = 0xe7037ed1a0b428dbULL;
inline constexpr std::uint64_t CanonicalHashLengthMix = 0x8ebc6af09c88c6e3ULL;

// Loads up to 8 bytes into a zero-padded word; memcpy allows byte-aligned rows.
inline std::uint64_t LoadCanonicalWord(const unsigned char *bytes, std::size_t count)
{
    std::uint64_t word = 0;
    std::memcpy(&word, bytes, count);
    return word;
}

// 64-bit hash of `length` coordinate bytes. Each round is a bijection of the state, so inputs
// differing in exactly one word never collide; wider differences collide with p ~ 2^-64. The
// length is folded into the start state, and a murmur3 fmix64 finalizer avalanches the output.
inline std::uint64_t HashCanonicalCoordinates(const unsigned char *bytes, std::size_t length)
{
    std::uint64_t state =
        CanonicalHashSeed ^ (static_cast<std::uint64_t>(length) * CanonicalHashLengthMix);

    const auto absorb = [&state](std::uint64_t word) {
        // Bijective round: rotate, xor the word, odd multiply, xor-shift.
        state = (state << 23) | (state >> 41);
        state ^= word;
        state *= CanonicalHashMultiplier;
        state ^= state >> 29;
    };

    // Whole 8-byte words.
    std::size_t offset = 0;
    while (length - offset >= sizeof(std::uint64_t))
    {
        absorb(LoadCanonicalWord(bytes + offset, sizeof(std::uint64_t)));
        offset += sizeof(std::uint64_t);
    }

    // Tail of 1..7 bytes, zero padded.
    if (offset < length)
    {
        absorb(LoadCanonicalWord(bytes + offset, length - offset));
    }

    // Final avalanche (murmur3 fmix64).
    state ^= state >> 33;
    state *= 0xff51afd7ed558ccdULL;
    state ^= state >> 33;
    state *= 0xc4ceb9fe1a85ec53ULL;
    state ^= state >> 33;
    return state;
}

// ---------------------------------------------------------------------------------------------
// Table
// ---------------------------------------------------------------------------------------------

// Flat, reference-counted VID -> coordinate-hash table.
class CanonicalVidTable
{
  public:
    // Outcome of Acquire. Conflict and Full leave the table unchanged.
    enum class Result
    {
        Ok,       // new entry or one more owner
        Conflict, // the VID is live with a different hash
        Full      // a new VID while `limit` VIDs are live
    };

    // Marks an empty bucket (valid VIDs are non-negative).
    static constexpr SizeType EmptyVid = -1;

    // 16 bytes: vid (4) + refs (4) + hash (8), no padding.
    struct Bucket
    {
        SizeType vid = EmptyVid;

        // Live owners; >= 1 for an occupied bucket.
        std::uint32_t refs = 0;

        // Hash of the certified original coordinates.
        std::uint64_t hash = 0;
    };

    static_assert(sizeof(Bucket) == 16, "A canonical bucket must stay 16 bytes");

    static constexpr std::size_t BucketBytes = sizeof(Bucket);

    // `limit` = most simultaneously live VIDs (maxCanonicalVectors); 0 rejects every new VID.
    // Storage starts small and doubles on demand.
    explicit CanonicalVidTable(std::size_t limit)
        : m_limit(limit), m_maxCapacity(MaxCapacityFor(limit)),
          m_buckets((std::min)(m_maxCapacity, InitialCapacity)), m_shift(ShiftFor(m_buckets.size()))
    {
    }

    CanonicalVidTable(const CanonicalVidTable &) = delete;
    CanonicalVidTable &operator=(const CanonicalVidTable &) = delete;

    // Smallest power of two (>= 2) holding `limit` entries at load <= 0.7; entries are clamped
    // at 2^31 because VIDs are 31-bit.
    static std::size_t MaxCapacityFor(std::size_t limit)
    {
        const std::uint64_t entries =
            (std::min)(static_cast<std::uint64_t>(limit), std::uint64_t{1} << 31);
        std::uint64_t capacity = 2;

        // entries / capacity <= 0.7, in integers.
        while (entries * 10 > capacity * 7)
        {
            capacity <<= 1;
        }

        return static_cast<std::size_t>(capacity);
    }

    // Registers one more owner of `vid`: refs++ or insert (Ok), other hash (Conflict), new VID
    // at the limit (Full). `vid` must be non-negative. Throws std::bad_alloc on failed growth
    // (table unchanged) and std::overflow_error past 2^32 - 1 owners.
    Result Acquire(SizeType vid, std::uint64_t hash)
    {
        if (vid < 0)
        {
            throw std::invalid_argument("Canonical VID must be non-negative");
        }

        std::lock_guard<std::mutex> lock(m_mutex);

        // Existing entry: compare hashes, then add an owner.
        const std::size_t found = Find(vid);
        if (found != NotFound)
        {
            Bucket &bucket = m_buckets[found];
            if (bucket.hash != hash)
            {
                return Result::Conflict;
            }

            if (bucket.refs == (std::numeric_limits<std::uint32_t>::max)())
            {
                throw std::overflow_error("Canonical VID owner count overflow");
            }

            ++bucket.refs;
            return Result::Ok;
        }

        // New entry: bounded by the live VID count.
        if (m_live >= m_limit)
        {
            return Result::Full;
        }

        // Keep load <= 0.7 after insertion; the limit check keeps growth within m_maxCapacity.
        if ((m_live + 1) * 10 > m_buckets.size() * 7)
        {
            Grow();
        }

        InsertNew(vid, hash);
        ++m_live;
        return Result::Ok;
    }

    // Drops one owner; the entry goes with the last one. False if `vid` is not live. Thread-safe.
    bool Release(SizeType vid) noexcept
    {
        std::lock_guard<std::mutex> lock(m_mutex);

        const std::size_t found = Find(vid);
        if (found == NotFound)
        {
            return false;
        }

        if (--m_buckets[found].refs == 0)
        {
            Erase(found);
            --m_live;
        }

        return true;
    }

    // Stored hash of a live VID; returns false when the VID is absent.
    bool HashOf(SizeType vid, std::uint64_t &hash) const
    {
        std::lock_guard<std::mutex> lock(m_mutex);

        const std::size_t found = Find(vid);
        if (found == NotFound)
        {
            return false;
        }

        hash = m_buckets[found].hash;
        return true;
    }

  private:
    // Right shift that keeps the top log2(capacity) bits of a 64-bit product.
    static unsigned ShiftFor(std::size_t capacity)
    {
        unsigned shift = 64;
        for (std::size_t remaining = capacity; remaining > 1; remaining >>= 1)
        {
            --shift;
        }

        return shift;
    }

    // Multiplicative (Fibonacci) scatter of a VID into [0, 2^(64 - shift)).
    static std::size_t Scatter(SizeType vid, unsigned shift)
    {
        const std::uint64_t scrambled =
            static_cast<std::uint64_t>(static_cast<std::uint32_t>(vid)) * 0x9e3779b97f4a7c15ULL;
        return static_cast<std::size_t>(scrambled >> shift);
    }

    static constexpr std::size_t NotFound = (std::numeric_limits<std::size_t>::max)();

    // First allocation; tiny so an idle runtime costs next to nothing.
    static constexpr std::size_t InitialCapacity = 16;

    // Bucket index of `vid`, or NotFound. Caller holds the mutex; load < 1 ends every probe.
    std::size_t Find(SizeType vid) const
    {
        const std::size_t mask = m_buckets.size() - 1;
        std::size_t index = Scatter(vid, m_shift);
        while (m_buckets[index].vid != EmptyVid)
        {
            if (m_buckets[index].vid == vid)
            {
                return index;
            }

            index = (index + 1) & mask;
        }

        return NotFound;
    }

    // Places an absent VID at the first empty bucket of its probe sequence.
    static void PlaceInto(std::vector<Bucket> &buckets, unsigned shift, const Bucket &entry)
    {
        const std::size_t mask = buckets.size() - 1;
        std::size_t index = Scatter(entry.vid, shift);
        while (buckets[index].vid != EmptyVid)
        {
            index = (index + 1) & mask;
        }

        buckets[index] = entry;
    }

    void InsertNew(SizeType vid, std::uint64_t hash)
    {
        Bucket entry;
        entry.vid = vid;
        entry.refs = 1;
        entry.hash = hash;
        PlaceInto(m_buckets, m_shift, entry);
    }

    // Doubles capacity; the new vector is built first, so a failed allocation changes nothing.
    void Grow()
    {
        std::vector<Bucket> bigger(m_buckets.size() * 2);
        const unsigned biggerShift = m_shift - 1;

        for (const Bucket &bucket : m_buckets)
        {
            if (bucket.vid != EmptyVid)
            {
                PlaceInto(bigger, biggerShift, bucket);
            }
        }

        m_buckets.swap(bigger);
        m_shift = biggerShift;
    }

    // Backward-shift deletion: later cluster entries whose home lies cyclically at or before
    // the hole move into it, so every entry stays reachable without tombstones.
    void Erase(std::size_t hole)
    {
        const std::size_t mask = m_buckets.size() - 1;
        std::size_t next = hole;
        for (;;)
        {
            next = (next + 1) & mask;
            const Bucket &candidate = m_buckets[next];
            if (candidate.vid == EmptyVid)
            {
                // End of the cluster.
                break;
            }

            // A candidate whose home lies cyclically in (hole, next] must stay put.
            const std::size_t home = Scatter(candidate.vid, m_shift);
            const bool homeInRange =
                hole <= next ? (hole < home && home <= next) : (hole < home || home <= next);
            if (homeInRange)
            {
                continue;
            }

            m_buckets[hole] = candidate;
            hole = next;
        }

        // The final hole is the cluster tail.
        m_buckets[hole] = Bucket{};
    }

    const std::size_t m_limit;
    const std::size_t m_maxCapacity;

    // Power-of-two size in [InitialCapacity, m_maxCapacity].
    std::vector<Bucket> m_buckets;

    // 64 - log2(m_buckets.size()).
    unsigned m_shift;
    std::size_t m_live = 0;

    // Leaf lock for every member above.
    mutable std::mutex m_mutex;
};

// ---------------------------------------------------------------------------------------------
// Lease
// ---------------------------------------------------------------------------------------------

// Move-only RAII holder of one owner's acquired VIDs, one per successful Acquire in order
// (index i of a posting's lease is source row i). Destruction releases exactly those, so a
// half-built owner unwinds safely.
struct CanonicalVidLease
{
    // Keeps the table alive until the last lease dies.
    std::shared_ptr<CanonicalVidTable> table;
    std::vector<SizeType> vids;

    CanonicalVidLease() = default;

    explicit CanonicalVidLease(std::shared_ptr<CanonicalVidTable> owner)
        : table(std::move(owner))
    {
    }

    // Copying would release every VID twice.
    CanonicalVidLease(const CanonicalVidLease &) = delete;
    CanonicalVidLease &operator=(const CanonicalVidLease &) = delete;

    // Moving leaves the source empty.
    CanonicalVidLease(CanonicalVidLease &&other) noexcept
        : table(std::move(other.table)), vids(std::move(other.vids))
    {
        other.table.reset();
        other.vids.clear();
    }

    CanonicalVidLease &operator=(CanonicalVidLease &&other) noexcept
    {
        if (this != &other)
        {
            // Release own VIDs before taking over the other's.
            ReleaseAll();
            table = std::move(other.table);
            vids = std::move(other.vids);
            other.table.reset();
            other.vids.clear();
        }

        return *this;
    }

    ~CanonicalVidLease() { ReleaseAll(); }

    // Reserves room for `count` more acquisitions.
    void Reserve(std::size_t count) { vids.reserve(vids.size() + count); }

    // Acquires `vid` and records it on Ok. Capacity is reserved before the table is touched, so
    // push_back cannot throw after the table counted this owner.
    CanonicalVidTable::Result Acquire(SizeType vid, std::uint64_t hash)
    {
        if (!table)
        {
            throw std::logic_error("Canonical VID lease has no table");
        }

        if (vids.size() == vids.capacity())
        {
            // Grow geometrically when the caller did not reserve.
            vids.reserve((std::max)(std::size_t{8}, vids.capacity() * 2));
        }

        const CanonicalVidTable::Result result = table->Acquire(vid, hash);
        if (result == CanonicalVidTable::Result::Ok)
        {
            vids.push_back(vid);
        }

        return result;
    }

    // Releases every recorded VID once and empties the lease. Idempotent.
    void ReleaseAll() noexcept
    {
        if (table)
        {
            for (const SizeType vid : vids)
            {
                table->Release(vid);
            }
        }

        vids.clear();
    }
};

} // namespace residency_detail
} // namespace RVECTOR
} // namespace SPTAG
