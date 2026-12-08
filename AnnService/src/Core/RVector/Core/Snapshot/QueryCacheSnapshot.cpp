// QueryCache snapshot files: binary layout, writer and checked reader.
//
// Layout (little endian; every count is checked before use):
//
//   header   char[4] magic "TQCS"
//            u32 version (kQueryCacheSnapshotVersion)
//            u32 value type, u32 dimension
//            u64 segment bytes, u64 fingerprint bytes, u64 notes bytes, u64 row count
//   blocks   fingerprint text, notes text
//   rows     row count times:
//              u64 generation, u64 lastUse    (informational; rows keep the file order)
//              representative (dimension x element size bytes)
//              f32 radiusSquared, u8 trusted  (unused: written 1, read as 0/1)
//              u32 posting count, u32 base posting count
//              posting count x (i64 posting ID, u64 effective rows)
//              u32 seed count
//              seed count x (i64 seed vector ID, i64 seed head ID)
//              f64 trust loss, u64 trust samples  (unused: written 0, checked, ignored)
//   footer   u64 FNV-1a 64 of every byte before it
#include "inc/Core/RVector/Core/Snapshot/QueryCacheSnapshot.h"

#include "inc/Core/Common.h"
#include "inc/Core/RVector/Fnv1a.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <sstream>

namespace SPTAG
{
namespace RVECTOR
{
namespace
{

constexpr char kMagic[4] = {'T', 'Q', 'C', 'S'};

// Limits checked before a count drives an allocation.
constexpr std::uint64_t kMaxTextBytes = std::uint64_t(1) << 24;
constexpr std::uint64_t kMaxRows = std::uint64_t(1) << 24;
constexpr std::uint32_t kMaxPostingsPerRow = std::uint32_t(1) << 20;
constexpr std::uint32_t kMaxSeedsPerRow = std::uint32_t(1) << 20;
constexpr std::uint32_t kMaxDimension = std::uint32_t(1) << 20;

// Fixed header size: magic, three u32 and four u64.
constexpr std::size_t kHeaderBytes = 4 + 3 * sizeof(std::uint32_t) + 4 * sizeof(std::uint64_t);

// Appends the raw bytes of `value` (host byte order).
template <typename T> void Put(std::string &out, const T &value)
{
    out.append(reinterpret_cast<const char *>(&value), sizeof(T));
}

// Sequential reader over the checked part of a file image; reads fail instead of passing the end.
class ByteReader
{
  public:
    ByteReader(const std::string &bytes, std::size_t end) : bytes_(bytes), end_(end)
    {
    }

    template <typename T> bool Get(T &value)
    {
        if (end_ - position_ < sizeof(T))
            return false;
        std::memcpy(&value, bytes_.data() + position_, sizeof(T));
        position_ += sizeof(T);
        return true;
    }

    // Replaces `out` with the next `count` bytes.
    template <typename Container> bool GetBytes(std::uint64_t count, Container &out)
    {
        if (end_ - position_ < count)
            return false;
        const char *first = bytes_.data() + position_;
        out.assign(first, first + count);
        position_ += std::size_t(count);
        return true;
    }

    std::size_t Remaining() const noexcept
    {
        return end_ - position_;
    }

  private:
    const std::string &bytes_;
    const std::size_t end_;
    std::size_t position_ = 0;
};

// A stored ID must fit SizeType and must not be negative.
bool ToSizeType(std::int64_t stored, SizeType &id)
{
    if (stored < 0 || stored > std::int64_t((std::numeric_limits<SizeType>::max)()))
        return false;
    id = SizeType(stored);
    return true;
}

// Parses one row into `saved`; false with `error` naming the field.
bool ReadRow(ByteReader &reader, std::size_t vectorBytes, ControlSnapshotRow &saved,
             std::string &error)
{
    ResidentRowSnapshot &row = saved.row;

    // Scalar fields and representative; the unused trust flag must be 0/1 (damage check).
    std::uint8_t trusted = 0;
    if (!reader.Get(row.generation) || !reader.Get(row.lastUse) ||
        !reader.GetBytes(vectorBytes, row.representative) || !reader.Get(row.radiusSquared) ||
        !reader.Get(trusted) || trusted > 1)
    {
        error = "truncated or invalid row header";
        return false;
    }

    // Postings: counts checked against the limits and bytes left (16 per posting) before sizing.
    std::uint32_t postingCount = 0;
    std::uint32_t baseCount = 0;
    if (!reader.Get(postingCount) || !reader.Get(baseCount) || postingCount == 0 ||
        postingCount > kMaxPostingsPerRow || baseCount > postingCount ||
        reader.Remaining() / 16 < postingCount)
    {
        error = "invalid posting counts";
        return false;
    }

    row.basePostingCount = baseCount;
    row.postingIDs.resize(postingCount);
    row.postingRows.resize(postingCount);
    for (std::uint32_t posting = 0; posting < postingCount; ++posting)
    {
        std::int64_t postingID = 0;
        if (!reader.Get(postingID) || !reader.Get(row.postingRows[posting]) ||
            !ToSizeType(postingID, row.postingIDs[posting]))
        {
            error = "invalid posting entry";
            return false;
        }
    }

    // Seeds: same checks (16 bytes per seed).
    std::uint32_t seedCount = 0;
    if (!reader.Get(seedCount) || seedCount > kMaxSeedsPerRow ||
        reader.Remaining() / 16 < seedCount)
    {
        error = "invalid seed count";
        return false;
    }

    row.seedIDs.resize(seedCount);
    row.seedHeadIDs.resize(seedCount);
    for (std::uint32_t seed = 0; seed < seedCount; ++seed)
    {
        std::int64_t seedID = 0;
        std::int64_t headID = 0;
        if (!reader.Get(seedID) || !reader.Get(headID) ||
            !ToSizeType(seedID, row.seedIDs[seed]) || !ToSizeType(headID, row.seedHeadIDs[seed]))
        {
            error = "invalid seed entry";
            return false;
        }
    }

    // Unused trust model: loss must be in [0, 1] (damage check), then dropped.
    double trustLoss = 0;
    std::uint64_t trustSamples = 0;
    if (!reader.Get(trustLoss) || !reader.Get(trustSamples) || !std::isfinite(trustLoss) ||
        trustLoss < 0 || trustLoss > 1)
    {
        error = "invalid trust model";
        return false;
    }

    return true;
}

} // namespace

std::string QueryCacheSnapshotFingerprintHex(const std::string &fingerprint)
{
    const std::uint64_t hash = Fnv1a64(fingerprint.data(), fingerprint.size());
    char text[17];
    std::snprintf(text, sizeof(text), "%016llx", static_cast<unsigned long long>(hash));
    return text;
}

bool WriteQueryCacheSnapshot(const std::string &path, const QueryCacheSnapshot &snapshot,
                             std::string &error)
{
    const std::size_t vectorBytes =
        std::size_t(snapshot.dimension) * GetValueTypeSize(snapshot.valueType);

    // Phase 1: the whole file image in memory.
    std::string image;
    image.append(kMagic, sizeof(kMagic));
    Put(image, kQueryCacheSnapshotVersion);
    Put(image, std::uint32_t(snapshot.valueType));
    Put(image, std::uint32_t(snapshot.dimension));
    Put(image, snapshot.segmentBytes);
    Put(image, std::uint64_t(snapshot.fingerprint.size()));
    Put(image, std::uint64_t(snapshot.notes.size()));
    Put(image, std::uint64_t(snapshot.rows.size()));

    image += snapshot.fingerprint;
    image += snapshot.notes;

    for (const auto &saved : snapshot.rows)
    {
        const ResidentRowSnapshot &row = saved.row;
        if (row.representative.size() != vectorBytes ||
            row.postingRows.size() != row.postingIDs.size() ||
            row.seedHeadIDs.size() != row.seedIDs.size())
        {
            error = "row shape does not match the snapshot header";
            return false;
        }

        Put(image, row.generation);
        Put(image, row.lastUse);
        image.append(reinterpret_cast<const char *>(row.representative.data()),
                     row.representative.size());
        Put(image, row.radiusSquared);

        // Unused trust flag (layout version 1).
        Put(image, std::uint8_t(1));

        Put(image, std::uint32_t(row.postingIDs.size()));
        Put(image, std::uint32_t(row.basePostingCount));
        for (std::size_t posting = 0; posting < row.postingIDs.size(); ++posting)
        {
            Put(image, std::int64_t(row.postingIDs[posting]));
            Put(image, row.postingRows[posting]);
        }

        Put(image, std::uint32_t(row.seedIDs.size()));
        for (std::size_t seed = 0; seed < row.seedIDs.size(); ++seed)
        {
            Put(image, std::int64_t(row.seedIDs[seed]));
            Put(image, std::int64_t(row.seedHeadIDs[seed]));
        }

        // Unused trust model fields (layout version 1).
        Put(image, double(0));
        Put(image, std::uint64_t(0));
    }

    Put(image, Fnv1a64(image.data(), image.size()));

    // Phase 2: write a temporary file, rename it over the target only when complete.
    const std::string temporary = path + ".tmp";
    {
        std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
        out.write(image.data(), std::streamsize(image.size()));
        out.flush();
        if (!out)
        {
            error = "cannot write " + temporary;
            out.close();
            std::remove(temporary.c_str());
            return false;
        }
    }

    if (std::rename(temporary.c_str(), path.c_str()) != 0)
    {
        error = "cannot rename " + temporary + " to " + path;
        std::remove(temporary.c_str());
        return false;
    }

    return true;
}

bool ReadQueryCacheSnapshot(const std::string &path, QueryCacheSnapshot &snapshot,
                            std::string &error)
{
    // Phase 1: the whole file image (at least a header and the checksum).
    std::string image;
    {
        std::ifstream in(path, std::ios::binary);
        if (!in)
        {
            error = "cannot open " + path;
            return false;
        }

        image.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }

    if (image.size() < kHeaderBytes + sizeof(std::uint64_t))
    {
        error = "file too short";
        return false;
    }

    // Phase 2: magic and version first, so an old file is refused by its version.
    if (std::memcmp(image.data(), kMagic, sizeof(kMagic)) != 0)
    {
        error = "not a QueryCache snapshot (magic)";
        return false;
    }

    std::uint32_t version = 0;
    std::memcpy(&version, image.data() + sizeof(kMagic), sizeof(version));
    if (version != kQueryCacheSnapshotVersion)
    {
        error = "snapshot version " + std::to_string(version) + " differs from " +
                std::to_string(kQueryCacheSnapshotVersion);
        return false;
    }

    // Phase 3: the checksum covers every byte before the footer.
    const std::size_t body = image.size() - sizeof(std::uint64_t);
    std::uint64_t stored = 0;
    std::memcpy(&stored, image.data() + body, sizeof(stored));
    if (Fnv1a64(image.data(), body) != stored)
    {
        error = "checksum mismatch (damaged or truncated file)";
        return false;
    }

    // Phase 4: header fields (magic and version already checked).
    ByteReader reader(image, body);
    std::string magic;
    std::uint32_t storedVersion = 0;
    std::uint32_t valueType = 0;
    std::uint32_t dimension = 0;
    std::uint64_t fingerprintBytes = 0;
    std::uint64_t notesBytes = 0;
    std::uint64_t rowCount = 0;
    QueryCacheSnapshot parsed;
    if (!reader.GetBytes(sizeof(kMagic), magic) || !reader.Get(storedVersion) ||
        !reader.Get(valueType) || !reader.Get(dimension) || !reader.Get(parsed.segmentBytes) ||
        !reader.Get(fingerprintBytes) || !reader.Get(notesBytes) || !reader.Get(rowCount))
    {
        error = "truncated header";
        return false;
    }

    parsed.valueType = static_cast<VectorValueType>(valueType);
    parsed.dimension = int(dimension);

    // GetValueTypeSize returns 0 for an unknown type; the enum is one byte.
    const std::size_t elementBytes =
        valueType <= 0xFF ? GetValueTypeSize(parsed.valueType) : 0;
    if (elementBytes == 0 || dimension == 0 || dimension > kMaxDimension ||
        fingerprintBytes > kMaxTextBytes || notesBytes > kMaxTextBytes || rowCount > kMaxRows)
    {
        error = "header values out of range";
        return false;
    }

    // Phase 5: text blocks, then rows; the image must end exactly at the footer.
    if (!reader.GetBytes(fingerprintBytes, parsed.fingerprint) ||
        !reader.GetBytes(notesBytes, parsed.notes))
    {
        error = "truncated text blocks";
        return false;
    }

    const std::size_t vectorBytes = std::size_t(dimension) * elementBytes;
    parsed.rows.resize(std::size_t(rowCount));
    for (std::uint64_t row = 0; row < rowCount; ++row)
    {
        std::string rowError;
        if (!ReadRow(reader, vectorBytes, parsed.rows[std::size_t(row)], rowError))
        {
            error = "row " + std::to_string(row) + ": " + rowError;
            return false;
        }
    }

    if (reader.Remaining() != 0)
    {
        error = "unexpected bytes after the last row";
        return false;
    }

    snapshot = std::move(parsed);
    return true;
}

bool ReadQueryCacheSnapshotHeader(const std::string &path, QueryCacheSnapshot &header,
                                  std::string &error)
{
    // Phase 1: the fixed header only (no checksum, which would need the whole file).
    std::ifstream in(path, std::ios::binary);
    if (!in)
    {
        error = "cannot open " + path;
        return false;
    }

    std::string fixed(kHeaderBytes, '\0');
    if (!in.read(&fixed[0], std::streamsize(kHeaderBytes)))
    {
        error = "file too short";
        return false;
    }

    // Phase 2: magic, version and header fields, with the full reader's limits.
    ByteReader reader(fixed, fixed.size());
    std::string magic;
    std::uint32_t version = 0;
    std::uint32_t valueType = 0;
    std::uint32_t dimension = 0;
    std::uint64_t fingerprintBytes = 0;
    std::uint64_t notesBytes = 0;
    std::uint64_t rowCount = 0;
    QueryCacheSnapshot parsed;
    if (!reader.GetBytes(sizeof(kMagic), magic) || !reader.Get(version) ||
        !reader.Get(valueType) || !reader.Get(dimension) || !reader.Get(parsed.segmentBytes) ||
        !reader.Get(fingerprintBytes) || !reader.Get(notesBytes) || !reader.Get(rowCount))
    {
        error = "truncated header";
        return false;
    }

    if (std::memcmp(magic.data(), kMagic, sizeof(kMagic)) != 0)
    {
        error = "not a QueryCache snapshot (magic)";
        return false;
    }

    if (version != kQueryCacheSnapshotVersion)
    {
        error = "snapshot version " + std::to_string(version) + " differs from " +
                std::to_string(kQueryCacheSnapshotVersion);
        return false;
    }

    if (fingerprintBytes > kMaxTextBytes || notesBytes > kMaxTextBytes || rowCount > kMaxRows)
    {
        error = "header values out of range";
        return false;
    }

    parsed.valueType = static_cast<VectorValueType>(valueType);
    parsed.dimension = int(dimension);

    // Phase 3: the two text blocks after the header.
    parsed.fingerprint.resize(std::size_t(fingerprintBytes));
    parsed.notes.resize(std::size_t(notesBytes));
    if ((fingerprintBytes && !in.read(&parsed.fingerprint[0], std::streamsize(fingerprintBytes))) ||
        (notesBytes && !in.read(&parsed.notes[0], std::streamsize(notesBytes))))
    {
        error = "truncated text blocks";
        return false;
    }

    header = std::move(parsed);
    return true;
}

} // namespace RVECTOR
} // namespace SPTAG
