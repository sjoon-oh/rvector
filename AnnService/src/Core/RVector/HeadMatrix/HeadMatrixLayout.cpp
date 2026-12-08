// Layout file and identity hash of the GPU head matrix router.
//
// File format (version 1, little endian):
//   HeadMatrixLayoutFileHeader (96 bytes)
//   centroids  : groupCount * dimension float32, row-major      (at centroidOffset)
//   headGroup  : headCount int32, -1 = head deleted at export   (at headGroupOffset)
// payloadHash is FNV-1a 64 over both arrays in file order.
#include "inc/Core/RVector/HeadMatrix/HeadMatrixLayout.h"
#include "inc/Core/RVector/Fnv1a.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>

namespace SPTAG
{
namespace RVECTOR
{
namespace
{

constexpr char LayoutMagic[8] = {'H', 'M', 'L', 'A', 'Y', 'O', 'U', 'T'};
constexpr std::uint32_t LayoutVersion = 1;

// Fixed 96-byte header with natural alignment (no padding); raw bytes on little-endian hosts.
struct HeadMatrixLayoutFileHeader
{
    char magic[8];                  // "HMLAYOUT"
    std::uint32_t version;          // LayoutVersion
    std::uint32_t headerBytes;      // sizeof(HeadMatrixLayoutFileHeader)
    std::uint32_t valueType;        // SPTAG VectorValueType
    std::uint32_t dimension;

    // k-means DistCalcMethod: always L2 (Cosine/InnerProduct routers apply their own distance)
    std::uint32_t distanceMethod;
    std::uint32_t groupCount;       // centroid rows
    std::uint64_t headCount;        // heads covered by headGroup
    std::uint32_t kmeansIterations; // build provenance
    std::uint32_t reserved0;        // zero
    std::uint64_t kmeansSeed;       // build provenance
    std::uint64_t identityStride;   // sampling stride of identityHash
    std::uint64_t identityHash;     // hash of headCount and sampled head vectors
    std::uint64_t centroidOffset;
    std::uint64_t headGroupOffset;
    std::uint64_t payloadHash;      // FNV-1a 64 of both arrays
};

static_assert(sizeof(HeadMatrixLayoutFileHeader) == 96, "layout header must stay 96 bytes");

// The raw-struct format assumes a little-endian host.
bool HostIsLittleEndian()
{
    const std::uint16_t probe = 1;
    unsigned char first = 0;
    std::memcpy(&first, &probe, 1);
    return first == 1;
}

// FNV-1a 64 over both payload arrays in file order.
std::uint64_t PayloadHash(const HeadMatrixLayout &layout)
{
    std::uint64_t hash = kFnvOffsetBasis;
    hash = Fnv1a64(layout.centroids.data(), layout.centroids.size() * sizeof(float), hash);
    hash = Fnv1a64(layout.headGroup.data(), layout.headGroup.size() * sizeof(std::int32_t), hash);
    return hash;
}

// Element count of the centroid array, or 0 when the shape is invalid or would overflow.
std::uint64_t CentroidElements(std::uint32_t groupCount, std::uint32_t dimension)
{
    if (groupCount == 0 || dimension == 0)
        return 0;
    return std::uint64_t(groupCount) * dimension;
}

} // namespace

const char *HeadMatrixLayoutStatusName(HeadMatrixLayoutStatus status)
{
    switch (status)
    {
    case HeadMatrixLayoutStatus::Ok:
        return "ok";
    case HeadMatrixLayoutStatus::NotFound:
        return "not_found";
    case HeadMatrixLayoutStatus::IoError:
        return "io_error";
    case HeadMatrixLayoutStatus::BadHeader:
        return "bad_header";
    case HeadMatrixLayoutStatus::ShapeMismatch:
        return "shape_mismatch";
    case HeadMatrixLayoutStatus::Corrupt:
        return "corrupt";
    case HeadMatrixLayoutStatus::HeadCountTooLarge:
        return "head_count_too_large";
    case HeadMatrixLayoutStatus::IdentityMismatch:
        return "identity_mismatch";
    }

    return "unknown";
}

std::uint32_t AutoHeadMatrixGroupCount(std::uint64_t liveHeads)
{
    if (liveHeads == 0)
        return 1;

    // Round to the nearest integer number of groups of HeadMatrixHeadsPerGroup heads.
    std::uint64_t groups = (liveHeads + HeadMatrixHeadsPerGroup / 2) / HeadMatrixHeadsPerGroup;

    // At least one group, never more groups than heads, and within the 32-bit group ID space.
    groups = (std::max)(groups, std::uint64_t(1));
    groups = (std::min)(groups, liveHeads);
    groups = (std::min)(groups, std::uint64_t((std::numeric_limits<std::int32_t>::max)()));
    return static_cast<std::uint32_t>(groups);
}

std::uint64_t ComputeHeadMatrixIdentityHash(std::uint64_t headCount, std::uint64_t stride,
                                            std::size_t rowBytes, const HeadRowAccessor &row)
{
    // The head count is part of the identity: a prefix of a longer set must not match.
    std::uint64_t hash = Fnv1a64(&headCount, sizeof(headCount), kFnvOffsetBasis);
    if (stride == 0)
        stride = 1;

    for (std::uint64_t id = 0; id < headCount; id += stride)
    {
        const void *bytes = row(id);
        if (bytes)
            hash = Fnv1a64(bytes, rowBytes, hash);
    }

    return hash;
}

HeadMatrixLayoutStatus WriteHeadMatrixLayoutFile(const std::string &path,
                                                 const HeadMatrixLayout &layout)
{
    // The arrays must match the declared shape.
    const std::uint64_t centroidElements =
        CentroidElements(layout.groupCount, std::uint32_t(layout.dimension));
    if (!HostIsLittleEndian() || layout.dimension <= 0 || centroidElements == 0 ||
        layout.centroids.size() != centroidElements || layout.headGroup.size() != layout.headCount)
        return HeadMatrixLayoutStatus::IoError;

    // Header: the arrays follow it directly (centroids, then head groups).
    HeadMatrixLayoutFileHeader header{};
    std::memcpy(header.magic, LayoutMagic, sizeof(LayoutMagic));
    header.version = LayoutVersion;
    header.headerBytes = sizeof(HeadMatrixLayoutFileHeader);

    header.valueType = static_cast<std::uint32_t>(layout.valueType);
    header.dimension = static_cast<std::uint32_t>(layout.dimension);
    header.distanceMethod = static_cast<std::uint32_t>(DistCalcMethod::L2);
    header.groupCount = layout.groupCount;
    header.headCount = layout.headCount;
    header.kmeansIterations = layout.kmeansIterations;
    header.kmeansSeed = layout.kmeansSeed;
    header.identityStride = layout.identityStride;
    header.identityHash = layout.identityHash;

    header.centroidOffset = sizeof(HeadMatrixLayoutFileHeader);
    header.headGroupOffset = header.centroidOffset + centroidElements * sizeof(float);
    header.payloadHash = PayloadHash(layout);

    // Write to a temporary file first so a crash never leaves a partial layout file.
    const std::string temporary = path + ".tmp";
    {
        std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
        if (!output)
            return HeadMatrixLayoutStatus::IoError;

        output.write(reinterpret_cast<const char *>(&header), sizeof(header));
        output.write(reinterpret_cast<const char *>(layout.centroids.data()),
                     std::streamsize(layout.centroids.size() * sizeof(float)));
        output.write(reinterpret_cast<const char *>(layout.headGroup.data()),
                     std::streamsize(layout.headGroup.size() * sizeof(std::int32_t)));
        output.flush();
        if (!output)
        {
            output.close();
            std::remove(temporary.c_str());
            return HeadMatrixLayoutStatus::IoError;
        }
    }

    // Publish the complete file under its final name.
    if (std::rename(temporary.c_str(), path.c_str()) != 0)
    {
        std::remove(temporary.c_str());
        return HeadMatrixLayoutStatus::IoError;
    }

    return HeadMatrixLayoutStatus::Ok;
}

HeadMatrixLayoutStatus ReadHeadMatrixLayoutFile(const std::string &path, HeadMatrixLayout &layout)
{
    std::ifstream input(path, std::ios::binary);
    if (!input)
        return HeadMatrixLayoutStatus::NotFound;
    if (!HostIsLittleEndian())
        return HeadMatrixLayoutStatus::BadHeader;

    // Header: magic, version and size must match this build exactly.
    HeadMatrixLayoutFileHeader header{};
    input.read(reinterpret_cast<char *>(&header), sizeof(header));
    if (!input)
        return HeadMatrixLayoutStatus::IoError;

    if (std::memcmp(header.magic, LayoutMagic, sizeof(LayoutMagic)) != 0 ||
        header.version != LayoutVersion || header.headerBytes != sizeof(HeadMatrixLayoutFileHeader))
        return HeadMatrixLayoutStatus::BadHeader;
    if (header.distanceMethod != static_cast<std::uint32_t>(DistCalcMethod::L2))
        return HeadMatrixLayoutStatus::ShapeMismatch;

    // Array offsets must follow the header contiguously, as written by WriteHeadMatrixLayoutFile.
    const std::uint64_t centroidElements = CentroidElements(header.groupCount, header.dimension);
    if (centroidElements == 0 ||
        header.dimension > std::uint32_t((std::numeric_limits<int>::max)()) ||
        header.centroidOffset != sizeof(HeadMatrixLayoutFileHeader) ||
        header.headGroupOffset != header.centroidOffset + centroidElements * sizeof(float))
        return HeadMatrixLayoutStatus::Corrupt;

    // The file length must hold exactly both arrays (detects truncation before allocating).
    input.seekg(0, std::ios::end);
    const std::uint64_t fileBytes = std::uint64_t(input.tellg());
    if (header.headCount > (std::numeric_limits<std::uint64_t>::max)() / sizeof(std::int32_t) ||
        fileBytes != header.headGroupOffset + header.headCount * sizeof(std::int32_t))
        return HeadMatrixLayoutStatus::Corrupt;
    input.seekg(std::streamoff(header.centroidOffset), std::ios::beg);

    // Payload arrays.
    HeadMatrixLayout loaded;
    loaded.valueType = static_cast<VectorValueType>(header.valueType);
    loaded.dimension = static_cast<int>(header.dimension);
    loaded.groupCount = header.groupCount;
    loaded.headCount = header.headCount;
    loaded.kmeansIterations = header.kmeansIterations;
    loaded.kmeansSeed = header.kmeansSeed;
    loaded.identityStride = header.identityStride;
    loaded.identityHash = header.identityHash;

    loaded.centroids.resize(centroidElements);
    loaded.headGroup.resize(header.headCount);
    input.read(reinterpret_cast<char *>(loaded.centroids.data()),
               std::streamsize(centroidElements * sizeof(float)));
    input.read(reinterpret_cast<char *>(loaded.headGroup.data()),
               std::streamsize(header.headCount * sizeof(std::int32_t)));
    if (!input)
        return HeadMatrixLayoutStatus::IoError;

    // Integrity: payload hash, finite centroids and group IDs within [-1, groupCount).
    if (PayloadHash(loaded) != header.payloadHash)
        return HeadMatrixLayoutStatus::Corrupt;

    for (float value : loaded.centroids)
    {
        if (!std::isfinite(value))
            return HeadMatrixLayoutStatus::Corrupt;
    }

    for (std::int32_t group : loaded.headGroup)
    {
        if (group < -1 || group >= std::int64_t(loaded.groupCount))
            return HeadMatrixLayoutStatus::Corrupt;
    }

    layout = std::move(loaded);
    return HeadMatrixLayoutStatus::Ok;
}

HeadMatrixLayoutStatus ValidateHeadMatrixLayout(const HeadMatrixLayout &layout,
                                                VectorValueType valueType, int dimension,
                                                std::uint64_t currentHeadCount,
                                                const HeadRowAccessor &row)
{
    if (layout.valueType != valueType || layout.dimension != dimension)
        return HeadMatrixLayoutStatus::ShapeMismatch;

    // SPFresh only appends heads, so a valid layout never covers more heads than exist now.
    if (layout.headCount > currentHeadCount)
        return HeadMatrixLayoutStatus::HeadCountTooLarge;

    // The covered prefix must still hold the same vectors at the sampled positions.
    const std::size_t rowBytes = GetValueTypeSize(valueType) * std::size_t(dimension);
    const std::uint64_t hash =
        ComputeHeadMatrixIdentityHash(layout.headCount, layout.identityStride, rowBytes, row);
    if (hash != layout.identityHash)
        return HeadMatrixLayoutStatus::IdentityMismatch;
    return HeadMatrixLayoutStatus::Ok;
}

} // namespace RVECTOR
} // namespace SPTAG
