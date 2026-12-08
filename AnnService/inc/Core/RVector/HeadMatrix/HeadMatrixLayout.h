// HeadMatrix router layout (head groups, centroids) and its file; CUDA-free. Heads appended after
// the layout (SPFresh) join their nearest centroid when a router is created.
#pragma once

#include "inc/Core/Common.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace SPTAG
{
namespace RVECTOR
{

constexpr std::uint64_t HeadMatrixHeadsPerGroup = 700;
constexpr std::uint64_t HeadMatrixDefaultIdentityStride = 4096;

// Group assignment and centroids of the HeadMatrix router.
struct HeadMatrixLayout
{
    // Shape of the head vectors the layout was built for.
    VectorValueType valueType = VectorValueType::Undefined;
    int dimension = 0;

    std::uint32_t groupCount = 0;
    std::uint64_t headCount = 0;

    // Build provenance (k-means settings); informational only.
    std::uint32_t kmeansIterations = 0;
    std::uint64_t kmeansSeed = 0;

    // Identity of the covered head set (ComputeHeadMatrixIdentityHash).
    std::uint64_t identityStride = HeadMatrixDefaultIdentityStride;
    std::uint64_t identityHash = 0;

    std::vector<float> centroids;

    // Group of every covered head; -1 marks a head that was deleted when the layout was built.
    std::vector<std::int32_t> headGroup;
};

// Outcome of reading or validating a layout file. Everything except Ok rejects the file.
enum class HeadMatrixLayoutStatus
{
    Ok,
    NotFound,
    IoError,           // incomplete read or write
    BadHeader,         // magic, version or header size
    ShapeMismatch,     // value type, dimension or distance method differ from the index
    Corrupt,           // hash mismatch, truncated arrays or out-of-range group IDs
    HeadCountTooLarge, // more heads than the index has
    IdentityMismatch   // sampled head vectors differ (renumbered or replaced)
};

// Short snake_case name of a status for logs and diagnostics.
const char *HeadMatrixLayoutStatusName(HeadMatrixLayoutStatus status);

std::uint32_t AutoHeadMatrixGroupCount(std::uint64_t liveHeads);

using HeadRowAccessor = std::function<const void *(std::uint64_t id)>;

std::uint64_t ComputeHeadMatrixIdentityHash(std::uint64_t headCount, std::uint64_t stride,
                                            std::size_t rowBytes, const HeadRowAccessor &row);

// Atomic write: temporary file, flush, rename over `path`. IoError (temp removed) on any failure.
HeadMatrixLayoutStatus WriteHeadMatrixLayoutFile(const std::string &path,
                                                 const HeadMatrixLayout &layout);

// Reads a file, checking header, hash and group IDs only (see ValidateHeadMatrixLayout).
HeadMatrixLayoutStatus ReadHeadMatrixLayoutFile(const std::string &path, HeadMatrixLayout &layout);

// Checks the layout fits the head index: same shape, no more heads, same identity hash.
HeadMatrixLayoutStatus ValidateHeadMatrixLayout(const HeadMatrixLayout &layout,
                                                VectorValueType valueType, int dimension,
                                                std::uint64_t currentHeadCount,
                                                const HeadRowAccessor &row);

} // namespace RVECTOR
} // namespace SPTAG
