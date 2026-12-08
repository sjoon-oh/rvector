#include "inc/Core/RVector/Posting/PostingSegment.h"

#include <cstdint>

namespace SPTAG
{
namespace RVECTOR
{

namespace
{

// Constants of the row-count rule (see SegmentRowCapacity in the header).
constexpr std::uint64_t kReservedHeaderBytes = 256;
constexpr std::uint64_t kRowAlignment = 16;
constexpr std::uint64_t kRowGroup = 32;

} // namespace

ErrorCode SegmentRowCapacity(VectorValueType valueType, DimensionType dimension,
                             std::uint64_t segmentBytes, std::uint64_t &rows)
{
    // Bytes per vector component; 0 for an unsupported value type (rejected below).
    const std::uint64_t valueBytes = GetValueTypeSize(valueType);
    if (dimension <= 0 || valueBytes == 0 ||
        (segmentBytes != 64 * 1024 && segmentBytes != 128 * 1024 && segmentBytes != 256 * 1024))
    {
        return ErrorCode::LackOfInputs;
    }

    // Row size counted by the rule: the vector padded to 16 bytes plus one 4-byte VID.
    std::uint64_t vectorBytes = 0;
    std::uint64_t alignedBytes = 0;
    std::uint64_t rowAndIDBytes = 0;
    if (!CheckedPostingMultiply(dimension, valueBytes, vectorBytes) ||
        !CheckedPostingAdd(vectorBytes, kRowAlignment - 1, alignedBytes))
    {
        return ErrorCode::MemoryOverFlow;
    }

    const std::uint64_t paddedRowBytes = (alignedBytes / kRowAlignment) * kRowAlignment;
    if (!CheckedPostingAdd(paddedRowBytes, sizeof(SizeType), rowAndIDBytes))
    {
        return ErrorCode::MemoryOverFlow;
    }

    // Rows that fit after the reserved header; zero rows is an error.
    const std::uint64_t capacity = (segmentBytes - kReservedHeaderBytes) / rowAndIDBytes;
    if (capacity == 0)
    {
        return ErrorCode::MemoryOverFlow;
    }

    // Whole 32-row groups when at least one group fits, otherwise every row that fits.
    rows = capacity < kRowGroup ? capacity : (capacity / kRowGroup) * kRowGroup;
    return ErrorCode::Success;
}

} // namespace RVECTOR
} // namespace SPTAG
