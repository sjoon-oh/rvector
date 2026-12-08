// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
// Posting segment: up to segmentRows rows of one posting, as uploaded to the GPU and read by
// the CPU evaluator:
//   [rows x vectorBytes dense row-major matrix][padding to alignof(SizeType)][rows x SizeType VIDs]
#ifndef _SPTAG_RVECTOR_POSTINGSEGMENT_H_
#define _SPTAG_RVECTOR_POSTINGSEGMENT_H_

#include "inc/Core/RVector/Posting/PostingSource.h"

#include <cstdint>
#include <limits>

namespace SPTAG
{
namespace RVECTOR
{

// Byte layout of one segment; idOffset is matrixBytes rounded up to alignof(SizeType).
struct SegmentLayout
{
    std::uint64_t vectorBytes = 0;
    std::uint64_t matrixBytes = 0;
    std::uint64_t idOffset = 0;
    std::uint64_t segmentBytes = 0;
};

// Layout for rows x dimension values of valueTypeBytes each (shared by preflight and decoder).
// Returns false (layout zeroed) for zero inputs or arithmetic overflow.
inline bool MakeSegmentLayout(std::uint64_t rows, std::uint64_t dimension,
                              std::uint64_t valueTypeBytes, SegmentLayout &layout) noexcept
{
    layout = {};
    std::uint64_t aligned = 0, idBytes = 0;
    if (!rows || !dimension || !valueTypeBytes ||
        !CheckedPostingMultiply(dimension, valueTypeBytes, layout.vectorBytes) ||
        !CheckedPostingMultiply(rows, layout.vectorBytes, layout.matrixBytes) ||
        !CheckedPostingAdd(layout.matrixBytes, alignof(SizeType) - 1, aligned) ||
        !CheckedPostingMultiply(rows, sizeof(SizeType), idBytes))
        return false;
    
    // VIDs start at the first SizeType boundary after the matrix.
    layout.idOffset = aligned & ~(std::uint64_t(alignof(SizeType)) - 1);
    return CheckedPostingAdd(layout.idOffset, idBytes, layout.segmentBytes) &&
           layout.segmentBytes <= (std::numeric_limits<std::size_t>::max)();
}

// Rows per segment for a dtype, dimension and `segmentBytes` of 64, 128 or 256 KiB. The rule
// reserves a 256-byte header, pads rows to 16 bytes, adds 4 VID bytes per row and rounds down to a
// multiple of 32 when at least 32 rows fit, so the SegmentLayout never exceeds `segmentBytes`.
// Returns LackOfInputs for unsupported inputs, MemoryOverFlow on overflow or when no row fits;
// `rows` is written only on success.
ErrorCode SegmentRowCapacity(VectorValueType valueType, DimensionType dimension,
                             std::uint64_t segmentBytes, std::uint64_t &rows);

} // namespace RVECTOR
} // namespace SPTAG

#endif // _SPTAG_RVECTOR_POSTINGSEGMENT_H_
