// Promotion preflight sizing and the segment buffer that keeps its byte lease alive.
#pragma once

#include "inc/Core/RVector/Posting/PostingSegment.h"
#include "inc/Core/RVector/Posting/PostingSource.h"

#include <cstdint>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

namespace SPTAG::RVECTOR
{

// Preflight outcome before any allocation: Ready, or why the promotion cannot proceed.
enum class PromotionPreflightStatus
{
    Ready,
    UnsupportedType,
    InvalidShape,
    InvalidSource,
    TooLarge,
    Overflow,
    AllocationFailure
};

// Preflight sizing; sizes are in bytes.
struct PromotionPreflight
{
    PromotionPreflightStatus status = PromotionPreflightStatus::InvalidShape;

    // Array lengths are exact; allocator/owner and retained working charges are conservative.
    std::uint64_t segmentBytes = 0;
    std::uint64_t backingBytes = 0;
    std::uint64_t persistentBytes = 0;
    std::uint64_t reservedBytes = 0;

    std::uint64_t segmentCount = 0;
    std::uint64_t postingCount = 0;
};

// Segment buffer. Aliasing owners of `bytes` own this wrapper, so the byte lease survives a
// failed DMA that moves the buffer into process-lifetime quarantine.
struct SegmentBacking
{
    // Byte lease; lives as long as the buffer.
    std::shared_ptr<const void> byteOwner;

    // Zero-initialized buffer of `size` bytes.
    std::vector<unsigned char> bytes;

    SegmentBacking(std::size_t size, std::shared_ptr<const void> owner)
        : byteOwner(std::move(owner)), bytes(size, 0)
    {
    }
};

} // namespace SPTAG::RVECTOR
