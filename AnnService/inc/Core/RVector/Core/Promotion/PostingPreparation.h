// Posting preparation: preflight sizing, decoding borrowed reads into segments, native search.
#pragma once

#include "inc/Core/RVector/Posting/NativeSearch.h"
#include "inc/Core/RVector/Core/Promotion/PromotionCapture.h"
#include "inc/Core/RVector/Core/Residency.h"

namespace SPTAG::RVECTOR
{

// Prepared postings and the logical read volume. The task fails if the native search scored any
// row, so a published result never has scored rows.
struct PostingPreparationResult
{
    // Holds working credit until the arrays enter a residency transaction.
    std::shared_ptr<const void> workingOwner;

    // In preparation order.
    std::vector<HostPosting> postings;

    std::uint64_t logicalReadBytes = 0;
    std::uint64_t segmentBytes = 0;
};

// Stateless helpers shared by both decoders and both preflight sizers.

// Decodes rows [firstSourceRow, firstSourceRow + validRows) of `record` from the borrowed read
// `raw` (readableBytes >= record.readBytes) into `segment` (layout.segmentBytes, validRows rows).
ErrorCode DecodePostingSegment(const IPostingSource &source, const PostingSourceRecord &record,
                               const void *raw, std::size_t readableBytes,
                               std::uint64_t firstSourceRow, std::uint64_t validRows,
                               const SegmentLayout &layout, unsigned char *segment,
                               std::uint64_t &decoded);

// Adds, in closed form, the bytes and count of the segments of one posting of `effectiveRows`
// rows (at most `segmentRows` > 0 each) to `segmentBytes` and `segmentCount`. 
bool AddPostingSegmentSizes(std::uint64_t effectiveRows, std::uint64_t segmentRows,
                            std::uint64_t dimension, std::uint64_t valueTypeBytes,
                            std::uint64_t &segmentBytes, std::uint64_t &segmentCount) noexcept;

constexpr std::uint64_t HostSegmentOverheadBytes = sizeof(HostSegment) + 128;

// Adds the bookkeeping margins once the preflight counts are final, in this order (on overflow
// returns false, keeping earlier updates); posting preparation passes HostSegmentOverheadBytes:
//   backingBytes     = segmentBytes + segmentCount * (sizeof(SegmentBacking) + 128)
//   persistentBytes += postingCount * (sizeof(HostPosting) + sizeof(PostingSourceRecord) + 128)
//   persistentBytes += segmentCount * perSegmentPersistentBytes
//   reservedBytes    = backingBytes + persistentBytes
bool AddQueryCachePromotionOverheads(PromotionPreflight &result,
                                     std::uint64_t perSegmentPersistentBytes) noexcept;

void DecodePostingSegments(const IPostingSource &source, const PostingSourceRecord &record,
                           const void *raw, std::size_t readableBytes, std::uint64_t segmentRows,
                           HostPosting &output, std::shared_ptr<const void> backingOwner = {});

// Estimates the memory needed to prepare postingIDs (segmentBytes per segment, limit in bytes)
PromotionPreflight PreflightQueryCachePostings(const IPostingSource &source,
                                               const std::vector<SizeType> &postingIDs,
                                               std::uint64_t segmentBytes,
                                               std::uint64_t limit) noexcept;

// Inputs of one preparation.
struct PostingPreparationConfig
{
    std::shared_ptr<const IPostingSource> source;
    std::shared_ptr<const void> sourceOwner;
    
    // Owned copy, so a detached preparation never pins the client batch.
    std::vector<unsigned char> query;
    std::vector<BasicResult> rawHeads;
    std::vector<SizeType> postingIDs;

    std::uint64_t segmentBytes = 65536;
    std::uint64_t byteLimit = 0;

    // Owner whose release returns the backing byte credit.
    std::shared_ptr<const void> backingOwner;

    // Owner whose release returns the working byte credit.
    std::shared_ptr<const void> workingOwner;

    NativeAsyncContinuation nativeAsyncContinuation;
};

// The task owns the observer and native child; the caller keeps `output` alive until DONE,
// including the cancellation drain.
std::unique_ptr<CpuSearchTask> BeginQueryCachePostingPreparation(PostingPreparationConfig config,
                                                                 PostingPreparationResult &output);

} // namespace SPTAG::RVECTOR
