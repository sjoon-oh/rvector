// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Read-only FILEIO (SPFresh) posting source: description, row offsets and decoders that turn
// page-aligned raw SSD reads into rows. CPU-only.
#ifndef _SPTAG_RVECTOR_POSTINGSOURCE_H_
#define _SPTAG_RVECTOR_POSTINGSOURCE_H_

#include "inc/Core/Common.h"
#include "inc/Core/RVector/Posting/CheckedArithmetic.h"

#include <functional>
#include <memory>
#include <limits>
#include <string>
#include <vector>

namespace SPTAG
{
class VectorIndex;

namespace RVECTOR
{

// 64-bit only: std::uint64_t sizes are converted to std::size_t without range checks.
static_assert(sizeof(std::size_t) == 8, "SPTAG posting runtime requires a 64-bit std::size_t");

// One data file backing the postings.
struct PostingFileDescriptor
{
    std::string path;
    std::uint64_t sizeBytes = 0;
};

// Immutable metadata captured once per source.
struct PostingSourceSnapshot
{
    VectorValueType valueType = VectorValueType::Undefined;
    DimensionType dimension = 0;

    SizeType vectorCount = 0;

    SizeType postingCount = 0;
    std::vector<PostingFileDescriptor> files;

    // Bytes before each row's vector: 4 (VID) or 5 (VID + SPFresh version, skipped when decoding).
    // Rows are interleaved, uncompressed and unquantized; the factory refuses other indexes.
    std::uint32_t rowHeaderBytes = sizeof(int);

    bool deletedVectors = false;
};

// Location and extent of one posting (bytes, except row counts). The read span [alignedOffset,
// alignedOffset + readBytes) is page-aligned; the body starts pageOffset bytes into it.
struct PostingSourceRecord
{
    SizeType postingID = -1;

    std::uint32_t fileID = 0;
    std::uint64_t alignedOffset = 0;

    std::uint64_t readBytes = 0;
    std::uint64_t pageOffset = 0;

    std::uint64_t originalBodyBytes = 0;
    std::uint64_t originalRows = 0;

    // Rows that may be decoded; at most originalRows.
    std::uint64_t effectiveRows = 0;
};

bool SamePostingSourceRecord(const PostingSourceRecord &left, const PostingSourceRecord &right) noexcept;

using PostingRowSink = std::function<ErrorCode(SizeType, const void *, std::size_t)>;

inline bool ComputePostingRowOffsets(std::uint64_t recordBytes, std::uint64_t row, std::uint64_t effectiveRows,
                                     std::uint64_t &vectorIDOffset, std::uint64_t &vectorOffset,
                                     std::uint64_t headerBytes = sizeof(int))
{
    if (headerBytes < sizeof(int) || recordBytes < headerBytes || row >= effectiveRows)
    {
        return false;
    }

    // Interleaved layout: each record is [4-byte VID][optional version byte][vector].
    return CheckedPostingMultiply(recordBytes, row, vectorIDOffset) &&
           CheckedPostingAdd(vectorIDOffset, headerBytes, vectorOffset);
}

// Checks a record against its snapshot (Key_OverFlow: out of range; DiskIOFail: bad sizes).
ErrorCode ValidatePostingSourceRecord(const PostingSourceSnapshot &snapshot, const PostingSourceRecord &record);

ErrorCode DecodePostingRows(const PostingSourceSnapshot &snapshot, const PostingSourceRecord &record,
                            const void *alignedReadBuffer, std::size_t readableBytes, std::uint64_t firstRow,
                            std::uint64_t rowCount, const PostingRowSink &sink);

// Read-only view of a posting source. Snapshot() stays valid for the lifetime of the source.
class IPostingSource
{
  public:
    virtual ~IPostingSource() = default;
    virtual const PostingSourceSnapshot &Snapshot() const = 0;

    virtual ErrorCode Describe(SizeType postingID, PostingSourceRecord &output) const = 0;

    virtual ErrorCode DecodeRange(const PostingSourceRecord &record, const void *alignedReadBuffer,
                                  std::size_t readableBytes, std::uint64_t firstRow, std::uint64_t rowCount,
                                  const PostingRowSink &sink) const = 0;

    // Whether DecodeRange reads the rows from the raw read buffer (true) or from the searcher's
    // own memory, ignoring the buffer (false: PostingInMemory, where the native search hands no
    // raw posting bytes to NativePostingSearchObserver::postingRead).
    virtual bool NeedsReadBuffer() const
    {
        return true;
    }
};

ErrorCode CreatePostingSource(const std::shared_ptr<VectorIndex> &index, std::shared_ptr<IPostingSource> &output,
                              std::string *unsupportedReason = nullptr);

} // namespace RVECTOR
} // namespace SPTAG

#endif // _SPTAG_RVECTOR_POSTINGSOURCE_H_
