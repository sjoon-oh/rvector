// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "inc/Core/RVector/Posting/PostingSource.h"
#include "inc/Core/SPANN/Index.h"
#include "inc/Core/SPANN/ExtraDynamicSearcher.h"

#include <atomic>
#include <cstring>
#include <limits>
#include <new>
#include <utility>

namespace SPTAG
{
namespace RVECTOR
{
// Posting source adapter for loaded FILEIO (SPFresh) SPANN indexes: live posting records, CPU
// decoding of gathered posting bytes into per-row (VID, vector) callbacks, and the factory.
namespace
{

// Decodes rows [firstRow, firstRow + rowCount) as type T: validates every offset and VID first
// (nothing is delivered for a corrupt range), then calls the sink per row; a sink error stops it.
template <typename T>
ErrorCode DecodeTypedRows(const PostingSourceSnapshot &snapshot, const PostingSourceRecord &record,
                          const unsigned char *raw, std::size_t readableBytes, std::uint64_t firstRow,
                          std::uint64_t rowCount, const PostingRowSink &sink)
{
    // Offsets are bytes in the original SSD row layout, not decoded coordinates.
    const std::uint64_t vectorBytes = static_cast<std::uint64_t>(snapshot.dimension) * sizeof(T);

    // Row header: VID (static) or VID plus the SPFresh version byte (FILEIO).
    const std::uint64_t headerBytes = snapshot.rowHeaderBytes;
    const std::uint64_t recordBytes = vectorBytes + headerBytes;
    const std::uint64_t endRow = firstRow + rowCount;

    // Phase 1: validate the whole range before publishing any row.
    for (std::uint64_t row = firstRow; row < endRow; ++row)
    {
        std::uint64_t idOffset = 0;
        std::uint64_t vectorOffset = 0;
        std::uint64_t idEnd = 0;
        std::uint64_t vectorEnd = 0;
        if (!ComputePostingRowOffsets(recordBytes, row, record.effectiveRows, idOffset, vectorOffset, headerBytes) ||
            !CheckedPostingAdd(idOffset, record.pageOffset, idOffset) ||
            !CheckedPostingAdd(vectorOffset, record.pageOffset, vectorOffset) ||
            !CheckedPostingAdd(idOffset, sizeof(int), idEnd) ||
            !CheckedPostingAdd(vectorOffset, vectorBytes, vectorEnd) || idEnd > readableBytes ||
            vectorEnd > readableBytes)
        {
            return ErrorCode::DiskIOFail;
        }

        int vectorID = -1;

        // memcpy: a VID may lie at an unaligned page offset.
        std::memcpy(&vectorID, raw + idOffset, sizeof(vectorID));
        if (vectorID < 0 || vectorID >= snapshot.vectorCount)
        {
            return ErrorCode::Key_OverFlow;
        }
    }

    // Phase 2: deliver each row (offsets already validated).
    for (std::uint64_t row = firstRow; row < endRow; ++row)
    {
        std::uint64_t idOffset = 0;
        std::uint64_t vectorOffset = 0;
        ComputePostingRowOffsets(recordBytes, row, record.effectiveRows, idOffset, vectorOffset, headerBytes);
        idOffset += record.pageOffset;
        vectorOffset += record.pageOffset;

        int vectorID = -1;
        std::memcpy(&vectorID, raw + idOffset, sizeof(vectorID));
        const void *vector = raw + vectorOffset;

        // The sink borrows the vector only during the callback; a cache builder must copy it.
        ErrorCode status = sink(vectorID, vector, static_cast<std::size_t>(vectorBytes));
        if (status != ErrorCode::Success)
        {
            return status;
        }
    }

    return ErrorCode::Success;
}

// IPostingSource over a loaded FILEIO (SPFresh) searcher; keeps the searcher and head index
// alive. Records are live; DecodeRange refuses a record that no longer matches its posting.
template <typename T> class FileIoPostingSource : public IPostingSource
{
  public:
    FileIoPostingSource(std::shared_ptr<SPANN::ExtraDynamicSearcher<T>> searcher,
                        std::shared_ptr<VectorIndex> headIndex, PostingSourceSnapshot snapshot)
        : m_searcher(std::move(searcher)), m_headIndex(std::move(headIndex)), m_snapshot(std::move(snapshot))
    {
    }

    // Layout captured when the source was created.
    const PostingSourceSnapshot &Snapshot() const override
    {
        return m_snapshot;
    }

    // Current record of posting `postingID`; Key_OverFlow if the CID does not exist (yet).
    ErrorCode Describe(SizeType postingID, PostingSourceRecord &output) const override
    {
        return m_searcher->DescribePostingSourceRecord(m_snapshot, postingID, output);
    }

    // Decodes rows after checking that the record still describes the posting.
    ErrorCode DecodeRange(const PostingSourceRecord &record, const void *alignedReadBuffer, std::size_t readableBytes,
                          std::uint64_t firstRow, std::uint64_t rowCount, const PostingRowSink &sink) const override
    {
        PostingSourceRecord current;
        if (Describe(record.postingID, current) != ErrorCode::Success || !SamePostingSourceRecord(record, current))
        {
            return ErrorCode::Key_OverFlow;
        }

        // PostingInMemory: the rows come from the searcher's store (same rows, same sink calls).
        if (m_searcher->PostingStoreActive())
        {
            return m_searcher->DecodeStoredPostingRows(m_snapshot, record, firstRow, rowCount,
                                                       sink);
        }
        return DecodePostingRows(m_snapshot, record, alignedReadBuffer, readableBytes, firstRow, rowCount, sink);
    }

    // The raw read buffer is needed unless the searcher serves the rows from memory.
    bool NeedsReadBuffer() const override
    {
        return !m_searcher->PostingStoreActive();
    }

  private:
    // Keeps the loaded objects alive across Index destruction/reset.
    std::shared_ptr<SPANN::ExtraDynamicSearcher<T>> m_searcher;
    std::shared_ptr<VectorIndex> m_headIndex;
    const PostingSourceSnapshot m_snapshot;
};

// Writes `text` to *reason if the pointer is non-null.
void Explain(std::string *reason, const char *text)
{
    if (reason != nullptr)
    {
        *reason = text;
    }
}

// Builds a source for a typed SPANN Index<T>. Accepts only loaded FILEIO (SPFresh), uncompressed,
// unquantized indexes; otherwise returns Fail and sets `reason`.
template <typename T>
ErrorCode CreateTypedSource(const std::shared_ptr<SPANN::Index<T>> &index, std::shared_ptr<IPostingSource> &output,
                            std::string *reason)
{
    auto searcher =
        std::dynamic_pointer_cast<SPANN::ExtraDynamicSearcher<T>>(index->GetDiskIndex());
    auto head = index->GetMemoryIndex();
    if (!searcher || !head || index->GetOptions()->m_storage != Storage::FILEIO)
    {
        Explain(reason, "Only loaded FILEIO posting searchers are supported");
        return ErrorCode::Fail;
    }

    if (index->GetOptions()->m_enableDataCompression)
    {
        Explain(reason, "Compressed posting sources are not supported");
        return ErrorCode::Fail;
    }

    if (index->m_pQuantizer || head->m_pQuantizer)
    {
        Explain(reason, "Quantized posting sources are not supported");
        return ErrorCode::Fail;
    }

    // Capture the layout; records are produced on demand.
    PostingSourceSnapshot snapshot;
    snapshot.deletedVectors = index->GetNumDeleted() != 0;
    ErrorCode status = searcher->CapturePostingSourceLayout(snapshot);
    if (status != ErrorCode::Success)
    {
        Explain(reason, "FILEIO posting layout failed validation");
        return status;
    }

    // The CID capacity must cover every head; the dimension must match the head index.
    if (snapshot.dimension != head->GetFeatureDim() || snapshot.postingCount < head->GetNumSamples())
    {
        Explain(reason, "Posting metadata does not match the loaded head index");
        return ErrorCode::DimensionSizeMismatch;
    }

    output = std::make_shared<FileIoPostingSource<T>>(searcher, head, std::move(snapshot));
    return ErrorCode::Success;
}

} // namespace

// Field-by-field comparison of two source records.
bool SamePostingSourceRecord(const PostingSourceRecord &left, const PostingSourceRecord &right) noexcept
{
    return left.postingID == right.postingID && left.fileID == right.fileID &&
           left.alignedOffset == right.alignedOffset && left.readBytes == right.readBytes &&
           left.pageOffset == right.pageOffset && left.originalBodyBytes == right.originalBodyBytes &&
           left.originalRows == right.originalRows && left.effectiveRows == right.effectiveRows;
}

// Validates a record against its snapshot (ids, ranges, alignment, row counts, body size, read
// extent within span and file). Returns Success, Key_OverFlow (ids/ranges) or DiskIOFail (sizes).
ErrorCode ValidatePostingSourceRecord(const PostingSourceSnapshot &snapshot, const PostingSourceRecord &record)
{
    // 0 for an unsupported value type.
    const std::size_t valueBytes = GetValueTypeSize(snapshot.valueType);
    if (snapshot.dimension <= 0 || snapshot.vectorCount < 0 || snapshot.postingCount < 0 || valueBytes == 0 ||
        record.postingID < 0 ||
        record.postingID >= snapshot.postingCount || record.fileID >= snapshot.files.size() ||
        record.pageOffset >= PageSize || record.alignedOffset % PageSize != 0 || record.readBytes % PageSize != 0 ||
        record.effectiveRows > record.originalRows)
    {
        return ErrorCode::Key_OverFlow;
    }

    // Checked arithmetic, so wraparound cannot approve a short read.
    std::uint64_t vectorBytes = 0;
    std::uint64_t recordBytes = 0;
    std::uint64_t originalBytes = 0;
    std::uint64_t effectiveBytes = 0;
    std::uint64_t endOffset = 0;

    // The record size includes the per-row header.
    if (snapshot.rowHeaderBytes < sizeof(int) ||
        !CheckedPostingMultiply(snapshot.dimension, valueBytes, vectorBytes) ||
        !CheckedPostingAdd(vectorBytes, snapshot.rowHeaderBytes, recordBytes) ||
        !CheckedPostingMultiply(record.originalRows, recordBytes, originalBytes) ||
        originalBytes != record.originalBodyBytes ||
        !CheckedPostingMultiply(record.effectiveRows, recordBytes, effectiveBytes) ||
        !CheckedPostingAdd(record.pageOffset, effectiveBytes, effectiveBytes) || effectiveBytes > record.readBytes ||
        !CheckedPostingAdd(record.alignedOffset, record.readBytes, endOffset) ||
        endOffset > snapshot.files[record.fileID].sizeBytes ||
        record.readBytes > (std::numeric_limits<std::size_t>::max)())
    {
        return ErrorCode::DiskIOFail;
    }

    return ErrorCode::Success;
}

// Decodes a row range from a page-aligned read buffer (at record.alignedOffset) into `sink` after
// validating record and range. bad_alloc -> MemoryOverFlow, other exceptions -> Fail.
ErrorCode DecodePostingRows(const PostingSourceSnapshot &snapshot, const PostingSourceRecord &record,
                            const void *alignedReadBuffer, std::size_t readableBytes, std::uint64_t firstRow,
                            std::uint64_t rowCount, const PostingRowSink &sink)
{
    ErrorCode status = ValidatePostingSourceRecord(snapshot, record);
    if (status != ErrorCode::Success)
    {
        return status;
    }

    std::uint64_t endRow = 0;
    if (!CheckedPostingAdd(firstRow, rowCount, endRow) || endRow > record.effectiveRows)
    {
        return ErrorCode::Key_OverFlow;
    }

    // An empty range needs no buffer or sink, but only after the checks above.
    if (rowCount == 0)
    {
        return ErrorCode::Success;
    }

    if (!sink || alignedReadBuffer == nullptr)
    {
        return ErrorCode::LackOfInputs;
    }

    if (readableBytes < record.readBytes)
    {
        return ErrorCode::DiskIOFail;
    }

    const auto *raw = static_cast<const unsigned char *>(alignedReadBuffer);
    try
    {
        switch (snapshot.valueType)
        {
        case VectorValueType::UInt8:
            return DecodeTypedRows<std::uint8_t>(snapshot, record, raw, readableBytes, firstRow, rowCount, sink);
        case VectorValueType::Int8:
            return DecodeTypedRows<std::int8_t>(snapshot, record, raw, readableBytes, firstRow, rowCount, sink);
        case VectorValueType::Int16:
            return DecodeTypedRows<std::int16_t>(snapshot, record, raw, readableBytes, firstRow, rowCount, sink);
        case VectorValueType::Float:
            return DecodeTypedRows<float>(snapshot, record, raw, readableBytes, firstRow, rowCount, sink);
        default:
            return ErrorCode::Fail;
        }
    }
    catch (const std::bad_alloc &)
    {
        return ErrorCode::MemoryOverFlow;
    }
    catch (const std::exception &)
    {
        return ErrorCode::Fail;
    }
}

// Creates a posting source for `index` (uint8, int8, int16 or float FILEIO index). On failure
// `output` is empty and `unsupportedReason`, if given, explains why.
ErrorCode CreatePostingSource(const std::shared_ptr<VectorIndex> &index, std::shared_ptr<IPostingSource> &output,
                              std::string *unsupportedReason)
{
    // Clear any previous adapter so a failure never leaves another index's metadata.
    output.reset();
    if (unsupportedReason != nullptr)
    {
        unsupportedReason->clear();
    }

    if (!index)
    {
        Explain(unsupportedReason, "No index was provided");
        return ErrorCode::EmptyIndex;
    }

    try
    {
// Tries the typed adapter for one value type; returns from the function on the first match.
#define TRY_POSTING_SOURCE(Type)                                                                                       \
    if (auto typed = std::dynamic_pointer_cast<SPANN::Index<Type>>(index))                                             \
    {                                                                                                                  \
        return CreateTypedSource(typed, output, unsupportedReason);                                                    \
    }

        TRY_POSTING_SOURCE(std::uint8_t)
        TRY_POSTING_SOURCE(std::int8_t)
        TRY_POSTING_SOURCE(std::int16_t)
        TRY_POSTING_SOURCE(float)
#undef TRY_POSTING_SOURCE
    }
    catch (const std::bad_alloc &)
    {
        Explain(unsupportedReason, "Insufficient memory to capture source metadata");
        return ErrorCode::MemoryOverFlow;
    }

    Explain(unsupportedReason, "The index type has no supported FILEIO posting adapter");
    return ErrorCode::Fail;
}

} // namespace RVECTOR
} // namespace SPTAG
