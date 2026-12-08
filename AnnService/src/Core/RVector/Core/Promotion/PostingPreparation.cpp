#include "inc/Core/RVector/Core/Promotion/PostingPreparation.h"
#include "inc/Core/RVector/Pipeline/ChildTask.h"
#include "inc/Core/RVector/Posting/PostingSegment.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

// CPU posting preparation for promotion: native reads decoded into matrix + VID host planes.
namespace SPTAG::RVECTOR
{
namespace
{
void Require(bool valid, const char *message)
{
    if (!valid)
        throw std::runtime_error(message);
}
} // namespace

// Decodes one segment's rows into the caller's buffer. A malformed row returns Fail; never throws.
ErrorCode DecodePostingSegment(const IPostingSource &source, const PostingSourceRecord &record,
                               const void *raw, std::size_t readableBytes,
                               std::uint64_t firstSourceRow, std::uint64_t validRows,
                               const SegmentLayout &layout, unsigned char *segment,
                               std::uint64_t &decoded)
{
    const PostingSourceSnapshot &snapshot = source.Snapshot();
    decoded = 0;
    return source.DecodeRange(
        record, raw, readableBytes, firstSourceRow, validRows, [&](SizeType id, const void *vector, std::size_t bytes) {
            // Check shape and VID range; `decoded` bounds writes to validRows.
            if (!vector || bytes != layout.vectorBytes || decoded >= validRows || id < 0 || id >= snapshot.vectorCount)
                return ErrorCode::Fail;

            // Copy raw coordinate bits and VID; the decoder's pointer is only borrowed.
            std::memcpy(segment + decoded * layout.vectorBytes, vector, bytes);
            std::memcpy(segment + layout.idOffset + decoded * sizeof(SizeType), &id, sizeof(id));
            ++decoded;
            return ErrorCode::Success;
        });
}

// Closed-form sizing (no loop per segment): `full` segments share one layout, the tail its own.
bool AddPostingSegmentSizes(std::uint64_t effectiveRows, std::uint64_t segmentRows,
                            std::uint64_t dimension, std::uint64_t valueTypeBytes,
                            std::uint64_t &segmentBytes, std::uint64_t &segmentCount) noexcept
{
    const std::uint64_t full = effectiveRows / segmentRows;
    const std::uint64_t tail = effectiveRows % segmentRows;
    SegmentLayout layout;
    std::uint64_t bytes = 0;

    // The first failing layout or overflow stops the chain.
    if ((full && (!MakeSegmentLayout(segmentRows, dimension, valueTypeBytes, layout) ||
                  !CheckedPostingMultiply(full, layout.segmentBytes, bytes) ||
                  !CheckedPostingAdd(segmentBytes, bytes, segmentBytes))) ||
        (tail && (!MakeSegmentLayout(tail, dimension, valueTypeBytes, layout) ||
                  !CheckedPostingAdd(segmentBytes, layout.segmentBytes, segmentBytes))) ||
        !CheckedPostingAdd(segmentCount, full, segmentCount) ||
        (tail && !CheckedPostingAdd(segmentCount, 1, segmentCount)))
        return false;
    return true;
}

// Adds bookkeeping estimates: reservedBytes = decoded backing + persistent metadata. The 128-byte
// margins cover shared ownership, vector objects and allocator bookkeeping.
bool AddQueryCachePromotionOverheads(PromotionPreflight &result,
                                     std::uint64_t perSegmentPersistentBytes) noexcept
{
    std::uint64_t overhead = 0;
    result.backingBytes = result.segmentBytes;
    return CheckedPostingMultiply(result.segmentCount, sizeof(SegmentBacking) + 128, overhead) &&
           CheckedPostingAdd(result.backingBytes, overhead, result.backingBytes) &&
           CheckedPostingMultiply(result.postingCount,
                                  sizeof(HostPosting) + sizeof(PostingSourceRecord) + 128,
                                  overhead) &&
           CheckedPostingAdd(result.persistentBytes, overhead, result.persistentBytes) &&
           CheckedPostingMultiply(result.segmentCount, perSegmentPersistentBytes, overhead) &&
           CheckedPostingAdd(result.persistentBytes, overhead, result.persistentBytes) &&
           CheckedPostingAdd(result.backingBytes, result.persistentBytes, result.reservedBytes);
}

// Decodes one posting into segments of up to `segmentRows` rows, each laid out as
// [rows x vectorBytes matrix][padding][rows x VID]. `output` is replaced only on success.
// Throws on an incomplete read, a changed source record or omitted rows.
void DecodePostingSegments(const IPostingSource &source, const PostingSourceRecord &record,
                           const void *raw, std::size_t readableBytes, std::uint64_t segmentRows,
                           HostPosting &output, std::shared_ptr<const void> backingOwner)
{
    // Validate the raw read and re-check the record against the live source. With
    // PostingInMemory the source decodes from memory and no raw bytes are passed (raw is null).
    Require((raw || !source.NeedsReadBuffer()) && segmentRows && readableBytes >= record.readBytes,
            "Posting preparation received an incomplete native read");
    PostingSourceRecord current;
    Require(source.Describe(record.postingID, current) == ErrorCode::Success &&
                SamePostingSourceRecord(current, record) && current.effectiveRows,
            "Posting source policy changed during preparation");

    // Decode segment by segment.
    HostPosting posting;
    posting.postingID = record.postingID;
    posting.effectiveRows = record.effectiveRows;
    const PostingSourceSnapshot &snapshot = source.Snapshot();
    for (std::uint64_t first = 0; first < record.effectiveRows;)
    {
        HostSegment segment;
        segment.firstSourceRow = first;
        segment.validRows = (std::min)(segmentRows, record.effectiveRows - first);
        SegmentLayout layout;
        Require(MakeSegmentLayout(segment.validRows, snapshot.dimension,
                                  GetValueTypeSize(snapshot.valueType), layout),
                "Posting preparation decoded layout overflow");

        // One zero-initialised backing per segment, filled in place.
        auto backing = std::make_shared<SegmentBacking>(layout.segmentBytes, backingOwner);
        std::uint64_t decoded = 0;
        const auto status =
            DecodePostingSegment(source, current, raw, readableBytes, first, segment.validRows,
                                 layout, backing->bytes.data(), decoded);
        Require(status == ErrorCode::Success && decoded == segment.validRows,
                "Posting preparation decoder omitted effective rows");

        // Aliasing retains the budget lease even if an accepted DMA is quarantined.
        segment.data = std::shared_ptr<const std::vector<unsigned char>>(backing, &backing->bytes);
        posting.segments.push_back(std::move(segment));
        first += decoded;
    }

    output = std::move(posting);
}

// Dry run for promoting `postingIDs`: sums decoded bytes, segments and overhead, and reports
// Ready or the rejection reason (including more than `limit` bytes). Never throws.
PromotionPreflight PreflightQueryCachePostings(const IPostingSource &source,
                                               const std::vector<SizeType> &postingIDs,
                                               std::uint64_t segmentBytes,
                                               std::uint64_t limit) noexcept
{
    PromotionPreflight result;

    const auto reject = [&](PromotionPreflightStatus status) {
        result.status = status;
        return result;
    };

    try
    {
        const PostingSourceSnapshot &snapshot = source.Snapshot();
        std::uint64_t segmentRows = 0;
        if (!MakeGpuNumericContract(snapshot.valueType, snapshot.dimension).supported)
            return reject(PromotionPreflightStatus::UnsupportedType);
        if (postingIDs.empty() ||
            SegmentRowCapacity(snapshot.valueType, snapshot.dimension, segmentBytes, segmentRows) !=
                ErrorCode::Success ||
            !segmentRows)
            return reject(PromotionPreflightStatus::InvalidShape);

        std::unordered_set<SizeType> unique;
        result.persistentBytes = 4096;
        result.postingCount = postingIDs.size();
        for (const auto cid : postingIDs)
        {
            if (!unique.insert(cid).second)
                return reject(PromotionPreflightStatus::InvalidShape);
            PostingSourceRecord record;
            if (source.Describe(cid, record) != ErrorCode::Success || record.postingID != cid)
                return reject(PromotionPreflightStatus::InvalidSource);
            if (!record.effectiveRows || record.effectiveRows > record.originalRows || !record.readBytes)
                return reject(PromotionPreflightStatus::InvalidShape);
            if (!AddPostingSegmentSizes(record.effectiveRows, segmentRows, snapshot.dimension,
                                        GetValueTypeSize(snapshot.valueType), result.segmentBytes,
                                        result.segmentCount))
                return reject(PromotionPreflightStatus::Overflow);
        }

        // This preflight charges only the segment descriptor per segment.
        if (!AddQueryCachePromotionOverheads(result, HostSegmentOverheadBytes))
            return reject(PromotionPreflightStatus::Overflow);
        if (result.reservedBytes > limit)
            return reject(PromotionPreflightStatus::TooLarge);

        result.status = PromotionPreflightStatus::Ready;
        return result;
    }
    catch (const std::bad_alloc &)
    {
        return reject(PromotionPreflightStatus::AllocationFailure);
    }
    catch (...)
    {
        return reject(PromotionPreflightStatus::InvalidShape);
    }
}

namespace
{
// ChildTask that prepares one query's posting set: Start() runs the native continuation, which
// decodes each posting as it arrives; Finish() checks all were seen and publishes `output_`.
// On error the task still drains the native child (its async I/O may borrow this storage).
class PostingPreparationTask final : public ChildTask
{
  public:
    PostingPreparationTask(PostingPreparationConfig config, PostingPreparationResult &output)
        : config_(std::move(config)), output_(output)
    {
    }

  protected:
    std::unique_ptr<CpuSearchTask> Start() override
    {
        return Prepare();
    }

    // A preparation never scores rows; a scored row fails the task.
    void Finish() override
    {
        Require(!decodingFailed_ && observer_.scoredRows == 0,
                "Posting preparation decoding failed or unexpectedly scored vectors");
        for (const auto ready : observed_)
            Require(ready, "Native continuation omitted a requested Posting");

        output_ = std::move(pending_);
    }

    const char *ChildFailure() const noexcept override
    {
        return "Native Posting preparation failed";
    }

  private:
    // One-time setup: validate, build lookup tables, install the observer and start the child.
    std::unique_ptr<CpuSearchTask> Prepare()
    {
        // Phase 1: validate config, shapes and byte budget; the source owner pins segment data.
        Require(config_.source && config_.nativeAsyncContinuation && config_.sourceOwner,
                "Posting preparation requires an owned native source");

        const PostingSourceSnapshot &snapshot = config_.source->Snapshot();
        std::uint64_t queryBytes = 0;
        Require(CheckedPostingMultiply(snapshot.dimension, GetValueTypeSize(snapshot.valueType), queryBytes) &&
                    queryBytes == config_.query.size() && !config_.rawHeads.empty(),
                "Posting preparation query/head shape mismatch");

        const PromotionPreflight check = PreflightQueryCachePostings(
            *config_.source, config_.postingIDs, config_.segmentBytes, config_.byteLimit);
        Require(check.status == PromotionPreflightStatus::Ready, "Posting preparation preflight denied");

        std::uint64_t headBytes = 0, reservedBytes = 0;
        Require(CheckedPostingMultiply(config_.rawHeads.size(), sizeof(BasicResult), headBytes) &&
                    CheckedPostingAdd(check.reservedBytes, queryBytes, reservedBytes) &&
                    CheckedPostingAdd(reservedBytes, headBytes, reservedBytes) &&
                    reservedBytes <= config_.byteLimit,
                "Posting preparation detached metadata exceeds byte admission");

        // Rows of every segment but a posting's last.
        std::uint64_t segmentRows = 0;
        Require(SegmentRowCapacity(snapshot.valueType, snapshot.dimension, config_.segmentBytes,
                                   segmentRows) == ErrorCode::Success,
                "Posting preparation segment layout invalid");

        // Phase 2: layout and per-posting bookkeeping.
        segmentRows_ = segmentRows;
        pending_.workingOwner = config_.workingOwner;
        pending_.segmentBytes = check.segmentBytes;

        pending_.postings.resize(config_.postingIDs.size());
        records_.resize(config_.postingIDs.size());
        observed_.resize(config_.postingIDs.size(), false);
        for (std::size_t index = 0; index < config_.postingIDs.size(); ++index)
        {
            const int cid = config_.postingIDs[index];
            Require(config_.source->Describe(cid, records_[index]) == ErrorCode::Success,
                    "Posting source disappeared after preparation preflight");
            positions_.emplace(cid, index);
        }

        // Phase 3: visit only requested postings, score no rows, decode each delivered posting.
        observer_.allowPosting = [this](SizeType cid) { return positions_.find(cid) != positions_.end(); };
        observer_.allowRow = [](SizeType, std::uint64_t) { return false; };

        observer_.postingRead = [this](SizeType cid, const void *raw, std::size_t bytes) {
            if (decodingFailed_)
                return;

            try
            {
                const auto found = positions_.find(cid);
                Require(found != positions_.end() && !observed_[found->second],
                        "Native preparation delivered a duplicate or non-requested Posting");
                const std::uint64_t index = found->second;

                DecodePostingSegments(*config_.source, records_[index], raw, bytes, segmentRows_,
                                      pending_.postings[index], config_.backingOwner);
                observed_[index] = true;

                Require(CheckedPostingAdd(pending_.logicalReadBytes, records_[index].readBytes,
                                          pending_.logicalReadBytes),
                        "Posting preparation read counters overflow");
            }
            catch (...)
            {
                // Never unwind through the native AIO callback; completion still drains first.
                decodingFailed_ = true;
            }
        };

        // The native continuation is the child task driven by ChildTask.
        std::unique_ptr<CpuSearchTask> native =
            config_.nativeAsyncContinuation(config_.query.data(), config_.rawHeads, &observer_, results_, scanned_);
        Require(static_cast<bool>(native), "Native preparation factory returned no task");
        return native;
    }

    PostingPreparationConfig config_;
    PostingPreparationResult &output_;
    PostingPreparationResult pending_;

    NativePostingSearchObserver observer_;
    std::vector<BasicResult> results_;
    std::vector<PostingSourceRecord> records_;
    std::vector<bool> observed_;
    std::unordered_map<SizeType, std::size_t> positions_;
    std::uint64_t segmentRows_ = 0;
    int scanned_ = 0;
    bool decodingFailed_ = false;
};
} // namespace

std::unique_ptr<CpuSearchTask> BeginQueryCachePostingPreparation(PostingPreparationConfig config,
                                                                 PostingPreparationResult &output)
{
    return std::make_unique<PostingPreparationTask>(std::move(config), output);
}

} // namespace SPTAG::RVECTOR
