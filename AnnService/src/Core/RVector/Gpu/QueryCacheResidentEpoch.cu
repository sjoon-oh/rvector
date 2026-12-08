// Epoch metadata builder of the resident GPU QueryCache backend: validates the input, shares
// unchanged rows/pages with the previous epoch and lists the H2D/D2D copies that
// PendingEpoch::Poll submits in bounded quanta. Host code only (no kernels or __device__ globals).
#include "QueryCacheResidentInternal.h"

#include <chrono>

namespace SPTAG
{
namespace RVECTOR
{

namespace
{
using gpu_resident_detail::Check;
using gpu_resident_detail::Add;
using gpu_resident_detail::Multiply;
using gpu_resident_detail::ValidateConfig;
using gpu_resident_detail::RunResidentWithValueType;
using gpu_resident_detail::MetadataPageRows;
using gpu_resident_detail::DevicePointer;
using gpu_resident_detail::DeviceRow;
using gpu_resident_detail::ResidentRowData;
using gpu_resident_detail::MetadataPage;
using gpu_resident_detail::EpochState;
using gpu_resident_detail::PriorityStream;
using gpu_resident_detail::Epoch;

// Validates a newly seen row's arrays in place before upload: segment bounds, CID coverage and
// consistency of shared CIDs. The caller has already checked descriptor, shape and capacities.
void ValidateNewRow(const GpuEpochInput &source, const GpuCacheRowData &data)
{
    // Byte offsets: the last vector and VID must lie inside the segment allocation.
    const std::uint64_t vectorBytes = GpuVectorBytes(source.valueType, source.dimension);
    for (const auto &segment : data.segments)
    {
        if (!segment.data || !segment.validRows || segment.postingID < 0 ||
            segment.rowStride < vectorBytes || segment.idsOffset % alignof(SizeType) != 0 ||
            Add(segment.matrixOffset, Add(Multiply(segment.validRows - 1, segment.rowStride),
                                          vectorBytes)) > segment.segmentBytes ||
            Add(segment.idsOffset, Multiply(segment.validRows, sizeof(SizeType))) >
                segment.segmentBytes)
            throw std::invalid_argument("Resident segment bounds are invalid");
    }

    std::unordered_map<SizeType, const GpuResidentCandidate *> canonicalCandidates;

    // Each CID must cover source rows [0, effectiveRows) contiguously.
    for (const auto &candidate : data.candidates)
    {
        if (candidate.postingID < 0 || !candidate.segmentCount ||
            Add(candidate.firstSegment, candidate.segmentCount) > data.segments.size())
            throw std::invalid_argument("Resident candidate directory is invalid");

        std::uint64_t nextRow = 0;

        // Segment order is source order; gaps or overlaps would change coverage.
        for (std::uint32_t edge = 0; edge < candidate.segmentCount; ++edge)
        {
            const auto &segment = data.segments[candidate.firstSegment + edge];
            if (segment.postingID != candidate.postingID || segment.firstSourceRow != nextRow)
                throw std::invalid_argument("Resident CID coverage has a gap or overlap");
            nextRow = Add(nextRow, segment.validRows);
        }

        if (nextRow != candidate.effectiveRows)
            throw std::invalid_argument("Resident CID effective range is incomplete");

        // A CID in several rows must denote one posting (the device deduplicates by CID).
        const auto inserted = canonicalCandidates.emplace(candidate.postingID, &candidate);
        if (!inserted.second)
        {
            const GpuResidentCandidate &prior = *inserted.first->second;
            if (prior.effectiveRows != candidate.effectiveRows ||
                prior.segmentCount != candidate.segmentCount)
                throw std::invalid_argument("Shared resident CID has inconsistent coverage");

            for (std::uint32_t edge = 0; edge < candidate.segmentCount; ++edge)
            {
                const auto &left = data.segments[prior.firstSegment + edge];
                const auto &right = data.segments[candidate.firstSegment + edge];
                if (left.data != right.data || left.segmentBytes != right.segmentBytes ||
                    left.matrixOffset != right.matrixOffset || left.idsOffset != right.idsOffset ||
                    left.rowStride != right.rowStride ||
                    left.firstSourceRow != right.firstSourceRow ||
                    left.validRows != right.validRows)
                    throw std::invalid_argument("Shared resident CID has inconsistent segment");
            }
        }
    }
}

// One queued metadata command: copy `bytes` with `kind`, or zero them when `clear` is set.
// `destination` is always GPU memory of the new epoch.
struct MetadataCopy
{
    void *destination = nullptr;
    const void *source = nullptr;
    std::uint64_t bytes = 0;
    cudaMemcpyKind kind = cudaMemcpyHostToDevice;
    bool clear = false;
};

// A host-to-device copy; the host source belongs to the epoch and outlives the command.
MetadataCopy CopyHostToDevice(void *destination, const void *hostSource, std::uint64_t bytes)
{
    return {destination, hostSource, bytes, cudaMemcpyHostToDevice, false};
}

// A copy from an older epoch's page, kept alive by submissionBase until READY.
MetadataCopy CopyDeviceToDevice(void *destination, const void *deviceSource, std::uint64_t bytes)
{
    return {destination, deviceSource, bytes, cudaMemcpyDeviceToDevice, false};
}

// Zeroes `bytes` at `destination` (cudaMemsetAsync; `kind` unused).
MetadataCopy ZeroFill(void *destination, std::uint64_t bytes)
{
    return {destination, nullptr, bytes, cudaMemcpyHostToDevice, true};
}

// Traffic of one epoch's command list, reported to the observation counters at READY.
struct MetadataTraffic
{
    std::uint64_t h2d = 0;
    std::uint64_t d2d = 0;
    std::uint64_t updatedRows = 0;
    std::uint64_t reusedPages = 0;
};

// Private epoch builder: Poll() submits the command list in bounded quanta on the metadata stream,
// then records and queries READY. Dropping it early drains or quarantines via the owned epoch.
class PendingEpoch final : public IGpuPendingEpoch
{
  public:
    PendingEpoch(std::shared_ptr<Epoch> owner, std::vector<MetadataCopy> copies,
                 std::unique_ptr<ObservationAttempt> attempt, MetadataTraffic traffic)
        : owner_(std::move(owner)), copies_(std::move(copies)), attempt_(std::move(attempt)),
          traffic_(traffic)
    {
    }

    bool Poll() override
    {
        if (!owner_)
            throw std::logic_error("Pending metadata epoch has already been taken");
        EpochState &epoch = owner_->MutableState();
        if (epoch.readyProven)
            return true;

        Check(cudaSetDevice(epoch.config.device));
        const cudaStream_t stream = epoch.stream->value;

        if (!endpointRecorded_)
        {
            // One Control visit submits at most 32 pieces or 4 MiB; larger copies are split.
            constexpr std::uint64_t quantumBytes = 4ULL * 1024 * 1024;
            constexpr std::size_t quantumCopies = 32;
            std::uint64_t submitted = 0;
            std::size_t pieces = 0;
            while (cursor_ < copies_.size() && pieces < quantumCopies && submitted < quantumBytes)
            {
                const auto &copy = copies_[cursor_];
                const std::uint64_t bytes =
                    std::min(copy.bytes - offset_, quantumBytes - submitted);
                auto *target = static_cast<unsigned char *>(copy.destination) + offset_;

                if (copy.clear)
                    Check(cudaMemsetAsync(target, 0, bytes, stream));
                else
                {
                    const auto *source = static_cast<const unsigned char *>(copy.source) + offset_;
                    Check(cudaMemcpyAsync(target, source, bytes, copy.kind, stream));
                    if (copy.kind == cudaMemcpyHostToDevice)
                        Observe(epoch.config.observation,
                                &ObservationCollector::metadataBytesAttempted, bytes);
                }

                submitted += bytes;
                offset_ += bytes;
                ++pieces;
                if (offset_ == copy.bytes)
                {
                    ++cursor_;
                    offset_ = 0;
                }
            }

            // The next Poll resumes at cursor_/offset_.
            if (cursor_ != copies_.size())
                return false;

            Check(cudaEventRecord(epoch.ready.value, stream));
            endpointRecorded_ = true;
        }

        // An unrecorded event reports success: query only after the endpoint was recorded.
        if (!epoch.ready.Ready())
            return false;
        Finish();
        return true;
    }

    std::shared_ptr<const GpuEpoch> TakeReady() override
    {
        if (!owner_ || !owner_->State().readyProven)
            throw std::logic_error("Pending metadata epoch is not READY or already taken");
        return std::move(owner_);
    }

  private:
    // Once after READY: marks the epoch proven, releases the COW base and command list, reports.
    void Finish()
    {
        EpochState &epoch = owner_->MutableState();
        if (epoch.readyProven)
            return;
        epoch.readyProven = true;

        // No queued command can still borrow them; the epoch keeps only the pages it shares.
        epoch.submissionBase.reset();
        copies_.clear();

        const std::shared_ptr<ObservationCollector> &observation = epoch.config.observation;
        Observe(observation, &ObservationCollector::metadataBytesCompleted, traffic_.h2d);
        Observe(observation, &ObservationCollector::metadataD2DBytes, traffic_.d2d);
        Observe(observation, &ObservationCollector::metadataRowUploads, traffic_.updatedRows);
        Observe(observation, &ObservationCollector::metadataPageReuses, traffic_.reusedPages);
        Observe(observation, &ObservationCollector::metadataDirectoryBytes,
                epoch.hostPageDirectory.size() * sizeof(DevicePointer<const DeviceRow>));
        attempt_->Complete();
        attempt_.reset();

        // DEBUG: once per epoch; the same values are in the metadata* counters.
        SPTAGLIB_LOG(Helper::LogLevel::LL_Debug,
                     "GPU QueryCache metadata READY: cache_rows=%zu changed_rows=%llu "
                     "shared_pages=%llu h2d_bytes=%llu d2d_bytes=%llu metadata_reserved=%llu\n",
                     epoch.input.rows.size(), static_cast<unsigned long long>(traffic_.updatedRows),
                     static_cast<unsigned long long>(traffic_.reusedPages),
                     static_cast<unsigned long long>(traffic_.h2d),
                     static_cast<unsigned long long>(traffic_.d2d),
                     static_cast<unsigned long long>(epoch.deviceBytes));
    }

    // Declared first, destroyed last: its destructor drains or quarantines partial submissions
    // before the epoch's host metadata and COW sources are freed.
    std::shared_ptr<Epoch> owner_;
    std::vector<MetadataCopy> copies_;
    std::unique_ptr<ObservationAttempt> attempt_;

    // Progress: cursor_ = current copy, offset_ = its bytes already queued.
    MetadataTraffic traffic_;
    std::size_t cursor_ = 0;
    std::uint64_t offset_ = 0;
    bool endpointRecorded_ = false;
};

// Builds the epoch's resident posting table and charges its device bytes. Scanning rows and
// candidates in order keeps each posting's first occurrence, so the table is deterministic.
void BuildResidentPostingTable(EpochState &epoch)
{
    const std::chrono::steady_clock::time_point begin = std::chrono::steady_clock::now();
    const std::vector<GpuCacheRow> &rows = epoch.input.rows;

    // Upper bound of distinct postings, counted here to avoid depending on delta accounting.
    std::uint64_t occurrences = 0;
    for (std::size_t cacheRow = 0; cacheRow < rows.size(); ++cacheRow)
    {
        if (rows[cacheRow].active && epoch.residentRows[cacheRow])
            occurrences += epoch.residentRows[cacheRow]->input->candidates.size();
    }

    ResidentPostingTableBuilder table;
    table.Reset(occurrences);
    for (std::size_t cacheRow = 0; cacheRow < rows.size(); ++cacheRow)
    {
        if (!rows[cacheRow].active || !epoch.residentRows[cacheRow])
            continue;

        const std::vector<GpuResidentCandidate> &candidates =
            epoch.residentRows[cacheRow]->input->candidates;
        for (std::size_t index = 0; index < candidates.size(); ++index)
        {
            const auto &candidate = candidates[index];
            table.Add(candidate.postingID, candidate.effectiveRows,
                      static_cast<std::uint32_t>(cacheRow), static_cast<std::uint32_t>(index));
        }
    }

    const std::uint64_t conflicts = table.Conflicts();
    table.Release(epoch.postingEntries, epoch.postingBuckets);

    // Charged like any other epoch metadata.
    const std::uint64_t entryBytes =
        Multiply(epoch.postingEntries.size(), sizeof(GpuResidentPostingEntry));
    const std::uint64_t bucketBytes = Multiply(epoch.postingBuckets.size(), sizeof(std::int32_t));
    const std::uint64_t tableBytes = Add(entryBytes, bucketBytes);
    epoch.deviceBytes = Add(epoch.deviceBytes, tableBytes);
    epoch.ownBytes = Add(epoch.ownBytes, tableBytes);

    // Diagnostics counters (build time is measured even without stage timing).
    const std::shared_ptr<ObservationCollector> &observation = epoch.config.observation;
    Observe(observation, &ObservationCollector::residentPostingTableBuilds);
    Observe(observation, &ObservationCollector::residentPostingTableEntries,
            epoch.postingEntries.size());
    Observe(observation, &ObservationCollector::residentPostingTableBuckets,
            epoch.postingBuckets.size());
    Observe(observation, &ObservationCollector::residentPostingTableConflicts, conflicts);
    const std::chrono::nanoseconds elapsed = std::chrono::steady_clock::now() - begin;
    Observe(observation, &ObservationCollector::residentPostingTableBuildNs,
            static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count()));
}

// Phase 2: checks the producer's cache row delta against the base epoch `old` (may be null).
// Malformed lists throw; on the delta path every unchanged row must equal the base. Returns
// whether the delta path is used.
bool CheckEpochCacheRowDelta(const GpuResidentConfig &config, GpuEpochInput &input,
                             const EpochState *old)
{
    // Reject malformed changed-row lists before trusting the delta.
    std::vector<bool> deltaCacheRows(input.rows.size(), false);
    if (input.hasCacheRowDelta)
    {
        for (const auto cacheRow : input.changedCacheRows)
        {
            if (cacheRow >= input.rows.size() || deltaCacheRows[cacheRow])
                throw std::invalid_argument("Invalid or duplicate changed cache cacheRow");
            deltaCacheRows[cacheRow] = true;
        }
    }

    // The delta path needs identical capacities and a delta based on exactly `old`'s generation;
    // otherwise the full path runs.
    const bool useDelta = input.hasCacheRowDelta && old && !old->input.rowData.empty() &&
                          input.deltaBaseGeneration == old->input.epochGeneration &&
                          input.rows.size() >= old->input.rows.size() &&
                          old->config.maxCacheRows == config.maxCacheRows &&
                          old->config.maxCandidatesPerRow == config.maxCandidatesPerRow &&
                          old->config.maxSeeds == config.maxSeeds &&
                          old->config.maxSegments == config.maxSegments;
    if (useDelta)
    {
        // Cheap identity pass (no traversal or allocation per row): an incomplete delta must not
        // hide a radius, order, count or storage change.
        for (std::size_t cacheRow = 0; cacheRow < input.rows.size(); ++cacheRow)
        {
            if (deltaCacheRows[cacheRow])
                continue;
            if (cacheRow >= old->input.rows.size())
                throw std::invalid_argument("New cache cacheRow missing from delta");

            const auto &before = old->input.rows[cacheRow];
            auto &after = input.rows[cacheRow];
            const std::uint64_t afterOrder = after.order ? after.order : cacheRow + 1;
            after.order = afterOrder; // Same tie order as the full path.
            if (before.generation != after.generation ||
                before.coverageRevision != after.coverageRevision || before.order != afterOrder ||
                before.firstCandidate != after.firstCandidate ||
                before.candidateCount != after.candidateCount ||
                before.baseCandidateCount != after.baseCandidateCount ||
                before.firstSeed != after.firstSeed || before.seedCount != after.seedCount ||
                before.radiusSquared != after.radiusSquared || before.active != after.active ||
                old->input.rowData[cacheRow] != input.rowData[cacheRow])
                throw std::invalid_argument("Changed cache cacheRow missing from delta");
        }

        Observe(config.observation, &ObservationCollector::metadataDeltaEpochs);
        Observe(config.observation, &ObservationCollector::metadataIdentityRowsChecked,
                input.rows.size() - input.changedCacheRows.size());
    }
    else if (input.hasCacheRowDelta)
        Observe(config.observation, &ObservationCollector::metadataDeltaFallbacks);

    return useDelta;
}

// Working state of one epoch build, shared by the phases of BeginGpuQCResidentEpoch; declared
// after the epoch owner so it is destroyed first. Host memory only.
struct EpochBuild
{
    // changed[cache row]: descriptor/arrays must be rewritten. prepareCacheRows: rows to examine.
    std::vector<bool> changed;
    std::vector<std::size_t> prepareCacheRows;

    // newRowData[i]: upload the FP32 representative/norm (owner replaced). uploadStorage[i]:
    // allocate and upload the row-local arrays.
    std::vector<bool> newRowData;
    std::vector<bool> uploadStorage;

    // Rows already prepared in this epoch, so a shared row is uploaded once.
    std::unordered_map<const GpuCacheRowData *, std::shared_ptr<ResidentRowData>> preparedRows;

    // Running totals and active row orders, published by FinishEpochRows.
    std::uint64_t seedCount = 0;
    std::uint64_t segmentCount = 0;
    std::uint64_t candidateCount = 0;
    std::unordered_set<std::uint64_t> orders;

    // Page count, and device bytes of one page's matrix, norms, rows and whole page.
    std::size_t pageCount = 0;
    std::uint64_t matrixBytes = 0;
    std::uint64_t normBytes = 0;
    std::uint64_t rowBytes = 0;
    std::uint64_t pageBytes = 0;

    // pageUpdates[page]: the changed cache rows of that page.
    std::vector<std::vector<std::size_t>> pageUpdates;

    // The command list for PendingEpoch and its counters.
    MetadataTraffic traffic;
    std::vector<MetadataCopy> copies;
};

// FP32 copy and squared norm of one typed representative, computed like ConvertQueries: exact
// integer sum for byte types, FP32 sum in column order for float.
void ConvertRepresentative(VectorValueType valueType, int dimension, const unsigned char *typed,
                           std::vector<float> &values, float &squaredNorm)
{
    values.resize(dimension);

    const auto convertTyped = [&](auto tag) {
        using T = decltype(tag);
        const auto *elements = reinterpret_cast<const T *>(typed);
        if constexpr (std::is_integral<T>::value)
        {
            unsigned int norm = 0;
            for (int column = 0; column < dimension; ++column)
            {
                // Reading through T sign-extends Int8.
                const int value = int(elements[column]);
                values[column] = float(value);
                norm += static_cast<unsigned int>(value * value);
            }

            squaredNorm = float(norm);
        }
        else
        {
            float norm = 0.0f;
            for (int column = 0; column < dimension; ++column)
            {
                values[column] = elements[column];
                norm += elements[column] * elements[column];
            }

            squaredNorm = norm;
        }
    };

    RunResidentWithValueType(valueType, convertTyped);
}

// Phase 4a: lists the rows to prepare, computes page geometry and device bytes; on the delta path
// starts from the base totals minus every replaced row.
void PlanEpochRows(const GpuResidentConfig &config, const EpochState *old, bool useDelta,
                   EpochState &epoch, EpochBuild &build)
{
    const GpuEpochInput &source = epoch.input;

    // The delta cache rows, or every cache row on the full path.
    build.changed.assign(source.rows.size(), false);
    if (useDelta)
        build.prepareCacheRows.assign(source.changedCacheRows.begin(),
                                      source.changedCacheRows.end());
    else
    {
        build.prepareCacheRows.reserve(source.rows.size());
        for (std::size_t cacheRow = 0; cacheRow < source.rows.size(); ++cacheRow)
            build.prepareCacheRows.push_back(cacheRow);
    }

    Observe(config.observation, &ObservationCollector::metadataRowsPrepared,
            build.prepareCacheRows.size());

    build.newRowData.assign(source.rows.size(), false);
    build.uploadStorage.assign(source.rows.size(), false);

    build.seedCount = useDelta ? old->seedCount : 0;
    build.segmentCount = useDelta ? old->segmentCount : 0;
    build.candidateCount = useDelta ? old->candidateCount : 0;
    if (useDelta)
        build.orders = old->orders;

    // Per page: FP32 matrix [256, dimension] + norms [256] + DeviceRow [256], plus one directory
    // pointer.
    build.pageCount = (source.rows.size() + MetadataPageRows - 1) / MetadataPageRows;
    build.matrixBytes = Multiply(MetadataPageRows, Multiply(source.dimension, sizeof(float)));
    build.normBytes = Multiply(MetadataPageRows, sizeof(float));
    build.rowBytes = Multiply(MetadataPageRows, sizeof(DeviceRow));
    build.pageBytes = Add(build.matrixBytes, Add(build.normBytes, build.rowBytes));
    epoch.pageBytes = build.pageBytes;

    // The page directory is owned by this epoch alone (the posting table is added later).
    epoch.ownBytes = Multiply(build.pageCount, sizeof(DevicePointer<const DeviceRow>));
    epoch.deviceBytes = Add(Multiply(build.pageCount, build.pageBytes), epoch.ownBytes);
    if (useDelta)
    {
        // Start from the old total with its page bytes replaced.
        const std::uint64_t oldPageBytes =
            Add(Multiply(old->pages.size(), build.pageBytes),
                Multiply(old->pages.size(), sizeof(DevicePointer<const DeviceRow>)));
        epoch.deviceBytes = Add(epoch.deviceBytes, old->deviceBytes - oldPageBytes);

        // The base's posting table is never shared.
        epoch.deviceBytes -=
            Add(Multiply(old->postingEntries.size(), sizeof(GpuResidentPostingEntry)),
                Multiply(old->postingBuckets.size(), sizeof(std::int32_t)));

        // Remove replaced rows before adding new ones (no transient overflow or order clash).
        for (const auto cacheRow : build.prepareCacheRows)
        {
            if (cacheRow >= old->input.rows.size() || !old->input.rows[cacheRow].active)
                continue;

            const auto &before = *old->residentRows[cacheRow];
            build.seedCount -= before.input->SeedIDs().size();
            build.segmentCount -= before.input->segments.size();
            build.candidateCount -= before.input->candidates.size();
            epoch.deviceBytes -= before.bytes;
            build.orders.erase(old->input.rows[cacheRow].order);
        }
    }
}

// Fills row.seedPositions with each seed's place in the router's head arena. Throws
// std::invalid_argument when the router does not match the epoch or lacks a head.
void ResolveSeedPositions(const GpuResidentConfig &config, const GpuEpochInput &source,
                          ResidentRowData &row)
{
    const std::vector<SizeType> &heads = row.input->SeedHeadIDs();
    if (heads.empty())
        return;

    const std::shared_ptr<IHeadMatrixRouter> &router = config.headRouter;
    if (!router || router->ValueType() != source.valueType ||
        router->Dimension() != source.dimension || router->Device() != config.device)
        throw std::invalid_argument("Epoch seeds need the head router of the epoch's vectors");

    row.seedPositions.resize(heads.size());
    router->HeadArenaPositions(heads.data(), heads.size(), row.seedPositions.data());
}

// Phase 4b: resolves every prepared cache row: inactive rows drop their data; active rows reuse
// the base's row data, share one prepared earlier, or validate and convert a new row.
void ResolveEpochRows(const GpuResidentConfig &config, const EpochState *old, EpochState &epoch,
                      EpochBuild &build)
{
    GpuEpochInput &source = epoch.input;

    // Descriptor-only edits (such as radius) keep their array owner.
    for (const auto i : build.prepareCacheRows)
    {
        build.changed[i] = true; // Dirty even with an identical descriptor.
        auto &descriptor = source.rows[i];

        // Default tie order: row index.
        if (!descriptor.order)
            descriptor.order = i + 1;

        if (!descriptor.active)
        {
            build.changed[i] = !old || i >= old->input.rows.size() || old->input.rows[i].active;
            epoch.residentRows[i].reset();
            epoch.hostRows[i] = {};
            continue;
        }

        if (!build.orders.insert(descriptor.order).second)
            throw std::invalid_argument("Duplicate active cache row order");

        const std::shared_ptr<const GpuCacheRowData> data = source.rowData[i];

        // The seed owner must match the epoch's value type and dimension.
        if (data && data->seeds &&
            !QueryCacheSeedOwnerValid(data->seeds, source.valueType, source.dimension))
            throw std::invalid_argument("Invalid immutable row seeds");

        const std::size_t representativeBytes = GpuVectorBytes(source.valueType, source.dimension);
        if (!data || !descriptor.generation || !descriptor.coverageRevision ||

            // Inner-product radii may be negative.
            !std::isfinite(descriptor.radiusSquared) ||
            data->representative.size() != representativeBytes ||
            descriptor.candidateCount != data->candidates.size() ||
            descriptor.baseCandidateCount > descriptor.candidateCount ||
            descriptor.seedCount != data->SeedIDs().size())
            throw std::invalid_argument("Invalid immutable cache row");

        build.seedCount = Add(build.seedCount, data->SeedIDs().size());
        build.segmentCount = Add(build.segmentCount, data->segments.size());
        build.candidateCount = Add(build.candidateCount, data->candidates.size());
        if (data->candidates.size() > std::size_t(config.maxCandidatesPerRow) ||
            build.seedCount > config.maxSeeds || build.segmentCount > config.maxSegments ||
            build.candidateCount > Multiply(config.maxCacheRows, config.maxCandidatesPerRow))
            throw std::invalid_argument("Epoch metadata exceeds configured capacities");

        // Pointer identity certifies reuse of the base's row or of one prepared in this epoch.
        const ResidentRowData *oldRow =
            (old && i < old->residentRows.size()) ? old->residentRows[i].get() : nullptr;
        const bool reuse = oldRow && oldRow->input == data;
        const auto prepared = build.preparedRows.find(data.get());
        if (reuse)
            epoch.residentRows[i] = old->residentRows[i];
        else if (prepared != build.preparedRows.end())
            epoch.residentRows[i] = prepared->second;
        else
        {
            // New row: validate its arrays (cross-row CID/VID consistency is the producer's).
            ValidateNewRow(source, *data);

            auto row = std::make_shared<ResidentRowData>();
            row->input = std::move(data);

            // Host FP32 representative: the page upload source.
            ConvertRepresentative(source.valueType, source.dimension,
                                  row->input->representative.data(), row->floatRepresentative,
                                  row->squaredNorm);

            ResolveSeedPositions(config, source, *row);

            // Device bytes of the row-local arrays.
            row->bytes = Add(Multiply(row->input->candidates.size(), sizeof(GpuResidentCandidate)),
                             Multiply(row->input->segments.size(), sizeof(GpuResidentSegment)));
            row->bytes =
                Add(row->bytes, Add(Multiply(row->seedPositions.size(), sizeof(std::uint32_t)),
                                    Multiply(row->input->SeedIDs().size(), sizeof(SizeType))));

            // Only new rows count as newly allocated.
            epoch.newDeviceBytes = Add(epoch.newDeviceBytes, row->bytes);
            epoch.residentRows[i] = std::move(row);
            build.uploadStorage[i] = true;
        }

        build.preparedRows.emplace(epoch.residentRows[i]->input.get(), epoch.residentRows[i]);

        // Array replacement, tracked apart from descriptor-only changes.
        build.newRowData[i] = oldRow != epoch.residentRows[i].get();
        epoch.deviceBytes = Add(epoch.deviceBytes, epoch.residentRows[i]->bytes);
        if (reuse)
        {
            // `reuse` implies i < old->input.rows.size().
            const auto &before = old->input.rows[i];
            build.changed[i] = before.generation != descriptor.generation ||
                               before.coverageRevision != descriptor.coverageRevision ||
                               before.baseCandidateCount != descriptor.baseCandidateCount ||
                               before.order != descriptor.order ||
                               before.active != descriptor.active ||
                               before.radiusSquared != descriptor.radiusSquared;
        }
    }
}

// True when page `index` is shared with the base epoch (it exists there and none of its rows
// changed); needs build.pageUpdates.
bool SharesBasePage(const EpochState *old, const EpochBuild &build, std::size_t index)
{
    return old && index < old->pages.size() && old->pages[index] && build.pageUpdates[index].empty();
}

// Phase 4c: posting table, totals, changed rows per page, and the metadata budget check. No
// allocation has been made yet, so a refusal leaves the device and current epoch unchanged.
void FinishEpochRows(const GpuResidentConfig &config, const EpochState *old, EpochState &epoch,
                     EpochBuild &build)
{
    // Built after all row data is final and charged before the budget check.
    if (config.residentPostingTable)
        BuildResidentPostingTable(epoch);

    epoch.seedCount = build.seedCount;
    epoch.segmentCount = build.segmentCount;
    epoch.candidateCount = build.candidateCount;
    epoch.orders = std::move(build.orders);

    // A dirty page is cloned once however many of its rows changed.
    build.pageUpdates.resize(build.pageCount);
    for (const auto cacheRow : build.prepareCacheRows)
    {
        if (build.changed[cacheRow])
            build.pageUpdates[cacheRow / MetadataPageRows].push_back(cacheRow);
    }

    // The budget bounds only newly allocated bytes (new rows, unshared pages, own arrays); shared
    // bytes are already counted by the residency manager.
    for (std::size_t index = 0; index < build.pageCount; ++index)
    {
        if (!SharesBasePage(old, build, index))
            epoch.newDeviceBytes = Add(epoch.newDeviceBytes, build.pageBytes);
    }

    epoch.newDeviceBytes = Add(epoch.newDeviceBytes, epoch.ownBytes);
    if (epoch.newDeviceBytes > config.deviceBudgetBytes)
        throw std::invalid_argument("Epoch metadata device budget exceeded");
}

// Phase 5b: shares or copy-on-writes every page and queues the changed in-page rows. `upload`
// records one host-to-device copy.
template <typename Upload>
void BuildEpochPageCommands(const EpochState *old, EpochState &epoch, EpochBuild &build,
                            const Upload &upload)
{
    const GpuEpochInput &source = epoch.input;

    // Never writes into live pages.
    epoch.pages.resize(build.pageCount);
    epoch.hostPageDirectory.resize(build.pageCount);
    for (std::size_t index = 0; index < build.pageCount; ++index)
    {
        const std::size_t first = index * MetadataPageRows;
        const auto oldPage = old && index < old->pages.size() ? old->pages[index] : nullptr;
        if (SharesBasePage(old, build, index))
        {
            epoch.pages[index] = oldPage;
            ++build.traffic.reusedPages;
        }
        else
        {
            auto page = std::make_shared<MetadataPage>();
            epoch.pages[index] = page; // Owned before the first enqueue.

            page->deviceRepresentatives.Allocate(std::size_t(MetadataPageRows) * source.dimension);
            page->deviceNorms.Allocate(MetadataPageRows);
            page->deviceRows.Allocate(MetadataPageRows);
            
            // A new page starts as a GPU copy of its old version, or zeroed without one.
            const auto startPage = [&](void *target, const void *prior, std::uint64_t bytes) {
                if (prior)
                {
                    build.copies.push_back(CopyDeviceToDevice(target, prior, bytes));
                    build.traffic.d2d = Add(build.traffic.d2d, bytes);
                }
                else
                    build.copies.push_back(ZeroFill(target, bytes));
            };

            startPage(page->deviceRepresentatives.data,
                      oldPage ? oldPage->deviceRepresentatives.data : nullptr, build.matrixBytes);
            startPage(page->deviceNorms.data, oldPage ? oldPage->deviceNorms.data : nullptr,
                      build.normBytes);
            startPage(page->deviceRows.data, oldPage ? oldPage->deviceRows.data : nullptr,
                      build.rowBytes);
            
            // Overwrite only changed rows: always the descriptor, plus representative and norm
            // when the row data was replaced.
            for (const auto i : build.pageUpdates[index])
            {
                const std::uint64_t offset = i - first;
                upload(page->deviceRows.data + offset, &epoch.hostRows[i], sizeof(DeviceRow));
                
                ++build.traffic.updatedRows;
                if (epoch.residentRows[i])
                {
                    if (!oldPage || build.newRowData[i])
                    {
                        const auto &row = *epoch.residentRows[i];
                        upload(page->deviceRepresentatives.data + offset * source.dimension,
                               row.floatRepresentative.data(), source.dimension * sizeof(float));
                        upload(page->deviceNorms.data + offset, &row.squaredNorm, sizeof(float));
                    }
                }
                else
                {
                    // Inactive row: clear its stale bytes in the new page only.
                    build.copies.push_back(
                        ZeroFill(page->deviceRepresentatives.data + offset * source.dimension,
                                 source.dimension * sizeof(float)));
                    build.copies.push_back(
                        ZeroFill(page->deviceNorms.data + offset, sizeof(float)));
                }
            }
        }

        epoch.hostPageDirectory[index] = epoch.pages[index]->deviceRows.data;
    }
}

// Phase 5: builds the command list (row arrays, pages, posting table, page directory last).
void BuildEpochCommands(const EpochState *old, EpochState &epoch, EpochBuild &build)
{
    const GpuEpochInput &source = epoch.input;

    // Nothing is submitted here. `upload` records one H2D copy from epoch-owned host memory;
    // empty copies are skipped.
    const auto upload = [&](void *destination, const void *host, std::uint64_t bytes) {
        if (!bytes)
            return;
        build.copies.push_back(CopyHostToDevice(destination, host, bytes));
        build.traffic.h2d = Add(build.traffic.h2d, bytes);
    };
    
    // Upload each new row once, then build the non-owning DeviceRow views.
    for (const auto i : build.prepareCacheRows)
    {
        if (!epoch.residentRows[i])
            continue;

        auto &row = *epoch.residentRows[i];
        if (build.uploadStorage[i])
        {
            row.deviceCandidates.Allocate(row.input->candidates.size());
            row.deviceSegments.Allocate(row.input->segments.size());
            row.deviceSeedPositions.Allocate(row.seedPositions.size());
            row.deviceSeedIDs.Allocate(row.input->SeedIDs().size());

            upload(row.deviceCandidates.data, row.input->candidates.data(),
                   row.input->candidates.size() * sizeof(GpuResidentCandidate));
            upload(row.deviceSegments.data, row.input->segments.data(),
                   row.input->segments.size() * sizeof(GpuResidentSegment));
            upload(row.deviceSeedPositions.data, row.seedPositions.data(),
                   row.seedPositions.size() * sizeof(std::uint32_t));
            upload(row.deviceSeedIDs.data, row.input->SeedIDs().data(),
                   row.input->SeedIDs().size() * sizeof(SizeType));
        }

        auto &view = epoch.hostRows[i];
        view.descriptor = source.rows[i];
        view.descriptor.firstCandidate = view.descriptor.firstSeed = 0;
        view.candidates = row.deviceCandidates.data;
        view.segments = row.deviceSegments.data;
        view.seedPositions = row.deviceSeedPositions.data;
        view.seedIDs = row.deviceSeedIDs.data;
    }

    BuildEpochPageCommands(old, epoch, build, upload);

    // The resident posting table (READY covers these copies too).
    if (!epoch.postingEntries.empty())
    {
        epoch.devicePostingEntries.Allocate(epoch.postingEntries.size());
        epoch.devicePostingBuckets.Allocate(epoch.postingBuckets.size());
        upload(epoch.devicePostingEntries.data, epoch.postingEntries.data(),
               epoch.postingEntries.size() * sizeof(GpuResidentPostingEntry));
        upload(epoch.devicePostingBuckets.data, epoch.postingBuckets.data(),
               epoch.postingBuckets.size() * sizeof(std::int32_t));
    }

    // The page directory last.
    epoch.devicePageDirectory.Allocate(build.pageCount);
    upload(epoch.devicePageDirectory.data, epoch.hostPageDirectory.data(),
           build.pageCount * sizeof(DevicePointer<const DeviceRow>));
}

} // namespace

// Builds epoch metadata incrementally, sharing unchanged rows/pages of the previous epoch.
// Returns a private builder whose epoch is available only after Poll() reports READY.
std::unique_ptr<IGpuPendingEpoch> BeginGpuQCResidentEpoch(const GpuResidentConfig &config,
                                                          GpuEpochInput input,
                                                          std::shared_ptr<const GpuEpoch> previous)
{
    // Phase 1: attempt record, config and input checks. The observation collector is required
    // and checked first (the attempt counts into it).
    if (!config.observation)
        throw std::invalid_argument("GPU QueryCache epoch: observation collector required");

    auto attempt = std::make_unique<ObservationAttempt>(
        config.observation, &ObservationCollector::metadataUploadAttempts,
        &ObservationCollector::metadataUploadCompleted,
        &ObservationCollector::metadataUploadFailed);

    ValidateConfig(config, false);

    // The producer has certified cross-row CID/VID consistency; new rows are validated below.
    if (!input.epochGeneration ||
        !MakeGpuNumericContract(input.valueType, input.dimension).supported ||
        input.rows.size() > std::size_t(config.maxCacheRows) ||
        input.rowData.size() != input.rows.size() || !input.persistentSegmentOwner)
        throw std::invalid_argument("Invalid epoch identity/shape/owner");

    const auto prior = std::dynamic_pointer_cast<const Epoch>(previous);
    const EpochState *old = prior ? &prior->State() : nullptr;

    // Reuse only within the same device, dtype and dimension.
    if (old && (old->config.device != config.device || old->input.dimension != input.dimension ||
                old->input.valueType != input.valueType))
        old = nullptr;

    // Phase 2: the producer's cache row delta.
    const bool useDelta = CheckEpochCacheRowDelta(config, input, old);

    // Phase 3: epoch state, quarantine reservation, metadata stream and READY event.
    auto state = std::make_unique<EpochState>();
    state->config = config;
    if (!ReservePostingOwner(config.device, state->reservation))
        throw std::runtime_error("Resident epoch quarantine reservation unavailable");

    state->input = std::move(input);
    auto owner = std::make_shared<Epoch>(std::move(state));
    
    EpochState &epoch = owner->MutableState();
    GpuEpochInput &source = epoch.input;

    Check(cudaSetDevice(config.device));
    epoch.stream = std::make_unique<PriorityStream>(PriorityStream::Priority::Background);
    
    // `prior` keeps `old` alive, so `previous` can be moved.
    epoch.submissionBase = old ? std::move(previous) : nullptr;
    epoch.ready.Initialize();

    // Shallow copies; preparation below visits only the delta rows.
    if (useDelta)
    {
        epoch.residentRows = old->residentRows;
        epoch.hostRows = old->hostRows;
    }

    epoch.residentRows.resize(source.rows.size());
    epoch.hostRows.resize(source.rows.size());

    // Phase 4: prepare the rows (`build` is destroyed before the epoch owner).
    EpochBuild build;
    PlanEpochRows(config, old, useDelta, epoch, build);
    ResolveEpochRows(config, old, epoch, build);
    FinishEpochRows(config, old, epoch, build);

    // Phase 5: the command list; submission is deferred to Poll().
    BuildEpochCommands(old, epoch, build);

    // Phase 6: coverage view for CPU policy (no segment pins, so it retains no VRAM).
    auto coverage = std::make_shared<GpuCoverage>();
    coverage->epochGeneration = source.epochGeneration;
    coverage->rows = source.rows;
    coverage->rowData = source.rowData;
    epoch.coverage = std::move(coverage);

    return std::make_unique<PendingEpoch>(std::move(owner), std::move(build.copies),
                                          std::move(attempt), build.traffic);
}

} // namespace RVECTOR
} // namespace SPTAG
