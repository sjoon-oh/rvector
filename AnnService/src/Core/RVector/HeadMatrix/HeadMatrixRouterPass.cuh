// Router<T> route pass members: RouteBatch, device route scratch, the stage 1-3 pass and sizing.
// Fragment of HeadMatrixRouter.cu, included only there inside its anonymous namespace after the
// Router<T> class definition; it includes no header itself.
#pragma once

template <typename T>
inline void Router<T>::RouteBatch(const void *queries, std::size_t count,
                                  std::size_t strideElements, int capacity, int probeCount,
                                  BasicResult *output)
{
    if (!queries || !output || count == 0 || capacity < 1 || capacity > config_.maxCapacity ||
        probeCount < 1 || strideElements < std::size_t(config_.dimension))
        throw std::invalid_argument("Head matrix RouteBatch: invalid arguments");

    const std::chrono::steady_clock::time_point started = std::chrono::steady_clock::now();
    const int probe = (std::min)(probeCount, maxProbe_);
    const int dimension = config_.dimension;

    // Rows per pass: bounded by the score matrix and the candidate buffer at this probe count.
    const std::uint64_t stride = RouteStride(probe);
    const std::size_t rowsPerPass = RowsPerPass(probe, stride, capacity);

    ScopedDevice device(config_.device);
    SyncRouteSlotLease lease(*this);
    SyncRouteSlot<T> &slot = *syncRouteSlots_[lease.index];
    const cudaStream_t stream = slot.stream->value;

    const auto *typedQueries = static_cast<const T *>(queries);
    std::uint64_t headsScanned = 0;
    std::uint64_t keptCandidates = 0;

    for (std::size_t first = 0; first < count; first += rowsPerPass)
    {
        const std::size_t rows = (std::min)(rowsPerPass, count - first);

        // Pack the rows densely into pinned staging and copy them to the device.
        for (std::size_t row = 0; row < rows; ++row)
            std::memcpy(slot.hostQueries.data + row * dimension,
                        typedQueries + (first + row) * strideElements,
                        sizeof(T) * std::size_t(dimension));
        Check(cudaMemcpyAsync(slot.typedQueries.data, slot.hostQueries.data,
                              sizeof(T) * rows * dimension, cudaMemcpyHostToDevice, stream),
              "cudaMemcpyAsync queries");

        // Stages 1-3 write result rows from 0; Stage 1 converts the typed rows into the slot's
        // FP32 matrix (no inputMatrix).
        PassInputs inputs;
        inputs.typedQueries = slot.typedQueries.data;
        inputs.convertedMatrix = slot.queryMatrix.data;
        EnqueueStages(slot.blas->value, stream, inputs, slot.pass, slot.pass.results.data, rows,
                      probe, stride, capacity);

        // Copy back, then convert to the native result format.
        Check(cudaMemcpyAsync(slot.hostResults.data, slot.pass.results.data,
                              sizeof(RouteEntry) * rows * capacity, cudaMemcpyDeviceToHost,
                              stream),
              "cudaMemcpyAsync results");
        Check(cudaMemcpyAsync(slot.hostCandidates.data, slot.pass.rowCandidates.data,
                              sizeof(unsigned int) * rows, cudaMemcpyDeviceToHost, stream),
              "cudaMemcpyAsync candidate counts");

        // Per-row keys Stage 3 selected from (kept-candidates counter).
        Check(cudaMemcpyAsync(slot.hostKept.data, slot.pass.rowKept.data,
                              sizeof(unsigned int) * rows, cudaMemcpyDeviceToHost, stream),
              "cudaMemcpyAsync kept counts");
        Check(cudaStreamSynchronize(stream), "cudaStreamSynchronize route");

        // The stream is idle: this pass's copies are complete.
        for (std::size_t row = 0; row < rows; ++row)
        {
            headsScanned += slot.hostCandidates.data[row];
            keptCandidates += slot.hostKept.data[row];

            BasicResult *destination = output + (first + row) * capacity;
            const RouteEntry *source = slot.hostResults.data + row * capacity;
            for (int rank = 0; rank < capacity; ++rank)
            {
                destination[rank].VID = source[rank].headID;
                destination[rank].Dist = source[rank].distance;
            }
        }
    }

    routeBatches_.fetch_add(1, std::memory_order_relaxed);
    routeRows_.fetch_add(count, std::memory_order_relaxed);
    groupsScanned_.fetch_add(std::uint64_t(count) * probe, std::memory_order_relaxed);

    // Candidate keys: every head of every probed group.
    headsScanned_.fetch_add(headsScanned, std::memory_order_relaxed);
    keptCandidates_.fetch_add(keptCandidates, std::memory_order_relaxed);
    routeNs_.fetch_add(std::uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                         std::chrono::steady_clock::now() - started)
                                         .count()),
                       std::memory_order_relaxed);
}

template <typename T>
inline std::unique_ptr<HeadMatrixRouteScratch> Router<T>::CreateRouteScratch(int maxRows,
                                                                             int maxCapacity,
                                                                             std::string &error)
{
    error.clear();
    if (maxRows < 1 || maxCapacity < 1 || maxCapacity > config_.maxCapacity)
        throw std::invalid_argument("Head matrix route scratch: invalid size");

    ScopedDevice device(config_.device);

    // Same pass shape as a sync route slot, plus results for every row of one request.
    auto scratch = std::make_unique<RouteScratch<T>>();
    scratch->device = config_.device;
    scratch->maxRows = maxRows;
    scratch->maxCapacity = maxCapacity;

    const std::uint64_t bytes = RouteScratchBytes(maxRows, maxCapacity);
    std::size_t freeBytes = 0;
    std::size_t totalBytes = 0;
    Check(cudaMemGetInfo(&freeBytes, &totalBytes), "cudaMemGetInfo");
    if (bytes > freeBytes)
    {
        error = "Head matrix route scratch exceeds free device memory";
        return nullptr;
    }

    // Mirrors PassScratchBytes; the cuBLAS handle is rebound to the caller's stream per enqueue.
    scratch->blas = std::make_unique<BlasHandle>(nullptr);
    AllocatePassScratch(scratch->pass, std::size_t(maxRows) * std::size_t(maxCapacity));
    scratch->bytes = bytes;

    // Shared counter: survives the router if a caller breaks the destruction order.
    scratch->charge = scratchBytes_;
    scratchBytes_->fetch_add(bytes);
    return scratch;
}

template <typename T>
inline void Router<T>::EnqueueHeadRoute2(const HeadMatrixDeviceRouteRequest &request,
                                         HeadMatrixRouteScratch &scratch, ::CUstream_st *stream)
{
    // The caller's FP32 rows (queryMatrix) are required: route scratch has no conversion matrix.
    auto *typedScratch = dynamic_cast<RouteScratch<T> *>(&scratch);
    if (!typedScratch || typedScratch->device != config_.device || !request.typedQueries ||
        !request.queryMatrix || request.rows < 1 || request.rows > typedScratch->maxRows ||
        request.capacity < 1 || request.capacity > typedScratch->maxCapacity ||
        request.probeCount < 1)
        throw std::invalid_argument("Head matrix EnqueueHeadRoute2: invalid request");

    ScopedDevice device(config_.device);
    const int probe = (std::min)(request.probeCount, maxProbe_);
    const int dimension = config_.dimension;

    // Rows per pass: the same bound as RouteBatch.
    const std::uint64_t stride = RouteStride(probe);
    const std::size_t rowsPerPass = RowsPerPass(probe, stride, request.capacity);

    const auto *typed = static_cast<const T *>(request.typedQueries);
    CheckBlas(cublasSetStream(typedScratch->blas->value, stream), "cublasSetStream");

    // Passes run back to back on the caller's stream, which orders the stage scratch reuse.
    for (std::size_t first = 0; first < std::size_t(request.rows); first += rowsPerPass)
    {
        const std::size_t rows = (std::min)(rowsPerPass, std::size_t(request.rows) - first);
        const std::size_t offset = first * std::size_t(dimension);

        // This pass's result rows start at entry first * capacity.
        PassInputs inputs;
        inputs.typedQueries = typed + offset;
        inputs.inputMatrix = request.queryMatrix + offset; // the caller's FP32 rows
        inputs.rowMask = request.rowMask ? request.rowMask + first : nullptr;
        RouteEntry *results =
            typedScratch->pass.results.data + first * std::size_t(request.capacity);
        EnqueueStages(typedScratch->blas->value, stream, inputs, typedScratch->pass, results, rows,
                      probe, stride, request.capacity);
    }

    deviceRouteBatches_.fetch_add(1, std::memory_order_relaxed);
    deviceRouteRows_.fetch_add(std::uint64_t(request.rows), std::memory_order_relaxed);
}

// Enqueues Stages 1-3 of one pass of `rows` queries; route results are written from `results`.
template <typename T>
inline void Router<T>::EnqueueStages(cublasHandle_t blas, cudaStream_t stream,
                                     const PassInputs &inputs, const PassScratch &scratch,
                                     RouteEntry *results, std::size_t rows, int probe,
                                     std::uint64_t stride, int capacity)
{
    const int dimension = config_.dimension;

    // Compact group keep: per row, one probe per group and at most `capacity` keys per probe.
    const int probeStride = probe;
    const std::size_t compactStride = std::size_t(probeStride) * std::size_t(capacity);

    // Stage 1: FP32 queries (converted here for RouteBatch), centroid dots, probe groups.
    const float *matrix = inputs.inputMatrix;
    if (!matrix)
    {
        const std::size_t elements = rows * std::size_t(dimension);
        ConvertRowsToFloat<T><<<unsigned((elements + 255) / 256), 256, 0, stream>>>(
            inputs.typedQueries, elements, inputs.convertedMatrix);
        Check(cudaGetLastError(), "ConvertRowsToFloat queries");
        matrix = inputs.convertedMatrix;
    }

    GemmCentroidDots(blas, centroids_.data, int(groups_), matrix, int(rows), dimension,
                     scratch.dots.data);

    SelectProbeGroups<<<unsigned(rows), SelectThreads, 0, stream>>>(
        scratch.dots.data, centroidNorms_.data, int(groups_), probe, groupEntry_.data,
        inputs.rowMask, scratch.probeStart.data, scratch.probeLength.data,
        scratch.probeOffsets.data, scratch.rowCandidates.data, stride, capacity,
        scratch.probeKeptOffsets.data, scratch.rowKept.data);
    Check(cudaGetLastError(), "SelectProbeGroups");

    // Stage 2: exact distances to every head of the chosen groups, one block per (probe, row);
    // each block keeps its group's `capacity` nearest heads in the compact buffer.
    const dim3 scoreGrid(static_cast<unsigned>(probeStride), static_cast<unsigned>(rows), 1u);
    const std::size_t sharedBytes =
        sizeof(typename DistancePolicy<T>::QueryValue) * std::size_t(dimension);

    // Distance and route length pick the instance: up to SmallSelect heads use the small select
    // state, longer routes the large one (same results).
    const bool longRoute = capacity > SmallSelect;
    const auto scoreKernel =
        longRoute ? (dot_ ? ScoreProbeGroups<T, DotDistancePolicy<T>, LargeSelect>
                          : ScoreProbeGroups<T, DistancePolicy<T>, LargeSelect>)
                  : (dot_ ? ScoreProbeGroups<T, DotDistancePolicy<T>, SmallSelect>
                          : ScoreProbeGroups<T, DistancePolicy<T>, SmallSelect>);

    scoreKernel<<<scoreGrid, 128, sharedBytes, stream>>>(
        inputs.typedQueries, dimension, headArena_.data, sourceHeadID_.data,
        scratch.probeStart.data, scratch.probeLength.data, scratch.probeOffsets.data, probeStride,
        inputs.rowMask, scratch.candidates.data, std::size_t(stride), capacity,
        scratch.probeKeptOffsets.data, scratch.compactKeys.data, compactStride);
    Check(cudaGetLastError(), "ScoreProbeGroups");

    // Stage 3: the `capacity` nearest heads per query from the compact buffer (padding only for
    // unrouted rows).
    const auto mergeKernel =
        longRoute ? MergeRouteCandidates<LargeSelect> : MergeRouteCandidates<SmallSelect>;
    mergeKernel<<<unsigned(rows), SelectThreads, 0, stream>>>(
        scratch.compactKeys.data, compactStride, scratch.rowKept.data, capacity, results);
    Check(cudaGetLastError(), "MergeRouteCandidates");
}

// Device bytes of one PassScratch with `resultEntries` results; must mirror AllocatePassScratch
// array by array. Excludes the FP32 query matrix (only sync route slots have one).
template <typename T>
inline std::uint64_t Router<T>::PassScratchBytes(std::uint64_t resultEntries) const
{
    const std::uint64_t rows = std::uint64_t(rowsPerPass_);
    std::uint64_t bytes = rows * std::uint64_t(groups_) * sizeof(float); // dots
    bytes += rows * MaxProbes() * 3 * sizeof(unsigned int);   // probe start, length, offset
    bytes += rows * sizeof(unsigned int);                     // rowCandidates
    bytes += candidateCapacity_ * sizeof(unsigned long long); // candidates
    bytes += resultEntries * sizeof(RouteEntry);              // results

    // Group keep buffers.
    bytes += rows * MaxProbes() * sizeof(unsigned int);     // probeKeptOffsets
    bytes += rows * sizeof(unsigned int);                   // rowKept
    bytes += compactCapacity_ * sizeof(unsigned long long); // compactKeys
    return bytes;
}

// Allocates `scratch` in the order of PassScratchBytes.
template <typename T>
inline void Router<T>::AllocatePassScratch(PassScratch &scratch, std::size_t resultEntries)
{
    const std::size_t rows = std::size_t(rowsPerPass_);
    scratch.dots.Allocate(rows * std::size_t(groups_));
    scratch.probeStart.Allocate(rows * MaxProbes());
    scratch.probeLength.Allocate(rows * MaxProbes());
    scratch.probeOffsets.Allocate(rows * MaxProbes());
    scratch.rowCandidates.Allocate(rows);
    scratch.candidates.Allocate(std::size_t(candidateCapacity_));
    scratch.results.Allocate(resultEntries);
    scratch.probeKeptOffsets.Allocate(rows * MaxProbes());
    scratch.rowKept.Allocate(rows);
    scratch.compactKeys.Allocate(std::size_t(compactCapacity_));
}

// Rows per device pass, bounded by the score matrix, the candidate buffer (`stride` per row) and
// the compact buffer (probe * capacity keys per row); at least 1, as one row always fits.
template <typename T>
inline std::size_t Router<T>::RowsPerPass(int probe, std::uint64_t stride, int capacity) const
{
    const std::uint64_t compactStride = std::uint64_t(probe) * std::uint64_t(capacity);
    std::uint64_t rows = (std::min<std::uint64_t>)(rowsPerPass_, candidateCapacity_ / stride);
    rows = (std::min<std::uint64_t>)(rows, compactCapacity_ / compactStride);
    return std::size_t((std::max<std::uint64_t>)(1, rows));
}

// Device bytes of one sync route slot; must mirror AllocateSyncRouteSlot.
template <typename T>
inline std::uint64_t Router<T>::SyncRouteSlotDeviceBytes(std::uint64_t rowBytes) const
{
    const std::uint64_t rows = std::uint64_t(rowsPerPass_);
    const std::uint64_t matrixBytes = rows * std::uint64_t(config_.dimension) * sizeof(float);
    return rows * rowBytes + matrixBytes +
           PassScratchBytes(rows * std::uint64_t(config_.maxCapacity));
}

template <typename T> inline void Router<T>::AllocateSyncRouteSlot(SyncRouteSlot<T> &slot)
{
    const std::size_t rows = std::size_t(rowsPerPass_);
    const std::size_t dimension = std::size_t(config_.dimension);

    slot.stream = std::make_unique<Stream>(streamPriorities_.highest);
    slot.blas = std::make_unique<BlasHandle>(slot.stream->value);

    slot.typedQueries.Allocate(rows * dimension);
    slot.queryMatrix.Allocate(rows * dimension);
    AllocatePassScratch(slot.pass, rows * std::size_t(config_.maxCapacity));

    slot.hostQueries.Allocate(rows * dimension);
    slot.hostResults.Allocate(rows * std::size_t(config_.maxCapacity));
    slot.hostCandidates.Allocate(rows);
    slot.hostKept.Allocate(rows);
}

// Probes per row at the largest probe count.
template <typename T> inline std::size_t Router<T>::MaxProbes() const
{
    return std::size_t(maxProbe_);
}

// Candidates of one row at `probe` groups: the sum of the p largest groups (exact; groups never
// change), capped by the candidate buffer (Stage 1 cuts the rest).
template <typename T>
inline std::uint64_t Router<T>::RouteStride(int probe) const
{
    const std::uint64_t stride = candidateBound_[probe];
    return (std::max<std::uint64_t>)(1, (std::min<std::uint64_t>)(stride, candidateCapacity_));
}
