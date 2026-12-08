// Head matrix router layout: head staging, nearest-centroid assignment and the device k-means.
// Fragment of HeadMatrixRouter.cu, included only there inside its anonymous namespace after
// HeadMatrixRouteKernels.cuh; it includes no header itself.
#pragma once

// ---------------------------------------------------------------------------------------------
// Host side: head staging and nearest-centroid assignment
// ---------------------------------------------------------------------------------------------

// Rejects configurations the kernels cannot serve.
void ValidateConfig(const HeadMatrixRouterConfig &config)
{
    if (!HeadMatrixRouterSupports(config.valueType, config.dimension))
        throw std::invalid_argument("Head matrix router: unsupported value type or dimension");
    if (config.distCalcMethod != DistCalcMethod::L2 &&
        config.distCalcMethod != DistCalcMethod::Cosine &&
        config.distCalcMethod != DistCalcMethod::InnerProduct)
        throw std::invalid_argument("Head matrix router: unsupported distance");
    if (config.device < 0 || config.maxCapacity < 1 || config.maxCapacity > LargeSelect ||
        config.maxProbeCount < 1 || config.maxProbeCount > SmallSelect ||
        config.syncRouteSlots < 1 ||
        config.syncRouteSlots > 64 || config.maxRowsPerPass < 1 || config.maxRowsPerPass > 65535 ||
        config.scratchBytesPerRouteSlot == 0)
        throw std::invalid_argument(
            "Head matrix router: invalid capacity, probe, sync route slot or scratch limits");
}

// One thread per element: staged row r (dense [rows, dimension]) goes to arena row positions[r].
template <typename T>
__global__ void ScatterRows(const T *staged, const std::uint32_t *positions, std::size_t rows,
                            int dimension, T *arena)
{
    const std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= rows * std::size_t(dimension))
        return;

    const std::size_t row = index / std::size_t(dimension);
    const std::size_t column = index % std::size_t(dimension);
    arena[std::size_t(positions[row]) * dimension + column] = staged[index];
}

// Copies head rows `ids` to arena rows `positions` through bounded staging buffers (dense chunk
// upload, then ScatterRows).
template <typename T>
void UploadRowsToPositions(const HeadVectorSource &heads, const std::vector<std::uint64_t> &ids,
                           const std::vector<std::uint64_t> &positions, int dimension,
                           cudaStream_t stream, T *arena)
{
    const std::size_t rowBytes = sizeof(T) * std::size_t(dimension);
    const std::size_t chunkRows = (std::max)(std::size_t(1), (std::size_t(64) << 20) / rowBytes);
    
    PinnedArray<unsigned char> staging;
    PinnedArray<std::uint32_t> stagingPositions;
    DeviceArray<T> staged;
    DeviceArray<std::uint32_t> stagedPositions;
    
    staging.Allocate(chunkRows * rowBytes);
    stagingPositions.Allocate(chunkRows);
    staged.Allocate(chunkRows * std::size_t(dimension));
    stagedPositions.Allocate(chunkRows);
    
    for (std::size_t first = 0; first < ids.size(); first += chunkRows)
    {
        const std::size_t rows = (std::min)(chunkRows, ids.size() - first);

        // The previous chunk must finish before the staging buffers are overwritten.
        Check(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
        for (std::size_t row = 0; row < rows; ++row)
        {
            std::memcpy(staging.data + row * rowBytes, heads.row(ids[first + row]), rowBytes);
            stagingPositions.data[row] = std::uint32_t(positions[first + row]);
        }
        
        Check(cudaMemcpyAsync(staged.data, staging.data, rows * rowBytes, cudaMemcpyHostToDevice,
                              stream),
              "cudaMemcpyAsync staged rows");
        Check(cudaMemcpyAsync(stagedPositions.data, stagingPositions.data,
                              rows * sizeof(std::uint32_t), cudaMemcpyHostToDevice, stream),
              "cudaMemcpyAsync staged positions");
        
        const std::size_t elements = rows * std::size_t(dimension);
        ScatterRows<T><<<unsigned((elements + 255) / 256), 256, 0, stream>>>(
            staged.data, stagedPositions.data, rows, dimension, arena);

        Check(cudaGetLastError(), "ScatterRows");
    }

    Check(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
}

// Copies head rows `ids` into a device array [ids.size(), dimension] via bounded pinned staging.
template <typename T>
void UploadRows(const HeadVectorSource &heads, const std::vector<std::uint64_t> &ids, int dimension,
                cudaStream_t stream, T *device)
{
    const std::size_t rowBytes = sizeof(T) * std::size_t(dimension);
    const std::size_t chunkRows = (std::max)(std::size_t(1), (std::size_t(64) << 20) / rowBytes);

    PinnedArray<unsigned char> staging;
    staging.Allocate(chunkRows * rowBytes);

    for (std::size_t first = 0; first < ids.size(); first += chunkRows)
    {
        const std::size_t rows = (std::min)(chunkRows, ids.size() - first);

        // The previous copy must finish before the staging buffer is overwritten.
        Check(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
        for (std::size_t row = 0; row < rows; ++row)
            std::memcpy(staging.data + row * rowBytes, heads.row(ids[first + row]), rowBytes);

        Check(cudaMemcpyAsync(reinterpret_cast<unsigned char *>(device) + first * rowBytes,
                              staging.data, rows * rowBytes, cudaMemcpyHostToDevice, stream),
              "cudaMemcpyAsync rows");
    }

    Check(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
}

// Nearest centroid of each typed device row into `assignment`, in chunks so the [chunk, groups]
// score matrix stays near `scoreBudgetBytes`.
template <typename T>
void AssignNearest(cublasHandle_t blas, cudaStream_t stream, const T *typedRows, std::size_t rows,
                   int dimension, const float *centroids, const float *centroidNorms, int groups,
                   std::int32_t *assignment, std::uint64_t scoreBudgetBytes)
{
    const std::size_t chunkRows = (std::max)(
        std::size_t(32), std::size_t(scoreBudgetBytes / (std::uint64_t(groups) * sizeof(float))));
    const std::size_t effectiveChunk = (std::min)(chunkRows, (std::max)(rows, std::size_t(1)));

    DeviceArray<float> matrix;
    DeviceArray<float> dots;
    matrix.Allocate(effectiveChunk * dimension);
    dots.Allocate(effectiveChunk * std::size_t(groups));

    for (std::size_t first = 0; first < rows; first += effectiveChunk)
    {
        const std::size_t count = (std::min)(effectiveChunk, rows - first);

        // FP32 copy of the chunk, then all (row, group) dot products in one GEMM.
        const std::size_t elements = count * dimension;
        ConvertRowsToFloat<T><<<unsigned((elements + 255) / 256), 256, 0, stream>>>(
            typedRows + first * dimension, elements, matrix.data);
        Check(cudaGetLastError(), "ConvertRowsToFloat");
        GemmCentroidDots(blas, centroids, groups, matrix.data, int(count), dimension, dots.data);

        // One warp per row picks the nearest centroid.
        ArgminRows<<<unsigned((count + 7) / 8), 256, 0, stream>>>(
            dots.data, centroidNorms, int(count), groups, assignment + first);
        Check(cudaGetLastError(), "ArgminRows");
    }

    Check(cudaStreamSynchronize(stream), "cudaStreamSynchronize assign");
}

// |c|^2 of every centroid row, computed on the host in double precision.
std::vector<float> CentroidNorms(const std::vector<float> &centroids, int dimension)
{
    const std::size_t groups = centroids.size() / std::size_t(dimension);
    std::vector<float> norms(groups);
    for (std::size_t group = 0; group < groups; ++group)
    {
        double sum = 0.0;
        for (int column = 0; column < dimension; ++column)
        {
            const double value = centroids[group * dimension + column];
            sum += value * value;
        }

        norms[group] = float(sum);
    }

    return norms;
}

// Score matrix budget of k-means assignment passes.
constexpr std::uint64_t KMeansScoreBudgetBytes = std::uint64_t(1) << 30;

// ---------------------------------------------------------------------------------------------
// Device k-means
// ---------------------------------------------------------------------------------------------

template <typename T>
HeadMatrixLayout BuildLayoutTyped(const HeadMatrixRouterConfig &config,
                                  const HeadVectorSource &heads,
                                  const HeadMatrixKMeansOptions &options,
                                  HeadMatrixBuildReport &report)
{
    const std::chrono::steady_clock::time_point started = std::chrono::steady_clock::now();
    const int dimension = config.dimension;

    // Live heads in ID order; k-means runs on their compact ordinals 0..live-1.
    std::vector<std::uint64_t> liveIDs;
    liveIDs.reserve(heads.count);
    for (std::uint64_t id = 0; id < heads.count; ++id)
    {
        if (heads.live(id))
            liveIDs.push_back(id);
    }

    const std::size_t live = liveIDs.size();
    if (live == 0)
        throw std::invalid_argument("Head matrix layout: no live heads");
    if (live > std::size_t((std::numeric_limits<std::uint32_t>::max)()))
        throw std::invalid_argument("Head matrix layout: too many heads");

    std::uint32_t groups = options.groupCount ? options.groupCount : AutoHeadMatrixGroupCount(live);
    groups = std::uint32_t((std::min<std::uint64_t>)(groups, live));

    ScopedDevice device(config.device);
    Stream stream;
    BlasHandle blas(stream.value);

    // Typed live heads stay on the device for the whole build.
    DeviceArray<T> typed;
    typed.Allocate(live * std::size_t(dimension));
    UploadRows<T>(heads, liveIDs, dimension, stream.value, typed.data);

    // Initial centroids: `groups` distinct live heads by a partial Fisher-Yates shuffle with a
    // seeded mt19937_64 (reproducible).
    std::vector<std::uint32_t> order(live);
    std::iota(order.begin(), order.end(), 0u);
    std::mt19937_64 generator(options.seed);
    for (std::uint32_t index = 0; index < groups; ++index)
    {
        const std::uint64_t span = live - index;
        const std::size_t pick = index + std::size_t(generator() % span);
        std::swap(order[index], order[pick]);
    }

    std::vector<float> centroids(std::size_t(groups) * dimension);
    for (std::uint32_t group = 0; group < groups; ++group)
    {
        const auto *row = static_cast<const T *>(heads.row(liveIDs[order[group]]));
        for (int column = 0; column < dimension; ++column)
            centroids[std::size_t(group) * dimension + column] = float(row[column]);
    }

    DeviceArray<float> deviceCentroids;
    DeviceArray<float> deviceNorms;
    DeviceArray<std::int32_t> assignment;
    DeviceArray<std::int32_t> sortKeys;
    DeviceArray<std::uint32_t> sortedRows;
    DeviceArray<unsigned int> counts;
    DeviceArray<unsigned int> offsets;

    deviceCentroids.Allocate(centroids.size());
    deviceNorms.Allocate(groups);
    assignment.Allocate(live);
    sortKeys.Allocate(live);
    sortedRows.Allocate(live);
    counts.Allocate(groups);
    offsets.Allocate(groups);
    
    Check(cudaMemcpyAsync(deviceCentroids.data, centroids.data(), centroids.size() * sizeof(float),
                          cudaMemcpyHostToDevice, stream.value),
          "cudaMemcpyAsync centroids");

    std::vector<unsigned int> hostCounts(groups);
    std::vector<unsigned int> hostOffsets(groups);

    // Lloyd steps: assign, then move each non-empty centroid to its members' mean; one extra step
    // makes the final centroids the means of the final members.
    for (std::uint32_t step = 0; step <= options.iterations; ++step)
    {
        // Assignment against the current centroids.
        const std::vector<float> norms = CentroidNorms(centroids, dimension);
        Check(cudaMemcpyAsync(deviceNorms.data, norms.data(), norms.size() * sizeof(float),
                              cudaMemcpyHostToDevice, stream.value),
              "cudaMemcpyAsync norms");
        AssignNearest<T>(blas.value, stream.value, typed.data, live, dimension,
                         deviceCentroids.data, deviceNorms.data, int(groups), assignment.data,
                         KMeansScoreBudgetBytes);

        // Group sizes and offsets.
        Check(cudaMemsetAsync(counts.data, 0, counts.Bytes(), stream.value),
              "cudaMemsetAsync counts");
        CountGroups<<<unsigned((live + 255) / 256), 256, 0, stream.value>>>(assignment.data, live,
                                                                            counts.data);
        Check(cudaGetLastError(), "CountGroups");
        Check(cudaMemcpyAsync(hostCounts.data(), counts.data, counts.Bytes(),
                              cudaMemcpyDeviceToHost, stream.value),
              "cudaMemcpyAsync counts");
        Check(cudaStreamSynchronize(stream.value), "cudaStreamSynchronize counts");

        unsigned int running = 0;
        for (std::uint32_t group = 0; group < groups; ++group)
        {
            hostOffsets[group] = running;
            running += hostCounts[group];
        }

        Check(cudaMemcpyAsync(offsets.data, hostOffsets.data(), offsets.Bytes(),
                              cudaMemcpyHostToDevice, stream.value),
              "cudaMemcpyAsync offsets");

        // Members ordered by group, keeping ascending ordinals inside a group (stable sort).
        Check(cudaMemcpyAsync(sortKeys.data, assignment.data, assignment.Bytes(),
                              cudaMemcpyDeviceToDevice, stream.value),
              "cudaMemcpyAsync keys");
        thrust::sequence(thrust::cuda::par.on(stream.value), sortedRows.data,
                         sortedRows.data + live, 0u);
        thrust::stable_sort_by_key(thrust::cuda::par.on(stream.value), sortKeys.data,
                                   sortKeys.data + live, sortedRows.data);

        // New centroids: mean of members; empty groups keep their centroid.
        const unsigned int threads = unsigned((std::min)(256, ((dimension + 31) / 32) * 32));
        SumGroupMembers<T><<<groups, threads, 0, stream.value>>>(typed.data, dimension,
                                                                 sortedRows.data, offsets.data,
                                                                 counts.data, deviceCentroids.data);
        Check(cudaGetLastError(), "SumGroupMembers");

        Check(cudaMemcpyAsync(centroids.data(), deviceCentroids.data, deviceCentroids.Bytes(),
                              cudaMemcpyDeviceToHost, stream.value),
              "cudaMemcpyAsync centroids back");
        Check(cudaStreamSynchronize(stream.value), "cudaStreamSynchronize step");
    }

    // Drop empty groups; non-empty ones are renumbered 0..G'-1 in their original order.
    std::vector<std::int32_t> hostAssignment(live);
    Check(cudaMemcpy(hostAssignment.data(), assignment.data, assignment.Bytes(),
                     cudaMemcpyDeviceToHost),
          "cudaMemcpy assignment");

    std::vector<std::int32_t> renumber(groups, -1);
    std::uint32_t kept = 0;
    for (std::uint32_t group = 0; group < groups; ++group)
    {
        if (hostCounts[group] > 0)
            renumber[group] = std::int32_t(kept++);
    }

    HeadMatrixLayout layout;
    layout.valueType = config.valueType;
    layout.dimension = dimension;
    layout.groupCount = kept;
    layout.headCount = heads.count;
    layout.kmeansIterations = options.iterations;
    layout.kmeansSeed = options.seed;
    layout.identityStride =
        options.identityStride ? options.identityStride : HeadMatrixDefaultIdentityStride;

    layout.centroids.resize(std::size_t(kept) * dimension);
    for (std::uint32_t group = 0; group < groups; ++group)
    {
        if (renumber[group] >= 0)
            std::copy_n(centroids.begin() + std::size_t(group) * dimension, dimension,
                        layout.centroids.begin() + std::size_t(renumber[group]) * dimension);
    }

    layout.headGroup.assign(heads.count, -1);
    for (std::size_t ordinal = 0; ordinal < live; ++ordinal)
        layout.headGroup[liveIDs[ordinal]] = renumber[hostAssignment[ordinal]];

    layout.identityHash = ComputeHeadMatrixIdentityHash(
        layout.headCount, layout.identityStride, sizeof(T) * std::size_t(dimension), heads.row);

    report.liveHeads = live;
    report.headsAfterLayout = 0;
    report.emptyGroupsDropped = groups - kept;
    report.milliseconds =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started)
            .count();
    return layout;
}
