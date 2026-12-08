// Resident GPU QueryCache backend, submission side: Submit and the enqueue helpers of one slot.
// Fragment of QueryCacheResident.cu, included only there inside its anonymous namespace after the
// Backend class; definitions are `inline` and it includes no header itself.
#pragma once

// Validates the submission, claims a free slot, pins epoch and queries in it and enqueues the
// pipeline; Busy when all slots are in flight. Only the dispatcher submits and polls.
inline GpuSubmitStatus Backend::Submit(std::shared_ptr<const GpuSubmission> submission,
                                        std::string &error)
{
    error.clear();
    try
    {
        if (!submission)
            throw std::invalid_argument("Resident submission is missing");

        const QueryBlock *queries = submission->queries.get();
        const int k = submission->k;

        // Phase 1: bind thread and device, validate dtype/shape/K against the pinned epoch.
        state_->BindDispatcher();
        Check(cudaSetDevice(state_->config.device));
        
        auto ownedEpoch = std::dynamic_pointer_cast<const Epoch>(submission->epoch);
        if (state_->faulted)
            return GpuSubmitStatus::RuntimeFailure;
        
            if (!ownedEpoch || !queries || k <= 0 || k > state_->config.maxK || queries->count <= 0 ||
            queries->count > state_->config.maxBatch || queries->dimension != ownedEpoch->Input().dimension ||
            queries->valueType != ownedEpoch->Input().valueType ||
            ownedEpoch->State().config.device != state_->config.device ||

            // Seeds are rows of the epoch's head arena, so this backend must read that arena.
            (ownedEpoch->State().seedCount > 0 &&
             ownedEpoch->State().config.headRouter != state_->config.headRouter) ||
            queries->values.size() !=
                Multiply(queries->count, GpuVectorBytes(queries->valueType, queries->dimension)))
        {
            error = "Resident request dtype/epoch/shape is invalid";
            return GpuSubmitStatus::InvalidInput;
        }

        // Phase 2: device routing needs the router's query shape and a head count that fits.
        const std::shared_ptr<IHeadMatrixRouter> &router = state_->config.headRouter;
        if (router->ValueType() != queries->valueType || router->Dimension() != queries->dimension)
            throw std::invalid_argument("Resident backend cannot route this request on the device");

        if (submission->routeHeads < 1 ||
            submission->routeHeads > state_->config.headRouteMaxCapacity)
            throw std::invalid_argument("Resident route request shape is invalid");

        // Claim a free GPU slot.
        Slot *slot = FreeGpuSlot(submission->token);
        if (!slot)
            return GpuSubmitStatus::Busy;

        // Pin submission, epoch and queries before the first enqueue; holding the submission marks
        // the slot busy.
        slot->noticeDelivered = false;
        slot->epoch = std::move(ownedEpoch);
        slot->submission = std::move(submission);
        slot->count = queries->count;
        slot->k = k;
        slot->routeDelivered = false;

        // Phase 3: hit scoring geometry: queryCount * capacity warps (one per query at capacity 1),
        // plus the merge kernel when capacity > 1.
        const int partitionCapacity = state_->partitionReservation.capacity;
        slot->launchShape =
            PickGpuSplitKernelShape(state_->partitionDevice, slot->submission->queries->dimension, k, slot->count,
                                             partitionCapacity);
        if (partitionCapacity > 1)
            slot->mergeShape = PickGpuKernelShape(state_->mergeDevice, slot->submission->queries->dimension, k,
                                                       slot->count);

        // Geometry of the miss scoring (segment-list kernels, partition launch rule).
        if (state_->config.pqArena)
        {
            slot->missLaunchShape =
                PickGpuSplitKernelShape(state_->postingDevice, slot->submission->queries->dimension, k, slot->count,
                                                 partitionCapacity);
            if (partitionCapacity > 1)
                slot->missMergeShape = PickGpuKernelShape(state_->mergeDevice, slot->submission->queries->dimension, k,
                                                               slot->count);
        }

        // Enqueue the whole GPU chain; no host wait.
        EnqueueGpu(*slot);
        return GpuSubmitStatus::Accepted;
    }
    catch (const std::invalid_argument &failure)
    {
        error = failure.what();
        return GpuSubmitStatus::InvalidInput;
    }
    catch (const std::exception &failure)
    {
        error = failure.what();

        // A non-argument failure (CUDA error) latches the backend as faulted.
        state_->faulted = true;
        SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "GPU QueryCache resident submit failed: %s\n", error.c_str());

        // An unproven drain retains every slot and epoch for shutdown.
        state_->Drain();
        return GpuSubmitStatus::RuntimeFailure;
    }
}

// Scores the covered postings of routed misses on the route stream, after the PQ selection:
// phases 1-3 build the CSR of covered segments, then segment-list scoring writes
// slot.missResults [count, k]. Queries without miss scoring get an empty range (padding rows).
inline void Backend::EnqueueMissScoring(Slot &slot, cudaStream_t stream)
{
    const int count = slot.count;
    const int capacity = state_->partitionReservation.capacity;
    const PqRowSelectionShape &shape = state_->pqShape;
    const GpuResidentPostingTableView table = slot.epoch->ResidentPostings();
    const DeviceRowTable rows{slot.epoch->State().devicePageDirectory.data};
    constexpr int threads = 128;
    const int blocks = (count + threads - 1) / threads;

    // Phases 1-3: counts, offsets with status (one thread), descriptors.
    pq_miss_detail::CountMissSegments<<<blocks, threads, 0, stream>>>(
        count, slot.deviceRouteMask.data, slot.decisions.data, slot.pqRecords.data, shape, table,
        rows, slot.missCounts.data);
    Check(cudaGetLastError());

    pq_miss_detail::ScanMissSegments<<<1, 1, 0, stream>>>(
        count, slot.missCounts.data, static_cast<std::uint32_t>(slot.missSegments.size),
        slot.missOffsets.data, slot.missStatus.data);
    Check(cudaGetLastError());

    pq_miss_detail::FillMissSegments<<<blocks, threads, 0, stream>>>(
        count, slot.pqRecords.data, shape, table, rows, slot.missOffsets.data, slot.missStatus.data,
        slot.missSegments.data);
    Check(cudaGetLastError());

    // Work plan and scoring of the segment lists.
    BuildPostingWorkPlan<<<blocks, threads, 0, stream>>>(
        slot.missSegments.data, slot.missOffsets.data, count, slot.submission->queries->dimension,
        capacity, state_->config.targetWorkPerWarp, slot.missPlans.data);
    Check(cudaGetLastError());

    GpuPostingResult *scoreOutput = capacity > 1 ? slot.missPartials.data : slot.missResults.data;
    const auto scoreMissTyped = [&](auto tag, auto policy) {
        using T = decltype(tag);
        using Policy = decltype(policy);
        SearchPostingSegments<T, Policy>
            <<<slot.missLaunchShape.blocks, slot.missLaunchShape.threads, 0, stream>>>(
                slot.typedQuery.data, slot.submission->queries->dimension, slot.k,
                state_->config.maxK, count, capacity, slot.missSegments.data, slot.missOffsets.data,
                slot.missPlans.data, scoreOutput);
    };

    RunResidentKernel(slot.submission->queries->valueType, state_->dot, scoreMissTyped);
    Check(cudaGetLastError());

    if (capacity > 1)
    {
        MergeResidentPartitions<<<slot.missMergeShape.blocks, slot.missMergeShape.threads, 0, stream>>>(
            count, slot.k, state_->config.maxK, capacity, slot.missPlans.data, slot.missPartials.data,
            slot.missResults.data);
        Check(cudaGetLastError());
    }
}

// Posting scoring of a gated batch. capacity 1: direct mode (one warp per query, no plan, no
// merge). capacity > 1: work plans, partition kernel, merge.
template <typename T, typename Policy>
inline void Backend::EnqueueHitScoring(Slot &slot, DeviceRowTable table, int candidateStride,
                                            int unionCapacity)
{
    const cudaStream_t stream = slot.compute->value;
    const int dimension = slot.submission->queries->dimension;
    const int capacity = state_->partitionReservation.capacity;

    // Seed coordinates come from the router's head arena (Submit checked the epoch's router).
    const T *headArena = static_cast<const T *>(state_->config.headRouter->DeviceHeadArena());

    if (capacity == 1)
    {
        // Capacity 1 has no partition reservation: null plans, results written directly.
        SearchResidentPartitions<T, Policy>
            <<<slot.launchShape.blocks, slot.launchShape.threads, 0, stream>>>(
            slot.typedQuery.data, dimension, slot.k, state_->config.maxK, slot.count, capacity, table,
            headArena, candidateStride, slot.decisions.data, slot.nearSelections.data,
            slot.candidateIndices.data, state_->config.topM, unionCapacity, nullptr,
            slot.results.data);
        Check(cudaGetLastError());
        return;
    }

    // The plan depends only on the Gate decisions, the dimension and the partition limits.
    BuildResidentWorkPlan<<<(slot.count + 127) / 128, 128, 0, stream>>>(
        slot.decisions.data, dimension, slot.count, capacity, state_->config.targetWorkPerWarp,
        slot.workPlans.data);
    Check(cudaGetLastError());

    SearchResidentPartitions<T, Policy>
        <<<slot.launchShape.blocks, slot.launchShape.threads, 0, stream>>>(
        slot.typedQuery.data, dimension, slot.k, state_->config.maxK, slot.count, capacity, table,
        headArena, candidateStride, slot.decisions.data, slot.nearSelections.data,
        slot.candidateIndices.data, state_->config.topM, unionCapacity, slot.workPlans.data,
        slot.partitionResults.data);
    Check(cudaGetLastError());

    MergeResidentPartitions<<<slot.mergeShape.blocks, slot.mergeShape.threads, 0, stream>>>(
        slot.count, slot.k, state_->config.maxK, capacity, slot.workPlans.data, slot.partitionResults.data,
        slot.results.data);
    Check(cudaGetLastError());

    // The caller records postingEnd after the merge, so finalReady covers these kernels.
}

// Route stage of one routed slot, right after Gate and the notice copy.
inline void Backend::EnqueueHeadRoute(Slot &slot, int blocks)
{
    const cudaStream_t computeStream = slot.compute->value;
    const cudaStream_t routeStream = slot.route->value;
    const int batch = slot.count;
    const int capacity = slot.submission->routeHeads;

    // Mask on the compute stream: decisions are final once Gate has run.
    BuildRouteMask<<<blocks, 128, 0, computeStream>>>(slot.decisions.data, batch,
                                                     slot.deviceRouteMask.data);
    Check(cudaGetLastError());
    Check(cudaEventRecord(slot.routeInputReady.value, computeStream));

    // The route stream waits for the mask, then runs router Stages 1-3 on the slot's typed rows
    // and FP32 matrix ([batch, dimension]).
    Check(cudaStreamWaitEvent(routeStream, slot.routeInputReady.value, 0));
    if (state_->config.captureStageTiming)
        Check(cudaEventRecord(slot.routeStart.value, routeStream));
    
    HeadMatrixDeviceRouteRequest request;
    request.typedQueries = slot.typedQuery.data;
    request.queryMatrix = slot.queryMatrix.data;
    request.rowMask = slot.deviceRouteMask.data;
    request.rows = batch;
    request.capacity = capacity;
    request.probeCount = state_->config.headRouteProbeCount;
    state_->config.headRouter->EnqueueHeadRoute2(request, *slot.routeScratch, routeStream);

    if (state_->config.captureStageTiming)
        Check(cudaEventRecord(slot.routeRouterEnd.value, routeStream));

    // PQ row selection right after the router; the slot pins the epoch past routeReady, so the
    // table outlives the kernel.
    const std::shared_ptr<const PqArena> &pqArena = state_->config.pqArena;
    const PqRowSelectionShape &pqShape = state_->pqShape;
    if (pqArena)
    {
        PqRowSelectionLaunch launch;
        launch.count = batch;
        launch.typedQueries = slot.typedQuery.data;
        launch.valueType = slot.submission->queries->valueType;
        launch.dimension = slot.submission->queries->dimension;
        launch.dot = state_->dot;
        launch.heads = slot.routeScratch->DeviceResults();
        launch.headCapacity = capacity;
        launch.rowMask = slot.deviceRouteMask.data;
        launch.residentPostings = slot.epoch->ResidentPostings();
        launch.pq = pqArena->View();
        launch.rules = state_->config.pqRules;
        launch.scratch = slot.pqScratch.data;
        launch.scratchBytes = slot.pqScratch.size;
        launch.scratchCursor = slot.pqScratchCursor.data;
        launch.shape = pqShape;
        launch.records = slot.pqRecords.data;

        EnqueuePqRowSelection(launch, routeStream);
        if (state_->config.captureStageTiming)
            Check(cudaEventRecord(slot.routePqEnd.value, routeStream));

        // Score the covered postings of the misses right behind their selection.
        EnqueueMissScoring(slot, routeStream);
    }
    else if (state_->config.captureStageTiming)
    {
        // No PQ arena: empty PQ span.
        Check(cudaEventRecord(slot.routePqEnd.value, routeStream));
    }

    // Routes and the routed-row flags return on the route stream; routeReady proves both.
    Check(cudaMemcpyAsync(slot.hostRouteHeads.data, slot.routeScratch->DeviceResults(),
                          std::size_t(batch) * std::size_t(capacity) * sizeof(HeadMatrixRouteEntry),
                          cudaMemcpyDeviceToHost, routeStream));
    Check(cudaMemcpyAsync(slot.hostRouteMask.data, slot.deviceRouteMask.data, std::size_t(batch),
                          cudaMemcpyDeviceToHost, routeStream));

    if (pqArena)
    {
        // The selection records ride on the same routeReady proof as the routes.
        Check(cudaMemcpyAsync(slot.hostPqRecords.data, slot.pqRecords.data,
                              std::size_t(batch) * pqShape.RecordBytes(), cudaMemcpyDeviceToHost, routeStream));

        // So do the miss results [batch, k] and their statuses.
        Check(cudaMemcpyAsync(slot.hostMissResults.data, slot.missResults.data,
                              std::size_t(batch) * std::size_t(slot.k) * sizeof(GpuPostingResult),
                              cudaMemcpyDeviceToHost, routeStream));
        Check(cudaMemcpyAsync(slot.hostMissStatus.data, slot.missStatus.data, std::size_t(batch),
                              cudaMemcpyDeviceToHost, routeStream));
    }

    if (state_->config.captureStageTiming)
        Check(cudaEventRecord(slot.routeEnd.value, routeStream));
    Check(cudaEventRecord(slot.routeReady.value, routeStream));
}

inline void Backend::EnqueueGpu(Slot &slot)
{
    const gpu_resident_detail::EpochState &epoch = slot.epoch->State();
    const cudaStream_t computeStream = slot.compute->value;
    const cudaStream_t copyStream = slot.copy->value;
    
    const int dimension = slot.submission->queries->dimension;
    const int batch = slot.count;

    // 128-thread blocks for one-thread-per-query kernels; LookupWarpsPerBlock queries per block
    // for NearestTileWarp (one warp per query).
    const int blocks = (batch + 127) / 128;
    const int warpBlocks = (batch + LookupWarpsPerBlock - 1) / LookupWarpsPerBlock;
    const int topM = state_->config.topM;

    // unionCapacity: CID entries per query; candidateStride: edge stride of candidateIndices.
    const int unionCapacity = topM * state_->config.maxCandidatesPerRow;
    const int candidateStride = state_->config.maxCandidatesPerRow;
    const DeviceRowTable table{epoch.devicePageDirectory.data};

    // Query rows are dimension x element size bytes.
    const std::size_t queryBytes = std::size_t(batch) * GpuVectorBytes(slot.submission->queries->valueType, dimension);

    // Slot-owned pinned staging, stable until final completion.
    std::memcpy(slot.hostQuery.data, slot.submission->queries->values.data(), queryBytes);
    if (state_->config.captureStageTiming)
        Check(cudaEventRecord(slot.inputStart.value, computeStream));
    Check(cudaMemcpyAsync(slot.typedQuery.data, slot.hostQuery.data, queryBytes, cudaMemcpyHostToDevice, computeStream));

    // Stream dependency on the epoch's metadata; the dispatcher does not block.
    Check(cudaStreamWaitEvent(computeStream, epoch.ready.value, 0));
    if (state_->config.captureStageTiming)
        Check(cudaEventRecord(slot.lookupStart.value, computeStream));

    // Phase: convert queries to FP32 + norms and reset decisions/nearSelections.
    const auto convertTyped = [&](auto tag) {
        using T = decltype(tag);
        ConvertQueries<T><<<blocks, 128, 0, computeStream>>>(slot.typedQuery.data, slot.queryMatrix.data,
                                                      slot.queryNorms.data, slot.decisions.data, batch, dimension,
                                                      slot.nearSelections.data, topM);
    };
    
    RunResidentWithValueType(slot.submission->queries->valueType, convertTyped);
    Check(cudaGetLastError());

    // Scan dense page slices, reusing dot scratch; nearSelections accumulate across tiles.
    const float alpha = 1.0f;
    const float beta = 0.0f;

    // Never span page boundaries: only one page's dense FP32 storage is contiguous.
    for (std::size_t first = 0; first < epoch.input.rows.size();)
    {
        const std::size_t offset = first % MetadataPageRows;
        const auto &page = *epoch.pages[first / MetadataPageRows];
        const int count = int(std::min({std::size_t(state_->config.lookupTile), epoch.input.rows.size() - first,
                                         std::size_t(MetadataPageRows) - offset}));

        // Dense row-major representatives and queries are column-major transposes:
        // [count, dimension] * [dimension, batch] yields scratch [batch, count].
        Check(cublasGemmEx(slot.blas->value, CUBLAS_OP_T, CUBLAS_OP_N, count, batch, dimension,
                           &alpha, page.deviceRepresentatives.data + offset * dimension, CUDA_R_32F,
                           dimension, slot.queryMatrix.data, CUDA_R_32F, dimension, &beta,
                           slot.dots.data, CUDA_R_32F, count, CUBLAS_COMPUTE_32F_PEDANTIC,
                           CUBLAS_GEMM_DEFAULT));

        // One warp per query merges this tile into its nearest row and top-M list.
        const auto nearest = state_->dot ? NearestTileWarp<true> : NearestTileWarp<false>;
        nearest<<<warpBlocks, 32 * LookupWarpsPerBlock, 0, computeStream>>>(
            slot.dots.data, slot.queryNorms.data, page.deviceNorms.data, table,
            slot.decisions.data, slot.nearSelections.data, topM, batch, int(first), count,
            state_->dotBaseSquare);
        Check(cudaGetLastError());
        first += count;
    }

    // Phase: Gate builds the CID union of the selected rows and fixes each query's outcome. Union
    // IDs live in shared memory when GateWarpShape fits, else are re-read via the row table.
    const GateLaunchShape gate = GateWarpShape(unionCapacity);
    GateWarp<<<(batch + gate.warpsPerBlock - 1) / gate.warpsPerBlock, 32 * gate.warpsPerBlock, gate.sharedBytes,
               computeStream>>>(table, slot.decisions.data, slot.nearSelections.data, slot.candidateIndices.data, topM,
                         state_->config.minSelectedRows, unionCapacity, candidateStride, batch,
                         state_->config.maxScoredRowsPerQuery, state_->config.maxCoverageRanges,
                         gate.warpsPerBlock, gate.sharedBytes != 0);
    Check(cudaGetLastError());
    Check(cudaEventRecord(slot.gateReady.value, computeStream));
    
    // Copy only decisions/nearSelections while compute immediately proceeds to resident scoring.
    Check(cudaStreamWaitEvent(copyStream, slot.gateReady.value, 0));
    Check(cudaMemcpyAsync(slot.hostDecisions.data, slot.decisions.data,
                          std::size_t(batch) * sizeof(GpuDecision), cudaMemcpyDeviceToHost, copyStream));
    Check(cudaMemcpyAsync(slot.hostNearSelections.data, slot.nearSelections.data,
                          std::size_t(batch) * topM * sizeof(GpuNearSelection), cudaMemcpyDeviceToHost,
                          copyStream));
    Check(cudaEventRecord(slot.noticeReady.value, copyStream));

    // Device routing runs concurrently with resident scoring; both only read typedQuery and
    // queryMatrix, unchanged until release.
    EnqueueHeadRoute(slot, blocks);

    // Resident scoring never waits for host notice consumption.
    if (state_->config.captureStageTiming)
        Check(cudaEventRecord(slot.postingStart.value, computeStream));

    const auto scoreHitsTyped = [&](auto tag, auto policy) {
        EnqueueHitScoring<decltype(tag), decltype(policy)>(slot, table, candidateStride,
                                                                unionCapacity);
    };

    RunResidentKernel(slot.submission->queries->valueType, state_->dot, scoreHitsTyped);
    if (state_->config.captureStageTiming)
        Check(cudaEventRecord(slot.postingEnd.value, computeStream));
    Check(cudaEventRecord(slot.computeDone.value, computeStream));

    // The final copy follows the notice copies and the route copy, so finalReady proves all DMA
    // and route-stream work done before slot reuse.
    Check(cudaStreamWaitEvent(copyStream, slot.computeDone.value, 0));
    Check(cudaStreamWaitEvent(copyStream, slot.routeReady.value, 0));
    Check(cudaMemcpyAsync(slot.hostResults.data, slot.results.data,
                          std::size_t(batch) * slot.k * sizeof(GpuPostingResult), cudaMemcpyDeviceToHost,
                          copyStream));
    if (state_->config.captureStageTiming)
        Check(cudaEventRecord(slot.outputEnd.value, copyStream));
    Check(cudaEventRecord(slot.finalReady.value, copyStream));
}
