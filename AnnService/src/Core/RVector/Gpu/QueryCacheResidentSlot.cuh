// Host state of the resident GPU QueryCache backend: Slot and BackendState. Fragment of
// QueryCacheResident.cu, included only there inside its anonymous namespace, after the kernel
// fragments and before the Backend class.
#pragma once

// One in-flight batch. `compute` runs H2D, lookup GEMM, gate and posting kernels; `copy` runs the
// event-ordered D2H of notice and final results. Busy from Submit until a poll observes
// finalReady; only the dispatcher thread touches it.
struct Slot
{
    std::unique_ptr<PriorityStream> compute;
    std::unique_ptr<PriorityStream> copy;

    // cuBLAS handle bound to `compute`; lookup GEMM only.
    std::unique_ptr<BlasHandle> blas;

    // Query inputs [batch, dimension]: original-dtype bytes, FP32 row-major copy and squared L2
    // norms, sized for the router's dimension.
    DeviceArray<unsigned char> typedQuery;
    DeviceArray<float> queryMatrix;
    DeviceArray<float> queryNorms;

    // dots: GEMM scratch [batch, lookupTile], query-major, reused for every page slice.
    DeviceArray<float> dots;

    // Lookup outputs: decisions [batch], nearSelections [batch, topM] (by distance, then order),
    // candidateIndices [batch, topM * maxCandidatesPerRow] (row * stride + edge).
    DeviceArray<GpuDecision> decisions;
    DeviceArray<GpuNearSelection> nearSelections;
    DeviceArray<int> candidateIndices;

    // Final Top-K, packed [batch, k] with the request's k (allocated for maxK).
    DeviceArray<GpuPostingResult> results;

    // Partition partial Top-K [batch, capacity, maxK]; both only when capacity > 1.
    DeviceArray<GpuPostingResult> partitionResults;
    DeviceArray<GpuResidentWorkPlan> workPlans;

    // Pinned staging for H2D/D2H; stable until finalReady is observed for this slot.
    PinnedArray<unsigned char> hostQuery;
    PinnedArray<GpuDecision> hostDecisions;
    PinnedArray<GpuNearSelection> hostNearSelections;
    PinnedArray<GpuPostingResult> hostResults;

    // gateReady releases the notice copy; noticeReady: notice D2H done; computeDone releases the
    // final copy; finalReady: final D2H done, slot reusable. The rest are stage timing events.
    Event gateReady;
    Event noticeReady;
    Event computeDone;
    Event finalReady;

    Event inputStart;
    Event lookupStart;
    Event postingStart;
    Event postingEnd;
    Event outputEnd;

    // Posting and merge launch geometry chosen at submit time.
    GpuLaunchShape launchShape;
    GpuLaunchShape mergeShape;

    bool noticeDelivered = false;

    // In-flight submission and pins keeping GPU-read data alive until finalReady (`epoch` is the
    // typed view, owning the resident postings). A non-null submission marks the slot busy;
    // released when the completion is consumed. count/k copy the submission's.
    std::shared_ptr<const GpuSubmission> submission;
    std::shared_ptr<const Epoch> epoch;
    int count = 0;
    int k = 0;

    // Device head routing on the `route` stream with router-owned scratch. routeInputReady: mask
    // built (route may start); routeReady: heads and mask on the host. routeStart..routeEnd time
    // the route, split by routeRouterEnd and routePqEnd (rest = miss scoring and copies).
    std::unique_ptr<PriorityStream> route;
    std::unique_ptr<HeadMatrixRouteScratch> routeScratch;
    DeviceArray<unsigned char> deviceRouteMask;
    PinnedArray<unsigned char> hostRouteMask;
    PinnedArray<HeadMatrixRouteEntry> hostRouteHeads;

    Event routeInputReady;
    Event routeReady;
    Event routeStart;
    Event routeRouterEnd;
    Event routePqEnd;
    Event routeEnd;

    // Whether PollRoute returned this submission's route packet.
    bool routeDelivered = false;

    // GPU PQ selection (only with a PQ arena): bump-allocated scratch and per-query records,
    // written on the route stream and read after routeReady.
    DeviceArray<unsigned char> pqScratch;
    DeviceArray<unsigned long long> pqScratchCursor;
    DeviceArray<unsigned char> pqRecords;
    PinnedArray<unsigned char> hostPqRecords;

    // GPU miss scoring (only with a PQ arena): per-query segment CSR, plans, partials (capacity
    // > 1), top-K, status and pinned copies; written on the route stream, read after routeReady.
    // Launch shapes are chosen at submit time.
    DeviceArray<std::uint32_t> missCounts;
    DeviceArray<std::uint32_t> missOffsets;
    DeviceArray<GpuResidentSegment> missSegments;
    DeviceArray<GpuResidentWorkPlan> missPlans;
    DeviceArray<GpuPostingResult> missPartials;
    DeviceArray<GpuPostingResult> missResults;
    DeviceArray<unsigned char> missStatus;
    PinnedArray<GpuPostingResult> hostMissResults;
    PinnedArray<unsigned char> hostMissStatus;

    GpuLaunchShape missLaunchShape;
    GpuLaunchShape missMergeShape;

    // The cuBLAS handle is destroyed first, before the buffers, events and streams below.
    ~Slot()
    {
        blas.reset();
    }

    // Allocates streams, buffers and events; must mirror GpuSlotDeviceBytes / GpuSlotPinnedBytes.
    void Initialize(const GpuResidentConfig &config, const GpuPartitionReservation &partitionPlan)
    {
        // Scratch is per slot; slots never touch each other's buffers.
        compute = std::make_unique<PriorityStream>(PriorityStream::Priority::Serving);
        copy = std::make_unique<PriorityStream>(PriorityStream::Priority::Serving);

        // Pedantic math: reduced precision would invalidate certified distance/radius decisions.
        // Owned before configuration so a failure still destroys it.
        blas = std::make_unique<BlasHandle>();
        blas->Initialize(compute->value);

        // Fixed scratch at maxBatch for the router's query shape.
        const std::size_t batch = std::size_t(config.maxBatch);
        const std::size_t rowBytes = std::size_t(GpuQCQueryRowBytes(config));
        const std::size_t rowValues = std::size_t(GpuQCQueryRowValues(config));

        typedQuery.Allocate(batch * rowBytes);
        results.Allocate(batch * config.maxK);
        hostQuery.Allocate(batch * rowBytes);
        hostResults.Allocate(batch * config.maxK);
        queryMatrix.Allocate(batch * rowValues);
        queryNorms.Allocate(batch);
        dots.Allocate(batch * config.lookupTile);
        decisions.Allocate(batch);
        nearSelections.Allocate(batch * config.topM);
        candidateIndices.Allocate(batch * config.topM * config.maxCandidatesPerRow);
        hostDecisions.Allocate(batch);
        hostNearSelections.Allocate(batch * config.topM);

        if (partitionPlan.capacity > 1)
        {
            // Fixed [maxBatch, capacity, maxK] rows survive changing K.
            partitionResults.Allocate(partitionPlan.topKBytes / sizeof(GpuPostingResult));
            workPlans.Allocate(batch);
        }

        // Untimed dependency events.
        computeDone.Initialize();
        finalReady.Initialize();
        gateReady.Initialize();
        noticeReady.Initialize();

        // Stage timers; the posting interval covers plan, partition search and merge.
        if (config.captureStageTiming)
        {
            inputStart.Initialize(true);
            lookupStart.Initialize(true);
            postingStart.Initialize(true);
            postingEnd.Initialize(true);
            outputEnd.Initialize(true);
        }
    }

    // Adds device routing: route stream, route scratch and staging. Returns false with `error` if
    // the router cannot allocate (backend not created). Must mirror GpuSlotRouteMemory and, with a
    // PQ arena, PqGpuSlotMemory.
    bool InitializeRoute(const GpuResidentConfig &config,
                         const GpuPartitionReservation &partitionPlan,
                         const PqRowSelectionShape &pqShape, std::string &error)
    {
        routeScratch = config.headRouter->CreateRouteScratch(config.maxBatch,
                                                             config.headRouteMaxCapacity, error);
        if (!routeScratch)
            return false;

        const std::size_t batch = std::size_t(config.maxBatch);
        route = std::make_unique<PriorityStream>(PriorityStream::Priority::Serving);
        deviceRouteMask.Allocate(batch);
        hostRouteMask.Allocate(batch);
        hostRouteHeads.Allocate(batch * std::size_t(config.headRouteMaxCapacity));

        routeInputReady.Initialize();
        routeReady.Initialize();

        if (config.captureStageTiming)
        {
            routeStart.Initialize(true);
            routeRouterEnd.Initialize(true);
            routePqEnd.Initialize(true);
            routeEnd.Initialize(true);
        }

        // PQ selection buffers; an allocation failure throws (no CPU selection fallback).
        if (config.pqArena)
        {
            const std::size_t recordBytes = pqShape.RecordBytes();
            pqScratch.Allocate(config.pqScratchBytes);
            pqScratchCursor.Allocate(1);
            pqRecords.Allocate(batch * recordBytes);
            hostPqRecords.Allocate(batch * recordBytes);

            // Miss scoring: two segments per route posting per query; a query that overflows
            // the list gets Overflow and the CPU reads its covered postings.
            const std::size_t capacity = std::size_t(partitionPlan.capacity);
            const std::size_t maxK = std::size_t(config.maxK);

            missCounts.Allocate(batch);
            missOffsets.Allocate(batch + 1);
            missSegments.Allocate(
                PqGpuMissSegmentCapacity(config.maxBatch, config.pqRules.routeLimit));
            missPlans.Allocate(batch);
            if (capacity > 1)
                missPartials.Allocate(batch * capacity * maxK);
            missResults.Allocate(batch * maxK);
            missStatus.Allocate(batch);
            hostMissResults.Allocate(batch * maxK);
            hostMissStatus.Allocate(batch);
        }

        return true;
    }
};

// Backend-wide state. `faulted` latches after any CUDA failure (later calls return
// RuntimeFailure); `dispatcher` is the one thread allowed to call Submit/Poll/Drain.
struct BackendState
{
    PostingQuarantineReservation reservation;
    GpuResidentConfig config;

    // Submit claims a free slot per batch.
    std::vector<std::unique_ptr<Slot>> gpuSlots;

    std::thread::id dispatcher;
    bool faulted = false;

    // Occupancy: partition search (every capacity), merge (capacity > 1 only).
    GpuLaunchDevice partitionDevice;
    GpuLaunchDevice mergeDevice;

    // Occupancy of SearchPostingSegments (miss scoring).
    GpuLaunchDevice postingDevice;

    // Index distance: `dot` = base^2 - x.y for Cosine and InnerProduct, L2 otherwise.
    bool dot = false;
    float dotBaseSquare = 1.0f;

    GpuResidentMemory memory;

    // Fixed at creation, shared by all slots: partition reservation and PQ record shape.
    GpuPartitionReservation partitionReservation;
    PqRowSelectionShape pqShape;

    // Binds the first caller as the only dispatcher thread; any other thread is a logic error.
    void BindDispatcher()
    {
        const std::thread::id current = std::this_thread::get_id();
        if (dispatcher == std::thread::id{})
            dispatcher = current;
        if (dispatcher != current)
            throw std::logic_error("Resident backend belongs to one dispatcher thread");
    }

    // Synchronises every stream of every slot; never throws. On false the caller must keep all
    // owners alive.
    bool Drain() noexcept
    {
        if (cudaSetDevice(config.device) != cudaSuccess)
            return false;

        bool success = true;

        // D2H copies and the route stream can still use buffers after compute ends.
        for (const auto &slot : gpuSlots)
        {
            if (slot->compute && cudaStreamSynchronize(slot->compute->value) != cudaSuccess)
                success = false;
            if (slot->copy && cudaStreamSynchronize(slot->copy->value) != cudaSuccess)
                success = false;
            if (slot->route && cudaStreamSynchronize(slot->route->value) != cudaSuccess)
                success = false;
        }

        // Every teardown path, the destructor included, uses this drain proof.
        return success;
    }
};
