// Resident GPU QueryCache Backend, poll side: notices, routes, finals, drain and stage metrics.
// Fragment of QueryCacheResident.cu: included only there, inside its anonymous namespace, after
// the Backend class definition; includes no header itself.
#pragma once

// Returns the decision/selection sideband once its copy completed, so CPU misses start early.
inline GpuPollStatus Backend::PollNotice(GpuResidentNotice &output, std::string &error)
{
    return PollInternal(error, [&](Slot &slot) {
        if (slot.noticeDelivered || !slot.noticeReady.Ready())
            return false;

        output.token = slot.submission->token;
        output.decisions.assign(slot.hostDecisions.data, slot.hostDecisions.data + slot.count);
        output.nearSelectionStride = state_->config.topM;
        output.nearSelections.assign(slot.hostNearSelections.data,
                                 slot.hostNearSelections.data + std::size_t(slot.count) * state_->config.topM);
        output.coverage = slot.epoch->State().coverage;

        slot.noticeDelivered = true;
        return true;
    });
}

// Route packet once its copy completed; returned once (or as lateRoute on the final).
inline GpuPollStatus Backend::PollRoute(GpuRoutePacket &output, std::string &error)
{
    return PollInternal(error, [&](Slot &slot) {
        if (slot.routeDelivered || !slot.routeReady.Ready())
            return false;
        BuildRoutePacket(slot, output);
        slot.routeDelivered = true;
        return true;
    });
}

// Final D2H completion is the lifetime boundary: only then may the slot release its epoch and
// query pins.
inline GpuPollStatus Backend::Poll(GpuResidentCompletion &output, std::string &error)
{
    return PollInternal(error, [&](Slot &slot) {
        // finalReady proves notice DMA and resident execution complete; a late notice poll never
        // gates the final.
        if (!slot.finalReady.Ready())
            return false;

        output.token = slot.submission->token;
        output.count = slot.count;
        output.k = slot.k;
        output.status = ErrorCode::Success;
        output.decisions.assign(slot.hostDecisions.data, slot.hostDecisions.data + slot.count);
        output.nearSelectionStride = state_->config.topM;
        output.nearSelections.assign(slot.hostNearSelections.data,
                                 slot.hostNearSelections.data + std::size_t(slot.count) * state_->config.topM);
        output.results.assign(slot.hostResults.data, slot.hostResults.data + std::size_t(slot.count) * slot.k);
        output.coverage = slot.epoch->State().coverage;
        output.stages = ReadStages(slot);

        // The final copy waited for the route copy, so an undelivered route is complete.
        if (!slot.routeDelivered)
        {
            auto packet = std::make_shared<GpuRoutePacket>();
            BuildRoutePacket(slot, *packet);
            output.lateRoute = std::move(packet);
        }

        // No device reader is left: release the epoch (old pages and leases may be reclaimed)
        // and the submission, which frees the slot.
        slot.epoch.reset();
        slot.submission.reset();
        return true;
    });
}

inline bool Backend::Drain(std::string &error) noexcept
{
    error.clear();
    if (!state_->Drain())
    {
        error = "Resident GPU drain is unproven; execution owners remain retained";
        return false;
    }

    return true;
}

// Nanoseconds between two completed events; throws on a negative or overflowing value.
inline std::uint64_t Backend::EventNs(const Event &first, const Event &last)
{
    float milliseconds = 0;
    Check(cudaEventElapsedTime(&milliseconds, first.value, last.value));
    const double nanos = double(milliseconds) * 1000000.0;
    if (!std::isfinite(nanos) || nanos < 0 || nanos >= double((std::numeric_limits<std::uint64_t>::max)()))
        throw std::runtime_error("Invalid CUDA stage event duration");
    return static_cast<std::uint64_t>(nanos);
}

// Adds every PQ selection record of `packet` to the observation counters (collector never null).
inline void Backend::ObservePqSelection(const GpuRoutePacket &packet) const
{
    const std::shared_ptr<ObservationCollector> &observation = state_->config.observation;
    const std::size_t recordBytes = packet.pqShape.RecordBytes();
    std::uint64_t selected = 0, skipped = 0, overflow = 0, unknown = 0, candidates = 0, rows = 0;
    for (int query = 0; query < packet.count; ++query)
    {
        PqRowSelectionHeader header;
        std::memcpy(&header, packet.pqRecords.data() + std::size_t(query) * recordBytes, sizeof(header));
        switch (static_cast<PqRowSelectionStatus>(header.status))
        {
        case PqRowSelectionStatus::Selected:
            ++selected;
            skipped += header.skipped;
            candidates += header.candidateRows;
            rows += header.selectedRows;
            break;
        case PqRowSelectionStatus::Overflow:
            ++overflow;
            break;
        case PqRowSelectionStatus::UnknownHead:
            ++unknown;
            break;
        default:
            break;
        }
    }

    Observe(observation, &ObservationCollector::pqGpuSelectQueries, selected);
    Observe(observation, &ObservationCollector::pqGpuSelectSkipped, skipped);
    Observe(observation, &ObservationCollector::pqGpuSelectOverflow, overflow);
    Observe(observation, &ObservationCollector::pqGpuSelectUnknownHeads, unknown);
    Observe(observation, &ObservationCollector::pqGpuSelectCandidateRows, candidates);
    Observe(observation, &ObservationCollector::pqGpuSelectSelectedRows, rows);
    Observe(observation, &ObservationCollector::pqGpuSelectRecordBytes, packet.pqRecords.size());

    // Queries whose covered postings were scored, and segment-list overflows.
    std::uint64_t missScored = 0, missOverflow = 0;
    for (const unsigned char status : packet.missStatus)
    {
        missScored += status == pq_miss_detail::kMissScored ? 1 : 0;
        missOverflow += status == pq_miss_detail::kMissOverflow ? 1 : 0;
    }

    Observe(observation, &ObservationCollector::pqMissQueries, missScored);
    Observe(observation, &ObservationCollector::pqMissOverflow, missOverflow);
}

// Copies a slot's route staging into a packet; the caller observed routeReady (or finalReady).
// Entries become BasicResult (head ID as VID, squared distance as Dist), padding included.
inline void Backend::BuildRoutePacket(const Slot &slot, GpuRoutePacket &packet) const
{
    const int capacity = slot.submission->routeHeads;
    const std::size_t entries = std::size_t(slot.count) * std::size_t(capacity);

    packet.token = slot.submission->token;
    packet.count = slot.count;
    packet.capacity = capacity;
    packet.status = ErrorCode::Success;
    packet.routed.assign(slot.hostRouteMask.data, slot.hostRouteMask.data + slot.count);
    packet.heads.resize(entries);
    for (std::size_t index = 0; index < entries; ++index)
    {
        packet.heads[index].VID = slot.hostRouteHeads.data[index].headID;
        packet.heads[index].Dist = slot.hostRouteHeads.data[index].distance;
    }

    // PQ selection records and miss results were copied before routeReady.
    if (state_->config.pqArena)
    {
        packet.pqShape = state_->pqShape;
        const std::size_t recordBytes = packet.pqShape.RecordBytes();
        const unsigned char *records = slot.hostPqRecords.data;
        packet.pqRecords.assign(records, records + std::size_t(slot.count) * recordBytes);

        packet.missK = slot.k;
        packet.missResults.assign(slot.hostMissResults.data,
                                  slot.hostMissResults.data + std::size_t(slot.count) * std::size_t(slot.k));
        packet.missStatus.assign(slot.hostMissStatus.data, slot.hostMissStatus.data + slot.count);

        ObservePqSelection(packet);
    }

    // Stage timing: route span and its lag after resident scoring (zero if scoring is still busy
    // or the gap is negative).
    if (state_->config.captureStageTiming)
    {
        packet.routeNs = EventNs(slot.routeStart, slot.routeEnd);

        // Three consecutive parts of that span.
        packet.routeRouterNs = EventNs(slot.routeStart, slot.routeRouterEnd);
        packet.routePqSelectNs = EventNs(slot.routeRouterEnd, slot.routePqEnd);
        packet.routeMissScoreNs = EventNs(slot.routePqEnd, slot.routeEnd);

        const cudaError_t scoring = cudaEventQuery(slot.postingEnd.value);
        if (scoring == cudaSuccess)
        {
            float milliseconds = 0;
            Check(cudaEventElapsedTime(&milliseconds, slot.postingEnd.value, slot.routeEnd.value));
            packet.routeAfterComputeNs =
                milliseconds > 0 ? static_cast<std::uint64_t>(double(milliseconds) * 1000000.0) : 0;
        }
        else if (scoring != cudaErrorNotReady)
            Check(scoring);
    }
}

// Metrics of a completed slot: bytes from submitted sizes, timings from completed events.
inline GpuStageMetrics Backend::ReadStages(const Slot &slot) const
{
    // Caller observed finalReady, so reading events adds no synchronization.
    GpuStageMetrics metrics;
    metrics.residentThreads = slot.launchShape.threads;

    // H2D: queries. D2H: decisions, nearSelections and results.
    metrics.h2dBytes = Multiply(slot.count, slot.submission->queries->dimension);
    metrics.d2hBytes = Multiply(slot.count, sizeof(GpuDecision));
    metrics.d2hBytes =
        Add(metrics.d2hBytes, Multiply(Multiply(slot.count, state_->config.topM), sizeof(GpuNearSelection)));
    metrics.d2hBytes = Add(metrics.d2hBytes, Multiply(Multiply(slot.count, slot.k), sizeof(GpuPostingResult)));

    // Device routing: routed-row flags and [count, capacity] routes out.
    metrics.d2hBytes = Add(metrics.d2hBytes, std::uint64_t(slot.count));
    metrics.d2hBytes = Add(metrics.d2hBytes, Multiply(Multiply(slot.count, slot.submission->routeHeads),
                                                      sizeof(HeadMatrixRouteEntry)));

    // Union counters from the completion mirror, for served hits only.
    for (int query = 0; query < slot.count; ++query)
    {
        const GpuDecision &decision = slot.hostDecisions.data[query];
        if (decision.outcome != GpuOutcome::Hit)
            continue;

        // scoredRows includes the selected seeds; check seeds never exceed it.
        if (decision.nearSelectedCount > static_cast<unsigned int>(state_->config.topM))
            throw std::runtime_error("Resident metric selection count exceeds Top-M");
        std::uint64_t seedRows = 0;
        for (unsigned int choice = 0; choice < decision.nearSelectedCount; ++choice)
        {
            const GpuNearSelection &selection =
                slot.hostNearSelections.data[std::size_t(query) * state_->config.topM + choice];
            const auto &row = slot.epoch->Input().rows.at(selection.row);
            seedRows = Add(seedRows, row.seedCount);
        }

        if (seedRows > decision.scoredRows)
            throw std::runtime_error("Resident scored-row metric excludes selected seeds");

        Observe(state_->config.observation, &ObservationCollector::unionHitQueries);
        Observe(state_->config.observation, &ObservationCollector::unionSelectedRows, decision.nearSelectedCount);
        Observe(state_->config.observation, &ObservationCollector::unionCandidateOccurrences,
                decision.candidateOccurrences);
        Observe(state_->config.observation, &ObservationCollector::unionUniqueCandidates,
                decision.uniqueCandidates);
        Observe(state_->config.observation, &ObservationCollector::unionScoredRows, decision.scoredRows);
    }

    // Stage timeline: query upload (inputStart) to the end of the result copy (outputEnd).
    if (state_->config.captureStageTiming)
    {
        metrics.lookupNs = EventNs(slot.lookupStart, slot.postingStart);
        metrics.postingNs = EventNs(slot.postingStart, slot.postingEnd);
        metrics.gpuTimelineNs = EventNs(slot.inputStart, slot.outputEnd);
        metrics.captured = true;
    }

    return metrics;
}

// Free GPU slot, or nullptr when all are in flight; an active duplicate token is rejected.
inline Slot *Backend::FreeGpuSlot(std::uint64_t token)
{
    for (const auto &candidate : state_->gpuSlots)
    {
        if (candidate->submission && candidate->submission->token == token)
            throw std::invalid_argument("Resident request token is already active");
    }

    for (const auto &candidate : state_->gpuSlots)
    {
        if (!candidate->submission)
            return candidate.get();
    }

    return nullptr;
}

// Non-blocking scan of busy slots; `function` returns true when it consumed a completion.
// Any exception latches faulted and drains.
template <typename Function>
inline GpuPollStatus Backend::PollInternal(std::string &error, Function &&function)
{
    error.clear();
    try
    {
        state_->BindDispatcher();
        Check(cudaSetDevice(state_->config.device));
        if (state_->faulted)
            return GpuPollStatus::RuntimeFailure;
        bool pending = false;

        // Completion order need not match submission.
        for (const auto &slot : state_->gpuSlots)
        {
            if (!slot->submission)
                continue;
            pending = true;
            if (function(*slot))
                return GpuPollStatus::Ready;
        }

        return pending ? GpuPollStatus::Pending : GpuPollStatus::Idle;
    }
    catch (const std::exception &failure)
    {
        error = failure.what();
        state_->faulted = true;
        SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "GPU QueryCache resident poll failed: %s\n", error.c_str());
        state_->Drain();
        return GpuPollStatus::RuntimeFailure;
    }
}
