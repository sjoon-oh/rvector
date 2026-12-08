// Public interface of Control: the single control thread that owns residency (eviction,
// promotion) and publishes immutable GPU epochs for serving readers.

#pragma once

#include "inc/Core/RVector/Core/Policy/PublishOrder.h"
#include "inc/Core/RVector/Core/Policy/RadiusPolicy.h"

#include "inc/Core/RVector/Core/Promotion/DemandPush.h"
#include "inc/Core/RVector/Core/Residency.h"
#include "inc/Core/RVector/Core/ServiceSides.h"
#include "inc/Core/RVector/Core/Snapshot/SnapshotRestore.h"

#include <array>
#include <functional>
#include <future>
#include <memory>
#include <string>
#include <vector>

namespace SPTAG
{
namespace RVECTOR
{

// Tuning knobs for Control. *Capacity/*Rows are rows or entries, *Bytes are bytes.
// Rows leave serving only by LRU replacement or arena-space eviction; they never age out.
struct ControlConfig
{
    ResidencyConfig residency;

    // Squared-distance radius used when radiusPolicy is Fixed.
    float fixedRadiusSquared = 0;

    // Most rows one GPU transaction adds; a batch never waits to fill.
    // SPANN sets 128 (QueryCachePromotionPublishRows); standalone default 1.
    std::size_t publishRows = 1;

    // Rows per snapshot restore group (one transaction); a group holds up to
    // max(publishRows, snapshotRestoreGroupRows) rows. SPANN sets 1024; standalone default 64.
    std::size_t snapshotRestoreGroupRows = 64;

    // Required shared observation collector; the constructor rejects an empty one.
    std::shared_ptr<ObservationCollector> observation;

    RadiusPolicy radiusPolicy = RadiusPolicy::Fixed;

    // Squared head-vector length by head ID; set only for Cosine and InnerProduct (empty for L2),
    // where the head_min radius needs it. Heads do not change while a runtime lives.
    std::function<double(SizeType)> headSquaredNorm;

    // Demand Push queue bound. demandChannel is required (Demand Push is always on) and shared
    // with the native preparation side.
    std::size_t demandPushQueueCapacity = 256;
    std::shared_ptr<DemandPreparationChannel> demandChannel;

    // Most promotion candidates accepted and not yet settled; zero refuses every candidate.
    std::size_t demandPushCandidateCapacity = 256;

    // Most posting ranges one Demand Push record may carry; SPANN sets ServiceConfig::maxRanges.
    std::size_t maxRouteRanges = 256;

    // Most Demand Push preparation jobs registered at once. Zero means demandPushQueueCapacity +
    // demandPushCandidateCapacity; SPANN also adds promotionPreparedCapacity.
    std::size_t demandPreparedJobLimit = 0;
};

// Counter and gauge snapshot returned by Control::Stats(), written by the control worker.
// *Ns are nanoseconds, *Bytes bytes, *Rows cache rows; counters only grow unless noted.
// Gauges refresh at the end of a control turn, but event counters bump at commit, so a counter
// or Idle() alone does not prove a gauge already reflects the event; wait for the gauge itself
// or use CurrentEpoch()/FreezeAdmission().
struct ControlStats
{
    // One zeroed field per entry of Observation/ControlCounters.def.
#define QUERY_CACHE_CONTROL_COUNTER(field, key, unit, summary, description)                       \
    std::uint64_t field = 0;
#define QUERY_CACHE_CONTROL_FIELD(field, key, unit, summary, description) std::uint64_t field = 0;
#include "inc/Core/RVector/Core/Observation/ControlCounters.def"
#undef QUERY_CACHE_CONTROL_FIELD
#undef QUERY_CACHE_CONTROL_COUNTER

    // Fields that are not plain zeroed counters.
    std::int64_t pendingEligibleNetChange = 0;

    // Indexed by PublishKindSlot (0 removal, 1 replacement).
    std::array<std::uint64_t, publishKindCount> transactionStarts{};
    std::array<std::uint64_t, publishKindCount> transactionKindCommits{};
    std::array<std::uint64_t, 16> transactionRowHistogram{};
};

// The Service's Control side: one control worker owns Residency; serving threads only offer
// promotion candidates or read an immutable published epoch.
class Control : public IControlSide
{
  public:
    // Throws std::invalid_argument unless config.residency has beginOwnedUpload and
    // beginEpochFactory.
    explicit Control(ControlConfig config);
    ~Control();
    Control(const Control &) = delete;
    Control &operator=(const Control &) = delete;

    // Epoch owner for initial grouping; null when none is published.
    std::shared_ptr<const GpuEpoch> CurrentEpoch() noexcept override;

    // Builds the admission view (epoch and revision); a null epoch sends the group to the CPU
    // bypass. `nonce` is a monotonic query tick kept as the live clock; rows do not age by it.
    ControlAdmissionView FreezeAdmission(std::uint64_t nonce) noexcept override;

    // Non-blocking candidate intake from the Service dispatcher. Accepted moves the owners into
    // Control for Demand Push promotion; Busy leaves the candidate with the caller. `nonce` is
    // the query tick of the original miss.
    ControlCandidateAdmission OfferPromotionCandidate(
        std::shared_ptr<const ServiceRowQuery> rowQuery,
        std::shared_ptr<const PostingSearchData> searchData, std::uint64_t nonce) override;

    void StopAdmission() noexcept override;

    // QueryCache snapshot calls, made only while no query is served; restore fills a new, empty
    // cache.

    // Runs on the Control thread: copies every committed row in LRU order (oldest first).
    // Returns false with `reason` while pending work can still change rows; the caller retries.
    bool ExportSnapshotRows(std::vector<ControlSnapshotRow> &rows, std::string &reason);

    // Publishes one group's rows as one transaction; blocks until it ends. Refused while another
    // group or a transaction runs. On false some rows may be resident; roll back with
    // ClearSnapshotRestore.
    bool RestoreSnapshotGroup(SnapshotRestoreGroup group, SnapshotGroupReport &report,
                              std::string &reason);

    // Rollback of a failed restore on the Control thread: removes every row and publishes an
    // empty view. Refused while a restore group runs.
    bool ClearSnapshotRestore(std::string &reason);

    // Stops admission and waits for the drain; false when the drain cannot be proven.
    bool StopAndDrain() noexcept;

    ControlStats Stats() const noexcept;
    std::string Diagnostics() const;

  private:
    // StopAndDrain() that throws when the drain is unproven.
    void Drain() override;

    class Impl;
    std::unique_ptr<Impl> m_impl;
};

} // namespace RVECTOR
} // namespace SPTAG
