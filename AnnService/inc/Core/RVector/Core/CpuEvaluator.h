// CPU side of the query cache: routes rows with the GPU head router, runs the native SPANN search
// of a miss (demand) and prepares Demand Push postings for promotion.
#pragma once

#include "inc/Core/RVector/Core/Promotion/PostingPreparation.h"
#include "inc/Core/RVector/Core/Promotion/PromotionCapture.h"

#include "inc/Core/RVector/Posting/NativeSearch.h"

#include "inc/Core/RVector/Core/ServiceRoute.h"
#include "inc/Core/RVector/Core/ServiceSides.h"
#include "inc/Core/RVector/Core/Snapshot/SnapshotRestore.h"
#include "inc/Core/VectorIndex.h"

namespace SPTAG::RVECTOR
{

// GPU head router (HeadMatrix/HeadMatrixRouter.h); the evaluator only holds a reference.
class IHeadMatrixRouter;

// One evaluator generation. cpuWorkers is 4, 8 or 16; headCapacity at most 4096.
struct CpuEvaluatorConfig
{
    int cpuWorkers = 4;

    // Head results kept per query.
    int headCapacity = 128;

    // Head results used when selecting postings.
    int searchInternalResultNum = 64;
    float maxDistRatio = 10000;

    // Nearest heads whose postings and seeds a cached row keeps; 0 = whole route.
    // A cut is below searchInternalResultNum (QueryCacheMaxPostingsPerRow).
    int rowHeadLimit = 0;

    // Bytes of one decoded promotion segment (Demand Push preparation).
    std::uint64_t segmentBytes = 65536;

    // Most coverage ranges per posting search (same value as the Service's maxRanges).
    std::size_t maxRanges = 4096;

    // Live head-ID -> original-VID translation (both required; SPFresh splits add heads).
    // liveTranslateCount() bounds valid IDs; liveTranslate(id) is MaxSize for a head without a VID.
    std::function<std::uint64_t(SizeType)> liveTranslate;
    std::function<SizeType()> liveTranslateCount;

    // Native posting search as a stepwise CpuSearchTask (required).
    NativeAsyncContinuation nativeAsyncContinuation;

    // Selective cold read: with a Selected GPU PQ record in the route packet, a demand search reads
    // only the named rows. False, or no usable record: every cold posting is read whole.
    bool gpuColdRows = false;
};

// The Service's CPU side (ICpuSide): one immutable source/head generation with a live head
// translation. Routes rows with its GPU head router; reads and scores with native SPANN.
class CpuEvaluator : public ICpuSide
{
  public:
    // Throws std::runtime_error if head, source, translation and parameters disagree, and
    // std::invalid_argument if `router` is null or `probe` (probed groups) is below 1.
    CpuEvaluator(CpuEvaluatorConfig config, std::shared_ptr<VectorIndex> head,
                           std::shared_ptr<const IPostingSource> source,
                           std::shared_ptr<IHeadMatrixRouter> router, int probe);
    ~CpuEvaluator();

    // One synchronous GPU router call for row `rowIndex`, made by a CPU worker.
    std::shared_ptr<const PostingSearchData> RouteOneRow(const QueryBlock &queries, int rowIndex,
                                                         const SearchSettings &settings) override;

    // One router call for all rows of a batch that skipped the GPU lookup; marks every row.
    std::shared_ptr<const GpuRoutePacket> RouteBatch(const QueryBlock &queries,
                                                     const SearchSettings &settings) override;

    // Heads per route: max(k, searchInternalResultNum); PreparePostingSearch needs exactly this.
    int RouteCapacity(const SearchSettings &settings) const;

    // Prepares row `rowIndex`'s posting search from a GPU router head list (no head search, no SSD
    // read). `heads` (copied once) holds RouteCapacity entries in ascending (distance, head ID)
    // order with VID -1 padding. Throws std::runtime_error on a shape mismatch.
    std::shared_ptr<const PostingSearchData> PreparePostingSearch(const QueryBlock &queries,
                                                                  int rowIndex,
                                                                  const SearchSettings &settings,
                                                                  const BasicResult *heads,
                                                                  int count) override;

    // Stepwise native (demand) evaluation of row `rowIndex`. The caller owns the task, advances it
    // until Done and reads the row's cpuResult; the task borrows the batch.
    std::unique_ptr<CpuSearchTask> BeginEvaluate(service_detail::ServiceBatch &batch,
                                                 int rowIndex) override;

    // Preflight for preparing the wanted postings of a Demand Push ticket.
    PromotionPreflight PreflightPreparePostings(const DemandPreparationTicket &ticket,
                                                std::uint64_t limit) noexcept override;

    // Starts an asynchronous preparation of the ticket's wanted postings into `output`.
    std::unique_ptr<CpuSearchTask> BeginPreparePostings(const DemandPreparationTicket &ticket,
                                                        std::uint64_t limit,
                                                        PostingPreparationResult &output) override;

    // Snapshot restore step 1 (no device work): checks saved rows against this index and plans the
    // restore; a row of another index state is refused (false, `reason`). Per-posting bytes come
    // from the Service preflight, so the plan never reserves less than the Service charges.
    bool PlanSnapshotRestore(const std::vector<ControlSnapshotRow> &rows,
                             SnapshotRestoreLimits limits, std::vector<SnapshotPlanGroup> &groups,
                             std::string &reason) const;

    // Snapshot restore step 2 (per group, before Control publishes it): rows with seed coordinates
    // and read tickets, each checked by the Service preflight against `ticketBytes`.
    bool MakeSnapshotRestoreGroup(const std::vector<ControlSnapshotRow> &rows,
                                  const SnapshotPlanGroup &plan, const SearchSettings &settings,
                                  std::uint64_t ticketBytes, SnapshotRestoreGroup &group,
                                  std::string &reason);

    // Makes later preparations fail.
    void StopIO() override;

    // Counters as space-separated key=value text.
    std::string Diagnostics() const;

  private:
    class Impl;
    std::shared_ptr<Impl> m_impl;

    // GPU head router and probe count; held here, not in Impl, so tasks sharing Impl do not extend
    // the router's life.
    std::shared_ptr<IHeadMatrixRouter> m_router;
    int m_probe = 1;
};

} // namespace SPTAG::RVECTOR
