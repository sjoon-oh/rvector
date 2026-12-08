// Role interfaces the Service uses: ICpuSide (CpuEvaluator) and IControlSide (Control).
// A separate header so the implementers do not need Service.h.
#pragma once

#include "inc/Core/RVector/Gpu/QueryCacheResident.h"
#include "inc/Core/RVector/Pipeline/CpuSearchPipeline.h"
#include "inc/Core/RVector/Core/Promotion/DemandPush.h"
#include "inc/Core/RVector/Core/Promotion/PostingPreparation.h"
#include "inc/Core/RVector/Core/Promotion/PromotionCapture.h"
#include "inc/Core/RVector/Core/RouteData.h"
#include "inc/Core/RVector/Core/ServiceRoute.h"
#include "inc/Core/RVector/Core/ServiceRowQuery.h"
#include "inc/Core/RVector/Core/TransitionContract.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace SPTAG
{
namespace RVECTOR
{

namespace service_detail
{
// Accepted client batch (Service/ServiceRow.h); BeginEvaluate works on it in place.
struct ServiceBatch;
} // namespace service_detail

// The Runtime hands both sides to the Service, which never re-enters public SPANN search through
// them. Every method is mandatory (no optional methods).

// FreezeAdmission result: published epoch (null = no admission) and its view revision. The final
// revision recheck linearizes admission; a later publication does not revoke an admitted group.
struct ControlAdmissionView
{
    std::shared_ptr<const GpuEpoch> epoch;
    std::uint64_t revision = 0;
};

// CPU side: the native CPU evaluator and the GPU head router.
class ICpuSide
{
  public:
    virtual ~ICpuSide() = default;

    // Routing, on CPU pool workers; all routes come from the one GPU head router. The caller
    // owns `queries` and `settings`.
    // RouteOneRow: one synchronous head search, then posting preparation (rows that got no heads).
    virtual std::shared_ptr<const PostingSearchData> RouteOneRow(
        const QueryBlock &queries, int rowIndex, const SearchSettings &settings) = 0;
    
    virtual std::shared_ptr<const GpuRoutePacket> RouteBatch(const QueryBlock &queries,
                                                             const SearchSettings &settings) = 0;

    // Prepares one row's posting search from `count` already computed heads (no head search).
    virtual std::shared_ptr<const PostingSearchData> PreparePostingSearch(
        const QueryBlock &queries, int rowIndex, const SearchSettings &settings,
        const BasicResult *heads, int count) = 0;

    virtual std::unique_ptr<CpuSearchTask> BeginEvaluate(service_detail::ServiceBatch &batch,
                                                         int rowIndex) = 0;

    // Demand Push preparation of a ticket's wantedPostings: preflight on the dispatcher, the task
    // on a CPU worker. 
    virtual PromotionPreflight PreflightPreparePostings(const DemandPreparationTicket &ticket,
                                                        std::uint64_t byteLimit) = 0;
    virtual std::unique_ptr<CpuSearchTask> BeginPreparePostings(
        const DemandPreparationTicket &ticket, std::uint64_t byteLimit,
        PostingPreparationResult &output) = 0;

    virtual void StopIO() = 0;
};

// Control side, dispatcher thread only. Control's worker owns all residency state; these methods
// read published state or enqueue work and never mutate residency directly.
class IControlSide
{
  public:
    virtual ~IControlSide() = default;

    // Currently published epoch (null if none).
    virtual std::shared_ptr<const GpuEpoch> CurrentEpoch() = 0;
    
    // Freezes the published epoch just before GPU admission of a group (largest nonce `nonce`),
    // already validated; a null epoch sends the group to the CPU bypass.
    virtual ControlAdmissionView FreezeAdmission(std::uint64_t nonce) = 0;

    // Hands a waiting candidate to Control for Demand Push; Busy keeps it queued.
    virtual ControlCandidateAdmission OfferPromotionCandidate(
        std::shared_ptr<const ServiceRowQuery> rowQuery,
        std::shared_ptr<const PostingSearchData> searchData, std::uint64_t nonce) = 0;

    // Called once on the dispatcher; accepted candidates drain before GPU teardown. 
    virtual void StopAdmission() = 0;
    virtual void Drain() = 0;
};

} // namespace RVECTOR
} // namespace SPTAG
