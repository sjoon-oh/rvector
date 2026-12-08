// Service: public Stats() and Diagnostics().
#include "src/Core/RVector/Core/Service/ServiceImpl.h"

namespace SPTAG
{
namespace RVECTOR
{

namespace
{

// Writes the derived (computed or echoed) keys; keep Observation/ServiceDerivedKeys.def in sync.
// The first key opens the line, so it has no leading space.
void WriteDerivedServiceKeys(std::ostream &output, const ServiceStats &stats,
                             const ServiceConfig &config)
{
    // Configuration echo read by tests and measurement tools.
    output << "cpu_workers=" << config.cpuWorkers;
}

} // namespace

// Snapshot of all service counters; loads are independent, so not a consistent cut.
ServiceStats Service::Stats() const noexcept
{
    ServiceStats stats;

    // COUNTER entries load from their atomics with the listed memory order; FIELDs follow below.
#define QUERY_CACHE_SERVICE_COUNTER(field, order, key, unit, summary, description)                \
    stats.field = impl_->field.load(order);
#define QUERY_CACHE_SERVICE_FIELD(field, key, unit, summary, description) // Filled below.
#include "inc/Core/RVector/Core/Observation/ServiceCounters.def"
#undef QUERY_CACHE_SERVICE_FIELD
#undef QUERY_CACHE_SERVICE_COUNTER

    // Promotion/learning figures from the promotion budget.
    const PromotionBudgetStats promotion = impl_->PromotionBudgetSnapshot();
    stats.learningSegmentPeak = promotion.peakSegmentBytes;
    stats.learningSegmentBytes = promotion.segmentBytes;
    stats.promotionAcquiredBackground = promotion.acquiredBackground;
    stats.promotionDeniedContention = promotion.deniedContention;

    stats.promotionWindowUsed = promotion.windowRows;
    stats.promotionWindowPeak = promotion.peakWindowRows;
    stats.promotionCaptureActive = promotion.captureJobs;
    stats.promotionCapturePeak = promotion.peakCaptureJobs;
    stats.promotionBackgroundActive = promotion.backgroundJobs;

    return stats;
}

// One-line key=value diagnostics: derived keys, then one token per field with a key. CPU
// pipeline counters go on their own "cpu_pipeline:" line (Index::GetDiagnostics()).
std::string Service::Diagnostics() const
{
    const ServiceStats stats = Stats();
    std::ostringstream output;
    WriteDerivedServiceKeys(output, stats, impl_->config);

    // One " key=value" token per entry; `if constexpr` drops entries with an empty key (sizeof 1).
#define QUERY_CACHE_SERVICE_WRITE_TOKEN(field, key)                                               \
    if constexpr (sizeof(key) > 1)                                                                \
        output << " " key "=" << stats.field;
#define QUERY_CACHE_SERVICE_COUNTER(field, order, key, unit, summary, description)                \
    QUERY_CACHE_SERVICE_WRITE_TOKEN(field, key)
#define QUERY_CACHE_SERVICE_FIELD(field, key, unit, summary, description)                         \
    QUERY_CACHE_SERVICE_WRITE_TOKEN(field, key)
#include "inc/Core/RVector/Core/Observation/ServiceCounters.def"
#undef QUERY_CACHE_SERVICE_FIELD
#undef QUERY_CACHE_SERVICE_COUNTER
#undef QUERY_CACHE_SERVICE_WRITE_TOKEN

    return output.str();
}

} // namespace RVECTOR
} // namespace SPTAG
