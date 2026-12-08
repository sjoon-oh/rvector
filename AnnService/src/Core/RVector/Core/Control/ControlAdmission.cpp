// Control: the GPU admission view (published epoch a batch may serve from) and its revalidation.
#include "src/Core/RVector/Core/Control/ControlImpl.h"

namespace SPTAG
{
namespace RVECTOR
{

// Admission view for a batch (published epoch and revision); empty when nothing may serve.
ControlAdmissionView Control::Impl::Admission(std::uint64_t nonce) noexcept
{
    ControlAdmissionView result;

    // Track the newest query-epoch tick; refuse service when failed or closed.
    MaxAtomic(latestNonce, nonce);
    if (failed.load(std::memory_order_acquire) || (gate.load(std::memory_order_acquire) & closedBit))
        return result;

    // Nothing serves before the first publication or from a view without active rows.
    const auto current = std::atomic_load_explicit(&published, std::memory_order_acquire);
    if (!current || !current->hasRows)
        return result;

    // shared_ptr copy: no allocation, cannot throw.
    result.epoch = current->epoch;
    result.revision = current->revision;

    // Re-check: a newer view, failure or close may have raced the load.
    if (!ValidateView(result))
        return {};
    return result;
}

// True while `view` still matches the published epoch/revision and Control is serving.
// Called again at GPU ticket admission.
bool Control::Impl::ValidateView(const ControlAdmissionView &view) const noexcept
{
    const auto current = std::atomic_load_explicit(&published, std::memory_order_acquire);
    return view.epoch && current && current->epoch == view.epoch &&
           current->revision == view.revision && !failed.load(std::memory_order_acquire) &&
           !(gate.load(std::memory_order_acquire) & closedBit);
}

} // namespace RVECTOR
} // namespace SPTAG
