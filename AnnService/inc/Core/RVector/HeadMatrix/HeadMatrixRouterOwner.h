// Owner of a SPANN index's GPU head matrix router and what lives as long as the index:
//   - the host layout (imported or built by device k-means); survives ResetGpuPosting and is
//     reused while its settings key matches the current head set;
//   - the device router, created lazily at QueryCache start and dropped by ResetGpuPosting;
//   - a sticky fallback reason: after a failed creation later starts fail at once until
//     ResetGpuPosting.
// Lock order: Index::m_gpuPostingInitMutex -> router mutex. Searches load the router with an
// atomic shared_ptr load, without a lock. CUDA-free header.
#pragma once

#include "inc/Core/Common.h"

#include <memory>
#include <mutex>
#include <string>

namespace SPTAG
{
class VectorIndex;

// SPANN index options (inc/Core/SPANN/Options.h).
namespace SPANN
{
class Options;
}

namespace RVECTOR
{
class IHeadMatrixRouter;
struct HeadMatrixLayout;

class HeadMatrixRouterOwner
{
  public:
    // Keeps the `options` reference and rereads the router settings at every call. valueType is
    // the head vectors' element type (the index's T).
    HeadMatrixRouterOwner(const SPANN::Options &options, VectorValueType valueType);

    HeadMatrixRouterOwner(const HeadMatrixRouterOwner &) = delete;
    HeadMatrixRouterOwner &operator=(const HeadMatrixRouterOwner &) = delete;

    // Returns the router, creating layout and router on first use; nullptr when unusable
    // (HeadMatrixFallback() says why). headIndex is required. Takes the router mutex.
    std::shared_ptr<IHeadMatrixRouter> EnsureHeadMatrixRouter(
        const std::shared_ptr<VectorIndex> &headIndex);

    std::string HeadMatrixFallback() const;

    void ResetRouter();

    std::string Diagnostics() const;

  private:
    std::shared_ptr<const HeadMatrixLayout> AcquireHeadMatrixLayout(
        const std::shared_ptr<VectorIndex> &headIndex, std::string &reason);

    const SPANN::Options &m_options;
    const VectorValueType m_valueType;

    mutable std::mutex m_headMatrixInitMutex;
    std::shared_ptr<IHeadMatrixRouter> m_headMatrixRouter;
    std::shared_ptr<const HeadMatrixLayout> m_headMatrixLayout;
    
    std::string m_headMatrixLayoutKey;
    std::string m_headMatrixLayoutSource;
    std::string m_headMatrixFallback;
};

} // namespace RVECTOR
} // namespace SPTAG
