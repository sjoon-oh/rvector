// Owner of a SPANN index's GPU head matrix router: layout cache, lazy router creation and the
// head_matrix_* diagnostics.
#include "inc/Core/RVector/HeadMatrix/HeadMatrixRouterOwner.h"

#include "inc/Core/RVector/HeadMatrix/HeadMatrixRouter.h"
#include "inc/Core/SPANN/Options.h"
#include "inc/Core/VectorIndex.h"
#include "inc/Helper/CommonHelper.h"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <sstream>
#include <utility>

namespace SPTAG
{
namespace RVECTOR
{
namespace
{
// Layout file path: absolute paths are used as given, relative ones live under IndexDirectory.
std::string ResolveHeadMatrixLayoutPath(const SPANN::Options &options)
{
    const std::string &file = options.m_headMatrixLayoutFile;
    if (file.empty() || file.front() == '/' || options.m_indexDirectory.empty())
        return file;
    return options.m_indexDirectory + FolderSep + file;
}

// Read-only view of the live BKT head vectors (count at call time, raw bytes, not-deleted test);
// the accessors hold their own head index reference.
HeadVectorSource MakeHeadVectorSource(const std::shared_ptr<VectorIndex> &head)
{
    HeadVectorSource source;
    source.count = std::uint64_t(head->GetNumSamples());
    source.row = [head](std::uint64_t id) { return head->GetSample(SizeType(id)); };
    source.live = [head](std::uint64_t id) { return head->ContainSample(SizeType(id)); };
    return source;
}

// Router settings shared by the layout build and the router; other fields keep defaults.
HeadMatrixRouterConfig BaseHeadMatrixRouterConfig(const SPANN::Options &options,
                                                  VectorValueType valueType, int dimension)
{
    HeadMatrixRouterConfig config;
    config.device = options.m_queryCache.gpuDevice;
    config.valueType = valueType;
    config.dimension = dimension;
    config.distCalcMethod = options.m_distCalcMethod;
    return config;
}
} // namespace

HeadMatrixRouterOwner::HeadMatrixRouterOwner(const SPANN::Options &options,
                                             VectorValueType valueType)
    : m_options(options), m_valueType(valueType)
{
}

std::shared_ptr<const HeadMatrixLayout> HeadMatrixRouterOwner::AcquireHeadMatrixLayout(
    const std::shared_ptr<VectorIndex> &headIndex, std::string &reason)
{
    const HeadVectorSource source = MakeHeadVectorSource(headIndex);
    const VectorValueType valueType = m_valueType;
    const int dimension = headIndex->GetFeatureDim();
    const std::string path = ResolveHeadMatrixLayoutPath(m_options);

    // Settings the layout depends on; a cached layout is reused only for the same settings.
    std::ostringstream keyText;
    keyText << int(valueType) << '/' << dimension << '/' << m_options.m_headMatrixGroupCount << '/'
            << m_options.m_headMatrixKMeansIterations << '/' << m_options.m_headMatrixKMeansSeed
            << '/' << path << '/' << m_options.m_headMatrixLayoutMode;
    const std::string key = keyText.str();

    // Phase 1: the cached layout, if it still describes the current head set.
    if (m_headMatrixLayout && m_headMatrixLayoutKey == key &&
        ValidateHeadMatrixLayout(*m_headMatrixLayout, valueType, dimension, source.count,
                                 source.row) == HeadMatrixLayoutStatus::Ok)
        return m_headMatrixLayout;
    m_headMatrixLayout.reset();

    const std::string mode = m_options.m_headMatrixLayoutMode;
    const bool importOnly = Helper::StrUtils::StrEqualIgnoreCase(mode.c_str(), "import");
    const bool buildOnly = Helper::StrUtils::StrEqualIgnoreCase(mode.c_str(), "build");
    
    if (!importOnly && !buildOnly && !Helper::StrUtils::StrEqualIgnoreCase(mode.c_str(), "auto"))
    {
        reason = "bad_layout_mode";
        return nullptr;
    }

    // Phase 2: import the layout file (modes auto and import).
    if (!buildOnly)
    {
        auto imported = std::make_shared<HeadMatrixLayout>();
        HeadMatrixLayoutStatus status = ReadHeadMatrixLayoutFile(path, *imported);
        if (status == HeadMatrixLayoutStatus::Ok)
            status =
                ValidateHeadMatrixLayout(*imported, valueType, dimension, source.count, source.row);
        if (status == HeadMatrixLayoutStatus::Ok)
        {
            SPTAGLIB_LOG(Helper::LogLevel::LL_Info,
                         "Head matrix layout imported from %s: %u groups over %llu heads\n",
                         path.c_str(), imported->groupCount,
                         static_cast<unsigned long long>(imported->headCount));

            m_headMatrixLayout = std::move(imported);
            m_headMatrixLayoutKey = key;
            m_headMatrixLayoutSource = "import";
            return m_headMatrixLayout;
        }

        if (status != HeadMatrixLayoutStatus::NotFound)
        {
            SPTAGLIB_LOG(Helper::LogLevel::LL_Warning, "Head matrix layout %s rejected: %s\n",
                         path.c_str(), HeadMatrixLayoutStatusName(status));
        }

        if (importOnly)
        {
            reason = std::string("import_") + HeadMatrixLayoutStatusName(status);
            return nullptr;
        }
    }

    // Phase 3: build the layout with k-means on the device (modes auto and build).
    const HeadMatrixRouterConfig config =
        BaseHeadMatrixRouterConfig(m_options, valueType, dimension);
    HeadMatrixKMeansOptions options;
    options.groupCount = std::uint32_t((std::max)(0, m_options.m_headMatrixGroupCount));
    options.iterations = std::uint32_t((std::max)(0, m_options.m_headMatrixKMeansIterations));
    options.seed = m_options.m_headMatrixKMeansSeed;

    HeadMatrixBuildReport report;
    std::shared_ptr<HeadMatrixLayout> built;
    try
    {
        built = std::make_shared<HeadMatrixLayout>(
            BuildHeadMatrixLayoutOnDevice(config, source, options, report));
    }
    catch (const std::exception &error)
    {
        SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Head matrix layout build failed: %s\n",
                     error.what());
        reason = "layout_build_failed";
        return nullptr;
    }

    SPTAGLIB_LOG(
        Helper::LogLevel::LL_Info,
        "Head matrix layout built: %u groups (%u empty dropped) over %llu live heads in %.0f ms\n",
        built->groupCount, report.emptyGroupsDropped,
        static_cast<unsigned long long>(report.liveHeads), report.milliseconds);

    // Optional save; a failed save is logged and the built layout is still used.
    if (m_options.m_headMatrixLayoutSave)
    {
        const HeadMatrixLayoutStatus status = WriteHeadMatrixLayoutFile(path, *built);
        if (status == HeadMatrixLayoutStatus::Ok)
            SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Head matrix layout saved to %s\n",
                         path.c_str());
        else
            SPTAGLIB_LOG(Helper::LogLevel::LL_Warning, "Head matrix layout save to %s failed: %s\n",
                         path.c_str(), HeadMatrixLayoutStatusName(status));
    }

    m_headMatrixLayout = std::move(built);
    m_headMatrixLayoutKey = key;
    m_headMatrixLayoutSource = "build";
    return m_headMatrixLayout;
}

std::shared_ptr<IHeadMatrixRouter> HeadMatrixRouterOwner::EnsureHeadMatrixRouter(
    const std::shared_ptr<VectorIndex> &headIndex)
{
    // Fast path: an existing router.
    std::shared_ptr<IHeadMatrixRouter> router = std::atomic_load(&m_headMatrixRouter);
    if (router)
        return router;

    // Slow path under the mutex: another caller may have created it meanwhile.
    std::lock_guard<std::mutex> lock(m_headMatrixInitMutex);
    router = std::atomic_load(&m_headMatrixRouter);
    if (router)
        return router;

    // A recorded fallback sticks until ResetRouter: no retry per batch.
    if (!m_headMatrixFallback.empty())
        return nullptr;

    // Only value type and dimension are checked here; the caller already refused a missing head
    // index, a PQ index and an unsupported distance.
    const VectorValueType valueType = m_valueType;
    const int dimension = headIndex->GetFeatureDim();

    if (!HeadMatrixRouterSupports(valueType, dimension))
        m_headMatrixFallback = "value_type";

    if (!m_headMatrixFallback.empty())
    {
        SPTAGLIB_LOG(Helper::LogLevel::LL_Warning,
                     "Head matrix router unavailable (%s); the QueryCache cannot start\n",
                     m_headMatrixFallback.c_str());
        return nullptr;
    }

    // Layout (cached, imported or built), then the device router.
    std::string reason;
    const std::shared_ptr<const HeadMatrixLayout> layout = AcquireHeadMatrixLayout(headIndex, reason);
    if (!layout)
    {
        m_headMatrixFallback = reason.empty() ? "layout" : reason;
        SPTAGLIB_LOG(Helper::LogLevel::LL_Warning,
                     "Head matrix router unavailable (%s); the QueryCache cannot start\n",
                     m_headMatrixFallback.c_str());
        return nullptr;
    }

    // The router's view of the heads: the head index never changes while the router lives.
    const HeadVectorSource source = MakeHeadVectorSource(headIndex);
    HeadMatrixRouterConfig config = BaseHeadMatrixRouterConfig(m_options, valueType, dimension);
    HeadMatrixBuildReport report;
    try
    {
        router = CreateHeadMatrixRouter(config, *layout, source, report);
    }
    catch (const std::exception &error)
    {
        m_headMatrixFallback = "router_create_failed";
        SPTAGLIB_LOG(Helper::LogLevel::LL_Error,
                     "Head matrix router creation failed: %s; the QueryCache cannot start\n",
                     error.what());
        return nullptr;
    }

    // Heads newer than the layout only joined existing groups; re-export to regroup them.
    if (report.headsAfterLayout > 0)
        SPTAGLIB_LOG(Helper::LogLevel::LL_Warning,
                     "Head matrix router: %llu heads are newer than the layout and joined their "
                     "nearest group\n",
                     static_cast<unsigned long long>(report.headsAfterLayout));

    SPTAGLIB_LOG(Helper::LogLevel::LL_Info,
                 "Head matrix router ready on device %d: %u groups, %llu heads, %llu device bytes, "
                 "%.0f ms\n",
                 config.device, router->GroupCount(),
                 static_cast<unsigned long long>(router->RoutedHeadCount()),
                 static_cast<unsigned long long>(router->DeviceBytes()), report.milliseconds);

    // Publish last: searches see the router only once it is fully built.
    std::atomic_store(&m_headMatrixRouter, router);
    return router;
}

std::string HeadMatrixRouterOwner::HeadMatrixFallback() const
{
    // A copy under the router mutex: a start may record a failure at the same time.
    std::lock_guard<std::mutex> lock(m_headMatrixInitMutex);
    return m_headMatrixFallback;
}

void HeadMatrixRouterOwner::ResetRouter()
{
    std::lock_guard<std::mutex> lock(m_headMatrixInitMutex);

    // In-flight RouteBatch calls hold their own reference to the router.
    std::atomic_store(&m_headMatrixRouter, std::shared_ptr<IHeadMatrixRouter>{});

    // Forget the fallback so the next start retries; the cached layout is reused only while its
    // key and head set still match.
    m_headMatrixFallback.clear();
}

std::string HeadMatrixRouterOwner::Diagnostics() const
{
    // Load the router before the lock, like a search; read the rest under the mutex.
    const std::shared_ptr<IHeadMatrixRouter> router = std::atomic_load(&m_headMatrixRouter);
    std::lock_guard<std::mutex> lock(m_headMatrixInitMutex);
    std::ostringstream text;

    // ready, unavailable_<fallback> or pending (not created yet).
    const std::string state =
        router ? "ready"
               : (m_headMatrixFallback.empty() ? "pending" : "unavailable_" + m_headMatrixFallback);
    text << "head_matrix_state=" << state << " head_matrix_layout_source="
         << (m_headMatrixLayoutSource.empty() ? "none" : m_headMatrixLayoutSource);
    if (router)
        text << ' ' << router->Diagnostics();
    return text.str();
}

} // namespace RVECTOR
} // namespace SPTAG
