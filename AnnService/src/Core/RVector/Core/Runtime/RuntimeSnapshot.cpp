// RVectorRuntime: QueryCache snapshot export and import. Import holds the search gate
// exclusively, so no search runs while the planned groups are published.
#include "src/Core/RVector/Core/Runtime/RuntimeImpl.h"

#include <sys/syscall.h>
#include <unistd.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <thread>

namespace SPTAG
{
namespace RVECTOR
{
namespace
{

// get_mempolicy(2) modes and flags (linux/mempolicy.h), without a libnuma dependency.
constexpr int kMempolicyPreferred = 1;
constexpr int kMempolicyBind = 2;
constexpr int kMempolicyInterleave = 3;
constexpr int kMempolicyPreferredMany = 5;
constexpr int kMempolicyModeFlags = (1 << 15) | (1 << 14) | (1 << 13);
constexpr int kMaxNumaNodes = 1024;

// Free and reclaimable kB of one NUMA node (MemFree + file LRU pages + SReclaimable); 0 when
// unreadable.
std::uint64_t NodeAvailableKiB(int node)
{
    std::ifstream meminfo("/sys/devices/system/node/node" + std::to_string(node) + "/meminfo");
    std::uint64_t total = 0;
    std::string line;
    while (std::getline(meminfo, line))
    {
        // Lines read "Node <n> <Name>: <value> kB".
        std::istringstream fields(line);
        std::string nodeWord, nodeNumber, name;
        std::uint64_t value = 0;
        if (!(fields >> nodeWord >> nodeNumber >> name >> value))
            continue;

        if (name == "MemFree:" || name == "Active(file):" || name == "Inactive(file):" ||
            name == "SReclaimable:")
            total += value;
    }

    return total;
}

// MemAvailable of /proc/meminfo in kB (0 when it cannot be read).
std::uint64_t SystemAvailableKiB()
{
    std::ifstream meminfo("/proc/meminfo");
    std::string name;
    std::uint64_t value = 0;
    std::string unit;
    while (meminfo >> name >> value >> unit)
        if (name == "MemAvailable:")
            return value;
    return 0;
}

// Automatic restore host budget: half the free and reclaimable memory of the NUMA nodes the
// memory policy allows (all nodes by default), or of MemAvailable if node files are unreadable.
std::uint64_t AutomaticRestoreHostBudget()
{
    // One bit per node.
    unsigned long mask[kMaxNumaNodes / (8 * sizeof(unsigned long))] = {};
    int mode = 0;
    const long status =
        syscall(SYS_get_mempolicy, &mode, mask, static_cast<unsigned long>(kMaxNumaNodes),
                nullptr, 0UL);

    const int policy = mode & ~kMempolicyModeFlags;
    const bool named = status == 0 &&
                       (policy == kMempolicyBind || policy == kMempolicyInterleave ||
                        policy == kMempolicyPreferred || policy == kMempolicyPreferredMany);
    const std::size_t bitsPerWord = 8 * sizeof(unsigned long);

    // Sum the named nodes (every present node for the default policy).
    std::uint64_t availableKiB = 0;
    for (int node = 0; node < kMaxNumaNodes; ++node)
    {
        const bool inMask = (mask[node / bitsPerWord] >> (node % bitsPerWord)) & 1UL;
        const bool present =
            std::filesystem::exists("/sys/devices/system/node/node" + std::to_string(node));
        if (!present || (named && !inMask))
            continue;
        availableKiB += NodeAvailableKiB(node);
    }

    if (availableKiB == 0)
        availableKiB = SystemAvailableKiB();
    return availableKiB * 1024 / 2;
}

double SecondsSince(std::chrono::steady_clock::time_point start)
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

} // namespace

ErrorCode RVectorRuntime::ExportQueryCacheSnapshot(std::vector<ControlSnapshotRow> &rows,
                                                   std::uint64_t &segmentBytes,
                                                   double maxWaitSeconds, std::string &reason)
{
    Impl &impl = *m_impl;
    if (!impl.control || impl.stopped.load(std::memory_order_acquire))
    {
        reason = "runtime stopped";
        return ErrorCode::Fail;
    }

    // Control refuses while work is in flight: retry every 100 ms until it settles or the wait
    // runs out (the last refusal is the reason).
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                              std::chrono::duration<double>(maxWaitSeconds));
    for (;;)
    {
        std::string refusal;
        if (impl.control->ExportSnapshotRows(rows, refusal))
            break;
        if (refusal == "Control stopped" || std::chrono::steady_clock::now() >= deadline)
        {
            reason = "Control did not settle: " + refusal;
            return ErrorCode::Fail;
        }

        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }

    // Device bytes the rows hold (no old readers remain with no query in flight).
    segmentBytes = impl.control->Stats().liveSegmentBytes;
    return ErrorCode::Success;
}

ErrorCode RVectorRuntime::ImportQueryCacheSnapshot(const std::vector<ControlSnapshotRow> &rows,
                                                   std::uint64_t hostBudgetBytes,
                                                   SnapshotImportReport &report)
{
    Impl &impl = *m_impl;
    const auto start = std::chrono::steady_clock::now();
    report = SnapshotImportReport{};
    report.rows = rows.size();

    if (!impl.control || !impl.cpu || !impl.service ||
        impl.stopped.load(std::memory_order_acquire))
    {
        report.reason = "runtime stopped";
        return ErrorCode::Fail;
    }

    // Phase 1: restore mode. The exclusive gate drains and blocks searches; only a runtime that
    // never served a search may restore.
    std::unique_lock<std::shared_mutex> gate(impl.searchGate);
    const std::uint64_t waitedBefore =
        impl.searchesWaitedForRestore.load(std::memory_order_relaxed);
    const auto refuse = [&report](std::string reason) {
        report.refused = true;
        report.reason = std::move(reason);
        return ErrorCode::Fail;
    };

    if (impl.searchServed.load(std::memory_order_acquire))
        return refuse("the runtime has served searches");
    if (impl.control->Stats().committedResidentRows != 0)
        return refuse("the cache is not empty");

    // Phase 2: host budget of one group (automatic unless given).
    report.hostBudgetAutomatic = hostBudgetBytes == 0;
    report.hostBudgetBytes = hostBudgetBytes ? hostBudgetBytes : AutomaticRestoreHostBudget();
    if (report.hostBudgetBytes == 0)
        return refuse("no host memory budget for the restore");

    // Phase 3: plan; every row is checked before anything is published. A group is bounded by
    // the group row limit (GPU memory is reserved for it) and the host budget.
    SnapshotRestoreLimits limits;
    limits.groupRows = (std::max)(impl.config.control.publishRows,
                                  impl.config.control.snapshotRestoreGroupRows);
    limits.groupBytes = report.hostBudgetBytes;
    limits.ticketBytes = impl.config.service.promotionCaptureByteLimit;

    std::vector<SnapshotPlanGroup> groups;
    std::string why;
    if (!impl.cpu->PlanSnapshotRestore(rows, limits, groups, why))
        return refuse(why);

    report.groups = groups.size();
    for (const auto &group : groups)
        report.tickets += group.tickets.size();
    report.planSeconds = SecondsSince(start);

    // Source owner as for searches; k is unused by a preparation (1 is valid).
    SearchSettings settings;
    settings.sourceOwner = impl.cpu;
    settings.k = 1;
    settings.headCapacity = impl.config.cpu.headCapacity;

    // Phase 4: groups in file order, with the restore budget as the promotion byte limit.
    impl.service->SetSnapshotRestoreByteLimit(report.hostBudgetBytes);
    bool failed = false;
    for (const auto &planned : groups)
    {
        SnapshotRestoreGroup group;
        SnapshotGroupReport groupReport;
        if (!impl.cpu->MakeSnapshotRestoreGroup(rows, planned, settings, limits.ticketBytes,
                                                group, why) ||
            !impl.control->RestoreSnapshotGroup(std::move(group), groupReport, why))
        {
            failed = true;
            report.reason = "group of rows " + std::to_string(planned.rowBegin) + ".." +
                            std::to_string(planned.rowEnd) + ": " + why;
            break;
        }

        report.published += groupReport.published;
        report.preparedBytes += groupReport.preparedBytes;
    }

    // Phase 5: all or nothing; a failure empties the cache before the gate opens.
    if (failed)
    {
        std::string rollback;
        if (!impl.control->ClearSnapshotRestore(rollback))
            report.reason += "; rollback failed: " + rollback;
        report.rolledBack = true;
        report.published = 0;
    }

    impl.service->SetSnapshotRestoreByteLimit(0);

    report.searchesWaited =
        impl.searchesWaitedForRestore.load(std::memory_order_relaxed) - waitedBefore;
    report.seconds = SecondsSince(start);
    return failed ? ErrorCode::Fail : ErrorCode::Success;
}

std::string RVectorRuntime::EffectiveConfigText() const
{
    return FormatQueryCacheEffectiveConfig(m_impl->config);
}

std::uint64_t RVectorRuntime::PostingArenaCapacity() const
{
    return PostingArenaBytes(m_impl->config.control.residency);
}

} // namespace RVECTOR
} // namespace SPTAG
