// Control-internal state of one cache snapshot restore group. Control thread only.
#pragma once

#include "inc/Core/RVector/Core/Promotion/DemandPush.h"
#include "inc/Core/RVector/Core/Snapshot/SnapshotRestore.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <future>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace SPTAG
{
namespace RVECTOR
{
namespace control_detail
{

// Restore mode pace: searches are held back during a restore, so the transaction advances in
// large steps (1,024 segments, about 30 ms; 64 MiB = 1,024 x 64 KiB segments per call).
// The 100 us turn wait bounds how late read completions and uploads are noticed.
inline constexpr std::size_t kSnapshotRestoreAdvanceSegments = 1024;
inline constexpr std::uint64_t kSnapshotRestoreSubmissionBytes = 64ULL * 1024 * 1024;
inline constexpr std::chrono::microseconds kSnapshotRestoreTurnWait{100};

// Result for the caller of Control::RestoreSnapshotGroup.
struct SnapshotGroupOutcome
{
    bool success = false;
    SnapshotGroupReport report;
    std::string reason;
};

// One restore group in progress. Steps: hand tickets to the demand channel in order; collect
// Ready postings (a failed ticket fails the group); publish one SnapshotRestore transaction;
// its end ends the group; once no ticket runs, settle the tickets and release the caller.
struct SnapshotGroupState
{
    SnapshotRestoreGroup group;

    // In plan order; the first `handedOut` are in the channel.
    std::vector<std::shared_ptr<DemandPreparationTicket>> tickets;
    std::size_t handedOut = 0;
    std::vector<bool> collected;

    // Posting ID -> decoded posting, shared by rows that use it.
    std::map<SizeType, HostPosting> prepared;

    bool transactionStarted = false;

    // Group ended (transaction end or earlier failure); `failure` is empty on success.
    bool ended = false;
    std::string failure;

    SnapshotGroupReport report;
    std::shared_ptr<std::promise<SnapshotGroupOutcome>> done;
};

} // namespace control_detail
} // namespace RVECTOR
} // namespace SPTAG
