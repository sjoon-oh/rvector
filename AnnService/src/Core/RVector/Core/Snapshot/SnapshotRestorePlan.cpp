// QueryCache snapshot restore planning: cuts saved rows into groups (one residency transaction
// each) and packs each group's SSD postings into preparation tickets. Reads no index or device.
#include "inc/Core/RVector/Core/Snapshot/SnapshotRestore.h"

#include <unordered_set>

namespace SPTAG
{
namespace RVECTOR
{
namespace
{

// Tickets of the group under construction; postings are only appended.
struct GroupPacker
{
    std::vector<SnapshotPlanTicket> tickets;
    std::uint64_t reservedBytes = 0;

    // Bytes the group would reserve after appending `bytes` (one posting each); same decisions
    // as Append, without changing the packer.
    std::uint64_t BytesAfter(const std::vector<std::uint64_t> &bytes,
                             const SnapshotRestoreLimits &limits) const
    {
        std::uint64_t total = reservedBytes;

        // Without a ticket, the first posting opens one (as if the last ticket were full).
        std::size_t lastCount =
            tickets.empty() ? limits.ticketPostings : tickets.back().postingIDs.size();
        std::uint64_t lastBytes =
            tickets.empty() ? limits.ticketBytes : tickets.back().reservedBytes;

        for (const auto postingBytes : bytes)
        {
            // A posting that does not fit the last ticket opens a new one (with the fixed bytes).
            if (lastCount >= limits.ticketPostings || postingBytes > limits.ticketBytes - lastBytes)
            {
                lastCount = 0;
                lastBytes = limits.ticketFixedBytes;
                total += limits.ticketFixedBytes;
            }

            ++lastCount;
            lastBytes += postingBytes;
            total += postingBytes;
        }

        return total;
    }

    // Appends one posting, opening a new ticket when the last is full or over the byte limit.
    void Append(SizeType postingID, std::uint64_t postingBytes, const SnapshotRestoreLimits &limits)
    {
        if (tickets.empty() || tickets.back().postingIDs.size() >= limits.ticketPostings ||
            postingBytes > limits.ticketBytes - tickets.back().reservedBytes)
        {
            tickets.emplace_back();
            tickets.back().reservedBytes = limits.ticketFixedBytes;
            reservedBytes += limits.ticketFixedBytes;
        }

        tickets.back().postingIDs.push_back(postingID);
        tickets.back().reservedBytes += postingBytes;
        reservedBytes += postingBytes;
    }
};

} // namespace

bool PackSnapshotRestoreGroups(const std::vector<std::vector<SizeType>> &rowPostings,
                               const std::function<std::uint64_t(SizeType)> &postingBytes,
                               const SnapshotRestoreLimits &limits,
                               std::vector<SnapshotPlanGroup> &groups, std::string &reason)
{
    // Phase 1: limits. A ticket must hold at least one posting besides its fixed bytes.
    if (!limits.groupRows || !limits.groupBytes || !limits.ticketPostings ||
        limits.ticketFixedBytes >= limits.ticketBytes)
    {
        reason = "invalid restore limits";
        return false;
    }

    std::vector<SnapshotPlanGroup> planned;

    // Postings an earlier row already reads: later groups reuse them from the GPU, later rows of
    // the same group share the read.
    std::unordered_set<SizeType> seen;
    SnapshotPlanGroup current;
    GroupPacker packer;

    // Closes the group under construction (if it has rows) and starts the next one at `row`.
    const auto closeGroup = [&](std::size_t row) {
        if (current.rowEnd > current.rowBegin)
        {
            current.tickets = std::move(packer.tickets);
            current.reservedBytes = packer.reservedBytes;
            planned.push_back(std::move(current));
        }

        current = SnapshotPlanGroup{};
        current.rowBegin = row;
        current.rowEnd = row;
        packer = GroupPacker{};
    };

    // Phase 2: rows in file order; a row's new postings are read by the group it joins.
    for (std::size_t row = 0; row < rowPostings.size(); ++row)
    {
        std::vector<SizeType> fresh;
        std::vector<std::uint64_t> freshBytes;
        std::unordered_set<SizeType> inRow;

        for (const auto postingID : rowPostings[row])
        {
            if (seen.count(postingID) || !inRow.insert(postingID).second)
                continue;

            const std::uint64_t bytes = postingBytes(postingID);
            if (bytes > limits.ticketBytes - limits.ticketFixedBytes)
            {
                reason = "posting " + std::to_string(postingID) + " needs " +
                         std::to_string(bytes) + " bytes, more than one read ticket holds";
                return false;
            }

            fresh.push_back(postingID);
            freshBytes.push_back(bytes);
        }

        // A group full in rows or bytes closes, and the row starts the next one.
        const bool full = current.rowEnd - current.rowBegin >= limits.groupRows;
        if (full || packer.BytesAfter(freshBytes, limits) > limits.groupBytes)
            closeGroup(row);

        if (packer.BytesAfter(freshBytes, limits) > limits.groupBytes)
        {
            reason = "row " + std::to_string(row) +
                     " alone needs more than the restore budget of " +
                     std::to_string(limits.groupBytes) + " bytes";
            return false;
        }

        for (std::size_t index = 0; index < fresh.size(); ++index)
        {
            packer.Append(fresh[index], freshBytes[index], limits);
            seen.insert(fresh[index]);
        }

        current.rowEnd = row + 1;
    }

    closeGroup(rowPostings.size());

    groups = std::move(planned);
    return true;
}

} // namespace RVECTOR
} // namespace SPTAG
