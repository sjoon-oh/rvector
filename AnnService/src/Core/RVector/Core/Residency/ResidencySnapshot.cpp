// Residency snapshot export: host values of the committed rows in LRU order (Control thread).
// A restore republishes the rows in file order through ordinary promotion.
#include "src/Core/RVector/Core/Residency/ResidencyImpl.h"

#include <algorithm>

namespace SPTAG
{
namespace RVECTOR
{

std::vector<ResidentRowSnapshot> Residency::ExportRows() const
{
    const Residency::Impl &state = *m_impl;
    std::vector<ResidentRowSnapshot> rows;
    rows.reserve(state.rowDirectory.size());

    // Phase 1: copy every committed row.
    for (const auto &entry : state.rowDirectory)
    {
        const residency_detail::OwnedRow &row = *entry.second;
        ResidentRowSnapshot copy;
        copy.generation = row.generation;
        copy.lastUse = row.recency->lastUse.load(std::memory_order_relaxed);
        copy.representative = row.representative;
        copy.radiusSquared = row.radiusSquared;

        // Postings in row order: base route part first, then the supplements.
        copy.basePostingCount = row.basePostingCount;
        copy.postingIDs.reserve(row.postings.size());
        copy.postingRows.reserve(row.postings.size());
        for (const auto &posting : row.postings)
        {
            copy.postingIDs.push_back(posting->postingID);
            copy.postingRows.push_back(posting->effectiveRows);
        }

        // Seeds: IDs only; a restore reads the coordinates again from the head index.
        copy.seedIDs = QueryCacheSeedIDs(row.seeds);
        copy.seedHeadIDs = QueryCacheSeedHeadIDs(row.seeds);

        rows.push_back(std::move(copy));
    }

    // Phase 2: LRU victim order (oldest last use first, ties by generation).
    std::sort(rows.begin(), rows.end(), [](const auto &left, const auto &right) {
        return left.lastUse < right.lastUse ||
               (left.lastUse == right.lastUse && left.generation < right.generation);
    });

    return rows;
}

} // namespace RVECTOR
} // namespace SPTAG
