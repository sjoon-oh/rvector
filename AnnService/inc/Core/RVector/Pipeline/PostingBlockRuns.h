// Splits a posting's 4 KB block ids into runs of consecutive blocks, one disk read per run.
// The selective variants read only the pages that hold chosen rows.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace SPTAG::RVECTOR
{

// Most blocks per read request: 32 blocks = 128 KB, below common NVMe max_sectors_kb, so the
// kernel never splits a request.
constexpr std::size_t kMaxBlocksPerReadRequest = 32;

// One run of consecutive blocks inside a posting.
struct BlockRun
{
    // First block's index in the posting (also its page in the read buffer).
    std::size_t firstIndex;

    // At least 1.
    std::size_t blockCount;
};

// Appends the runs of `ids` (one posting, file order) to `runs`; a run grows while the next id
// is the previous plus one, up to `maxBlocks`.
template <typename BlockId>
inline void SplitIntoBlockRuns(const std::vector<BlockId> &ids, std::size_t maxBlocks,
                               std::vector<BlockRun> &runs)
{
    std::size_t start = 0;
    while (start < ids.size())
    {
        // Extend the run over adjacent block ids.
        std::size_t end = start + 1;
        while (end < ids.size() && ids[end] == ids[end - 1] + 1 && end - start < maxBlocks)
            ++end;

        runs.push_back({start, end - start});
        start = end;
    }
}

// Bytes of one posting page (one 4 KB block).
constexpr std::size_t kPostingPageBytes = 4096;

// Sets pageSelected[p] = 1 for every page holding a byte of one of `rows` (row r occupies
// [r * rowBytes, (r + 1) * rowBytes)). pageSelected must have one entry per page; returns false
// when a row reaches past the last page (the caller then reads the posting whole).
inline bool MarkRowPages(const std::vector<std::uint32_t> &rows, std::size_t rowBytes,
                         std::vector<std::uint8_t> &pageSelected)
{
    if (rowBytes == 0)
        return false;

    for (const std::uint32_t row : rows)
    {
        // Pages holding the row's first and last byte.
        const std::size_t firstByte = static_cast<std::size_t>(row) * rowBytes;
        const std::size_t lastByte = firstByte + rowBytes - 1;
        const std::size_t firstPage = firstByte / kPostingPageBytes;
        const std::size_t lastPage = lastByte / kPostingPageBytes;

        if (lastPage >= pageSelected.size())
            return false;
        
        for (std::size_t page = firstPage; page <= lastPage; ++page)
            pageSelected[page] = 1;
    }

    return true;
}

// SplitIntoBlockRuns over the selected pages only (`selected` has one entry per id).
// firstIndex stays the page index in the whole posting, so row offsets stay valid.
template <typename BlockId>
inline void SplitSelectedBlockRuns(const std::vector<BlockId> &ids, const std::vector<std::uint8_t> &selected,
                                   std::size_t maxBlocks, std::vector<BlockRun> &runs)
{
    std::size_t start = 0;
    while (start < ids.size())
    {
        // Skip unselected pages.
        if (start >= selected.size() || !selected[start])
        {
            ++start;
            continue;
        }

        // Extend the run over selected, adjacent blocks.
        std::size_t end = start + 1;
        while (end < ids.size() && end < selected.size() && selected[end] && ids[end] == ids[end - 1] + 1 &&
               end - start < maxBlocks)
            ++end;

        runs.push_back({start, end - start});
        start = end;
    }
}

} // namespace SPTAG::RVECTOR
