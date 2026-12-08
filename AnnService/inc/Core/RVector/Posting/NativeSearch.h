// Callback types that connect the query cache to the original SPANN native posting search.
#pragma once

#include "inc/Core/RVector/Pipeline/CpuSearchPipeline.h"
#include "inc/Core/SearchResult.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace SPTAG::RVECTOR
{

// Rows chosen by NativePostingSearchObserver::selectColdRows for one search.
struct NativeRowSelection
{
    std::vector<std::vector<std::uint32_t>> ssdRows;
};

// Read buffers are borrowed only for the duration of postingRead.
struct NativePostingSearchObserver
{
    // Called with a posting ID; returns whether this posting may be read.
    std::function<bool(SizeType)> allowPosting;

    // Called with (posting ID, source row); returns whether that row may be scored.
    std::function<bool(SizeType, std::uint64_t)> allowRow;

    // Called with the posting ID and the raw bytes it was read into (borrowed during the call).
    std::function<void(SizeType, const void *, std::size_t)> postingRead;

    // Rows scored by the native search.
    std::uint64_t scoredRows = 0;

    std::function<void(const std::vector<SizeType> &cold, NativeRowSelection &selection)> selectColdRows;

    // Written by the search when selectColdRows ran (plain counters, like scoredRows).
    std::uint64_t coldPostings = 0;
    std::uint64_t coldWholeReads = 0;
    std::uint64_t coldPartialReads = 0;
    std::uint64_t coldSkipped = 0;
    std::uint64_t coldPagesTotal = 0;
    std::uint64_t coldPagesRead = 0;
    std::uint64_t coldPartialPages = 0;
};

// rawHeads retains the native head order/capacity and untranslated sample IDs.
using NativeAsyncContinuation = std::function<std::unique_ptr<CpuSearchTask>(
    const void *, const std::vector<BasicResult> &, NativePostingSearchObserver *, std::vector<BasicResult> &, int &)>;

} // namespace SPTAG::RVECTOR
