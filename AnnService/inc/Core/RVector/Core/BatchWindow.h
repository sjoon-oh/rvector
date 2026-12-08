#pragma once

#include "inc/Core/RVector/Core/CompletionSignal.h"

#include <algorithm>
#include <chrono>
#include <deque>
#include <future>
#include <memory>
#include <stdexcept>
#include <utility>

namespace SPTAG::RVECTOR
{

// Runs `count` rows in chunks of at most `batch` rows with up to `window` chunks in flight; a
// later chunk may finish first and refill the window while an earlier CPU miss still runs.
// submit(first, rows) returns a std::future<Completion> (an invalid future aborts);
// consume(first, rows, completion) returns false to abort and must keep results private until
// the caller commits; canceled() is polled between steps. Returns false on abort or cancel.
// Throws std::invalid_argument unless count, batch and window are positive.
// With `signal`, an idle pass sleeps until any chunk settles (at most `signalBound`); without
// it, it waits up to 1 ms on the oldest future.
template <typename Completion, typename Submit, typename Consume, typename Canceled>
bool RunQueryCacheBatchWindow(int count, int batch, int window, Submit submit, Consume consume, Canceled canceled,
                              const std::shared_ptr<CompletionSignal> &signal,
                              std::chrono::microseconds signalBound)
{
    if (count <= 0 || batch <= 0 || window <= 0)
        throw std::invalid_argument("QueryCache batch window requires positive bounds");

    // One in-flight chunk.
    struct Pending
    {
        int first;
        int rows;
        std::future<Completion> future;
    };

    std::deque<Pending> pending;
    int next = 0;

    // Until every row is submitted and consumed; on cancel the caller's guard cleans up.
    while (next < count || !pending.empty())
    {
        if (canceled())
            return false;

        // Refill free window slots; the last chunk may be smaller than batch.
        while (next < count && pending.size() < static_cast<std::size_t>(window))
        {
            if (canceled())
                return false;

            const int rows = (std::min)(batch, count - next);
            auto future = submit(next, rows);
            if (!future.valid())
                return false;

            pending.push_back({next, rows, std::move(future)});
            next += rows;
        }

        // Consume every ready future, not only the oldest. The settled count is read first, so a
        // chunk settling during the scan ends the wait below at once.
        const std::uint64_t settledBeforeScan = signal ? signal->Settled() : 0;
        bool progress = false;
        for (auto item = pending.begin(); item != pending.end();)
        {
            if (canceled())
                return false;
            if (item->future.wait_for(std::chrono::milliseconds(0)) != std::future_status::ready)
            {
                ++item;
                continue;
            }

            if (!consume(item->first, item->rows, item->future.get()))
                return false;
            item = pending.erase(item);
            progress = true;
        }

        if (!progress && !pending.empty())
        {
            // Bounded wake hint only; the next pass rechecks all futures.
            if (signal)
                signal->WaitPast(settledBeforeScan, signalBound);
            else
                pending.front().future.wait_for(std::chrono::milliseconds(1));
        }
    }

    return true;
}

// Form without a completion signal: waits on the oldest future.
template <typename Completion, typename Submit, typename Consume, typename Canceled>
bool RunQueryCacheBatchWindow(int count, int batch, int window, Submit submit, Consume consume, Canceled canceled)
{
    return RunQueryCacheBatchWindow<Completion>(count, batch, window, std::move(submit), std::move(consume),
                                                std::move(canceled), nullptr, std::chrono::milliseconds(1));
}

} // namespace SPTAG::RVECTOR
