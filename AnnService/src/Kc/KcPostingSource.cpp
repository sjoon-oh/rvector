// kcnet posting source and read batch (see inc/Kc/KcPostingSource.h).
//
// Ownership: the FILEIO store of an index owns its KcPostingSource through a shared_ptr. The
// source owns the kcnet client and its posting object and closes them in its destructor.
//
// Threading: one kcnet client serves every search thread (kc_client is thread-safe). A
// KcReadBatch is driven by one thread at a time (the CPU worker that runs its search), which is
// also the thread that polls its ticket, as kc_client.h requires.
#include "inc/Kc/KcPostingSource.h"

#include "inc/Core/Common.h"
#include "inc/Core/SPANN/RemotePostingSource.h"

#include <kc_client.h>

#include <atomic>
#include <chrono>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace SPTAG::Kc
{

namespace
{

using SPANN::PostingDataMode;
using SPANN::RemotePostingSettings;

// ---- Process-wide counters ------------------------------------------------------------------

// Counters of this adapter (the kc_* byte counters come from the clients themselves).
struct AdapterCounters
{
    std::atomic<std::uint64_t> batches{0};
    std::atomic<std::uint64_t> failedBatches{0};
    std::atomic<std::uint64_t> deferredSubmits{0};
    std::atomic<std::uint64_t> syncReads{0};
    std::atomic<std::uint64_t> clients{0};

    // Ranges asked for by the searches and ranges actually sent after merging neighbours.
    std::atomic<std::uint64_t> requestRanges{0};
    std::atomic<std::uint64_t> sentRanges{0};
};

AdapterCounters &Counters()
{
    static AdapterCounters counters;
    return counters;
}

class KcPostingSource;

// Live sources (for their kc_client_stats) and the totals of the sources already closed. The
// registry is touched only when a source opens or closes and when a driver reads the counters.
struct SourceRegistry
{
    std::mutex mutex;
    std::vector<KcPostingSource *> live;
    kc_stats closed{};
    std::vector<std::string> descriptions;
};

SourceRegistry &Registry()
{
    static SourceRegistry registry;
    return registry;
}

void AddStats(kc_stats &total, const kc_stats &part)
{
    total.calls += part.calls;
    total.ranges += part.ranges;
    total.bytes += part.bytes;
    total.call_ns += part.call_ns;
    total.copy_ns += part.copy_ns;
}

// The ranges of one kcnet call in kc_submit / kc_read form.
struct RangeList
{
    std::vector<std::uint64_t> offsets;
    std::vector<std::uint32_t> lengths;
    std::vector<void *> destinations;
};

// Builds the call's ranges from the search's requests, merging a request into the previous range
// when both its file bytes and its destination bytes continue that range. The search splits
// postings at the SSD request cap (kMaxBlocksPerReadRequest), which a remote store does not need;
// merging keeps every byte at the same destination, so each request still lands where it asked.
// Returns false (nothing built) when a request lies outside the object.
bool BuildRanges(Helper::AsyncReadRequest *requests, int count, std::uint64_t objectBytes,
                 RangeList &out)
{
    out.offsets.clear();
    out.lengths.clear();
    out.destinations.clear();
    out.offsets.reserve(static_cast<std::size_t>(count));
    out.lengths.reserve(static_cast<std::size_t>(count));
    out.destinations.reserve(static_cast<std::size_t>(count));

    constexpr std::uint64_t maxRange = std::numeric_limits<std::uint32_t>::max();
    for (int index = 0; index < count; ++index)
    {
        Helper::AsyncReadRequest &read = requests[index];
        if ((read.m_readSize > 0 && read.m_buffer == nullptr) || read.m_readSize > maxRange ||
            read.m_offset > objectBytes || read.m_readSize > objectBytes - read.m_offset)
        {
            return false;
        }
        read.m_success = false;

        // Extend the last range when this request continues it in the file and in memory.
        if (!out.offsets.empty())
        {
            const std::size_t last = out.offsets.size() - 1;
            const std::uint64_t lastEnd = out.offsets[last] + out.lengths[last];
            char *lastDestinationEnd =
                static_cast<char *>(out.destinations[last]) + out.lengths[last];
            const bool fileContinues = lastEnd == read.m_offset;
            const bool memoryContinues = lastDestinationEnd == static_cast<char *>(read.m_buffer);
            const bool fits = std::uint64_t(out.lengths[last]) + read.m_readSize <= maxRange;
            if (fileContinues && memoryContinues && fits)
            {
                out.lengths[last] += static_cast<std::uint32_t>(read.m_readSize);
                continue;
            }
        }

        // Otherwise the request starts a new range: same offset, length and destination.
        out.offsets.push_back(read.m_offset);
        out.lengths.push_back(static_cast<std::uint32_t>(read.m_readSize));
        out.destinations.push_back(read.m_buffer);
    }

    Counters().requestRanges.fetch_add(static_cast<std::uint64_t>(count),
                                       std::memory_order_relaxed);
    Counters().sentRanges.fetch_add(out.offsets.size(), std::memory_order_relaxed);
    return true;
}

kc_data_mode ToKcMode(PostingDataMode mode)
{
    switch (mode)
    {
    case PostingDataMode::Grpc:
        return KC_DATA_GRPC;
    case PostingDataMode::GrpcOpt:
        return KC_DATA_GRPC_OPT;
    default:
        return KC_DATA_RDMA;
    }
}

// ---- The source -----------------------------------------------------------------------------

class KcPostingSource final : public SPANN::RemotePostingSource
{
  public:
    // Opens the client and the posting object. Throws std::runtime_error with the kcnet error
    // text on failure (the factory turns it into the FILEIO store's error).
    explicit KcPostingSource(const RemotePostingSettings &settings) : m_settings(settings)
    {
        kc_client_options options{};
        options.worker_threads =
            static_cast<std::uint32_t>(settings.workerThreads > 0 ? settings.workerThreads : 0);
        options.cpu_list = nullptr; // the client threads inherit the process's CPU pinning

        char error[512] = {0};
        const int opened = kc_client_open(settings.address.c_str(), ToKcMode(settings.mode),
                                          &options, &m_client, error, sizeof(error));
        if (opened != KC_OK || m_client == nullptr)
        {
            throw std::runtime_error("kc_client_open(" + settings.address + ", " +
                                     SPANN::PostingDataModeName(settings.mode) + ") failed (" +
                                     std::to_string(opened) + "): " + error);
        }

        // Every read batch reads ranges of the posting object (the posting file's bytes).
        const int status = kc_object_open(m_client, settings.postingObject.c_str(), &m_postings,
                                          &m_postingBytes);
        if (status != KC_OK || m_postings == nullptr || m_postingBytes == 0)
        {
            kc_client_close(m_client);
            m_client = nullptr;
            throw std::runtime_error("kc_object_open(" + settings.postingObject + ") failed (" +
                                     std::to_string(status) + ")");
        }

        // Register for the process-wide counters.
        std::lock_guard<std::mutex> lock(Registry().mutex);
        Registry().live.push_back(this);
        Registry().descriptions.push_back(Describe());
        Counters().clients.fetch_add(1, std::memory_order_relaxed);
    }

    ~KcPostingSource() override
    {
        // Keep the counters of this client before it goes away.
        {
            std::lock_guard<std::mutex> lock(Registry().mutex);
            auto &live = Registry().live;
            for (std::size_t i = 0; i < live.size(); ++i)
            {
                if (live[i] == this)
                {
                    live.erase(live.begin() + static_cast<std::ptrdiff_t>(i));
                    break;
                }
            }
            if (m_client != nullptr)
            {
                kc_stats stats{};
                kc_client_stats(m_client, &stats);
                AddStats(Registry().closed, stats);
            }
        }

        // The object first, then the client (which owns its connection).
        if (m_postings != nullptr)
            kc_object_close(m_postings);
        if (m_client != nullptr)
            kc_client_close(m_client);
    }

    KcPostingSource(const KcPostingSource &) = delete;
    KcPostingSource &operator=(const KcPostingSource &) = delete;

    std::unique_ptr<Helper::PostingReadBatch> StartBatch(Helper::AsyncReadRequest *requests,
                                                         int count) override;

    bool ReadNow(Helper::AsyncReadRequest *requests, int count) override;

    std::uint64_t PostingObjectBytes() const override { return m_postingBytes; }

    std::string Describe() const override
    {
        std::ostringstream text;
        text << "kcnet mode=" << SPANN::PostingDataModeName(m_settings.mode)
             << " address=" << m_settings.address << " posting_object=" << m_settings.postingObject
             << " posting_bytes=" << m_postingBytes;
        if (m_client != nullptr)
            text << " same_host=" << kc_client_same_host(m_client);
        return text.str();
    }

    // For the registry: the live counters of this client.
    void Stats(kc_stats &out) const
    {
        if (m_client != nullptr)
            kc_client_stats(m_client, &out);
    }

    kc_client *Client() const { return m_client; }
    kc_object *Postings() const { return m_postings; }

  private:
    RemotePostingSettings m_settings;
    kc_client *m_client = nullptr;

    // The posting object (the index's posting file bytes) and its size.
    kc_object *m_postings = nullptr;
    std::uint64_t m_postingBytes = 0;
};

// ---- The asynchronous batch -----------------------------------------------------------------

// One kc_submit of all requests of a search, then kc_poll until the ticket finishes. kcnet has no
// cancel: a cancelled batch still waits for its ticket, because a kcnet worker may be copying the
// reply into the search's page buffers until the ticket is done.
class KcReadBatch final : public Helper::PostingReadBatch
{
  public:
    // Copies the ranges out of the caller's requests (validated like the native batch: a bad
    // range throws before anything is submitted). The requests stay borrowed for m_success.
    KcReadBatch(const KcPostingSource &source, Helper::AsyncReadRequest *requests, int count)
        : m_client(source.Client()), m_object(source.Postings()), m_requests(requests),
          m_count(count)
    {
        if (count < 0 || (count > 0 && requests == nullptr) || m_object == nullptr)
            throw std::invalid_argument("Invalid kcnet read batch");

        // The ticket's ranges: the requests, with neighbours that continue each other merged.
        if (!BuildRanges(requests, count, source.PostingObjectBytes(), m_ranges))
            throw std::invalid_argument("kcnet read range outside the posting object");
    }

    ~KcReadBatch() override
    {
        // The ticket must finish before the caller frees the requests and the page buffers.
        if (m_ticket > 0 && !m_done)
            kc_wait(m_client, m_ticket);
    }

    bool Progress() noexcept override
    {
        if (m_done)
            return false;

        // Not yet submitted: a cancelled batch has nothing in flight and is done at once.
        if (m_ticket == 0)
        {
            if (m_cancelled || m_ranges.offsets.empty())
            {
                Finish(!m_cancelled);
                return true;
            }
            const std::int64_t ticket =
                kc_submit(m_object, static_cast<int>(m_ranges.offsets.size()),
                          m_ranges.offsets.data(), m_ranges.lengths.data(),
                          m_ranges.destinations.data());
            if (ticket > 0)
            {
                m_ticket = ticket;
                Counters().batches.fetch_add(1, std::memory_order_relaxed);
                return true;
            }

            // The client's ticket table is full right now: try again on a later Progress().
            if (ticket == KC_ERR_NOMEM)
            {
                Counters().deferredSubmits.fetch_add(1, std::memory_order_relaxed);
                return false;
            }
            Finish(false);
            return true;
        }

        // Submitted: one non-blocking poll. A finished ticket is released by kc_poll itself.
        const int status = kc_poll(m_client, m_ticket);
        if (status == 0)
            return false;
        Finish(status == 1 && !m_cancelled);
        return true;
    }

    void Cancel() noexcept override { m_cancelled = true; }

    bool Done() const noexcept override { return m_done; }

    bool Success() const noexcept override { return m_done && m_ok; }

    bool HasPending() const noexcept override { return m_ticket > 0 && !m_done; }

  private:
    // Ends the batch; on success every request is marked read (the native batch's m_success).
    void Finish(bool ok) noexcept
    {
        m_done = true;
        m_ok = ok;
        if (!ok)
            Counters().failedBatches.fetch_add(1, std::memory_order_relaxed);
        for (int index = 0; ok && index < m_count; ++index)
            m_requests[index].m_success = true;
    }

    kc_client *m_client;
    kc_object *m_object;
    Helper::AsyncReadRequest *m_requests; // borrowed, owned by the search's scratch
    int m_count;

    // The merged ranges in kc_submit's form (kc_submit copies them; the destinations stay
    // borrowed until the ticket finishes).
    RangeList m_ranges;

    std::int64_t m_ticket = 0; // > 0 once submitted
    bool m_cancelled = false;
    bool m_done = false;
    bool m_ok = false;
};

std::unique_ptr<Helper::PostingReadBatch> KcPostingSource::StartBatch(
    Helper::AsyncReadRequest *requests, int count)
{
    // Submission happens in the first Progress() call, like the native batch, so that the
    // search's state machine owns all waiting.
    return std::make_unique<KcReadBatch>(*this, requests, count);
}

bool KcPostingSource::ReadNow(Helper::AsyncReadRequest *requests, int count)
{
    Counters().syncReads.fetch_add(1, std::memory_order_relaxed);
    if (m_postings == nullptr || count < 0 || (count > 0 && requests == nullptr))
        return false;

    // Same merged ranges as the asynchronous batch.
    RangeList ranges;
    if (!BuildRanges(requests, count, m_postingBytes, ranges))
        return false;
    const int rangeCount = static_cast<int>(ranges.offsets.size());

    // The client's ticket table may be full for a moment: retry briefly before failing.
    int status = KC_ERR_NOMEM;
    for (int attempt = 0; attempt < 1000 && status == KC_ERR_NOMEM; ++attempt)
    {
        status = kc_read(m_postings, rangeCount, ranges.offsets.data(), ranges.lengths.data(),
                         ranges.destinations.data());
        if (status == KC_ERR_NOMEM)
            std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    if (status < 0)
        return false;
    for (int index = 0; index < count; ++index)
        requests[index].m_success = true;
    return true;
}

} // namespace

void RegisterKcPostingSource()
{
    SPANN::RemotePostingSourceFactorySlot() =
        [](const RemotePostingSettings &settings,
           std::string &error) -> std::shared_ptr<SPANN::RemotePostingSource> {
        try
        {
            return std::make_shared<KcPostingSource>(settings);
        }
        catch (const std::exception &failure)
        {
            error = failure.what();
            return nullptr;
        }
    };
}

KcReadCounters ReadKcReadCounters()
{
    kc_stats total{};
    {
        std::lock_guard<std::mutex> lock(Registry().mutex);
        total = Registry().closed;
        for (const KcPostingSource *source : Registry().live)
        {
            kc_stats part{};
            source->Stats(part);
            AddStats(total, part);
        }
    }

    KcReadCounters counters;
    counters.calls = total.calls;
    counters.ranges = total.ranges;
    counters.bytes = total.bytes;
    counters.callNs = total.call_ns;
    counters.copyNs = total.copy_ns;
    counters.batches = Counters().batches.load(std::memory_order_relaxed);
    counters.failedBatches = Counters().failedBatches.load(std::memory_order_relaxed);
    counters.deferredSubmits = Counters().deferredSubmits.load(std::memory_order_relaxed);
    counters.syncReads = Counters().syncReads.load(std::memory_order_relaxed);
    counters.clients = Counters().clients.load(std::memory_order_relaxed);
    counters.requestRanges = Counters().requestRanges.load(std::memory_order_relaxed);
    counters.sentRanges = Counters().sentRanges.load(std::memory_order_relaxed);
    return counters;
}

std::string DescribeKcDataPlanes()
{
    std::lock_guard<std::mutex> lock(Registry().mutex);
    std::string text;
    for (const std::string &line : Registry().descriptions)
        text += line + "\n";
    return text;
}

} // namespace SPTAG::Kc
