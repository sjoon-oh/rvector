#include "inc/Core/RVector/Core/Promotion/PromotionBudget.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace SPTAG
{
namespace RVECTOR
{

// Effective promotion limits from user options (all zero for a zero-row cache). Throws on
// invalid options or overflow.
PromotionLimits NormalizeQueryCachePromotionLimits(const PromotionLimitRequest &request)
{
    if (!std::isfinite(request.ratio) || request.ratio <= 0.0 || request.ratio > 1.0 || request.preparedRows < 0 ||
        request.captureJobs < 0 || request.backgroundJobs < 0 || request.candidateRows < -1 ||
        request.candidateRows > 65536)
    {
        throw std::invalid_argument("invalid query-cache promotion limits");
    }

    PromotionLimits limits;
    if (request.cacheRows == 0)
    {
        // A disabled cache needs no CPU preparation window.
        return limits;
    }

    if (request.workers == 0 || request.activePerWorker == 0)
    {
        throw std::invalid_argument("promotion CPU window must be positive");
    }

    if (request.workers > std::numeric_limits<std::size_t>::max() / request.activePerWorker)
    {
        throw std::overflow_error("promotion CPU window overflow");
    }

    limits.cpuSearchSlots = request.workers * request.activePerWorker;

    // Rounded double product so 10 * 0.3 gives 3; compare before narrowing; ratio 1 is exact.
    std::size_t requestedRows = request.cacheRows;
    if (request.ratio < 1.0)
    {
        const double scaled = std::floor(static_cast<double>(request.cacheRows) * request.ratio);
        if (scaled < 1.0L)
        {
            requestedRows = 1;
        }
        else if (static_cast<long double>(scaled) < static_cast<long double>(request.cacheRows))
        {
            requestedRows = static_cast<std::size_t>(scaled);
        }
    }

    // Window: ratio * cacheRows (at least 1), at most 4096, optionally capped by preparedRows.
    limits.requestedRows = requestedRows;
    limits.windowRows = std::min<std::size_t>(requestedRows, 4096);

    // Compare in uint64_t before narrowing (safe on 32-bit hosts).
    const auto applyCap = [](std::size_t value, std::int64_t cap) {
        return cap > 0 && static_cast<std::uint64_t>(cap) < value ? static_cast<std::size_t>(cap) : value;
    };

    limits.windowRows = applyCap(limits.windowRows, request.preparedRows);
    limits.clamped = limits.windowRows != requestedRows;

    // Capture jobs <= window and CPU slots. Background default: min(capture, ceil(window / 8),
    // max(1, slots / 4)).
    limits.captureJobs =
        applyCap(std::min(limits.windowRows, limits.cpuSearchSlots), request.captureJobs);

    if (request.backgroundJobs > 0)
    {
        limits.backgroundJobs = applyCap(limits.captureJobs, request.backgroundJobs);
    }
    else
    {
        const std::size_t rowShare = (limits.windowRows + 7) / 8;
        const std::size_t cpuShare = std::max<std::size_t>(1, limits.cpuSearchSlots / 4);
        limits.backgroundJobs = std::min({limits.captureJobs, rowShare, cpuShare});
    }

    // Candidate rows: explicit value, or automatically 2 * windowRows clamped to [256, 65536].
    limits.candidateRows = request.candidateRows == -1
                               ? std::min<std::size_t>(65536, std::max<std::size_t>(256, 2 * limits.windowRows))
                               : static_cast<std::size_t>(request.candidateRows);
    return limits;
}

// Shared state of one budget, held by the budget, every live lease and every ByteOwner, so
// credits can be returned after the budget handle is gone.
struct PromotionBudgetState
{
    explicit PromotionBudgetState(PromotionBudgetConfig value) : config(value)
    {
    }

    const PromotionBudgetConfig config;

    // Non-blocking try-lock serialising admissions; releases never take it.
    std::atomic_flag admissionGate = ATOMIC_FLAG_INIT;

    // Usage gauges: incremented under the gate, decremented by releases on any thread. peak*
    // are written only under the gate.
    std::atomic<std::uint64_t> windowRows{0};
    std::atomic<std::uint64_t> captureJobs{0};
    std::atomic<std::uint64_t> backgroundJobs{0};
    std::atomic<std::uint64_t> segmentBytes{0};

    // Byte limit replacing config.segmentBytes during snapshot restore (0 = configured limit).
    std::atomic<std::uint64_t> segmentByteLimitOverride{0};

    std::atomic<std::uint64_t> peakWindowRows{0};
    std::atomic<std::uint64_t> peakCaptureJobs{0};
    std::atomic<std::uint64_t> peakSegmentBytes{0};

    // Granted admissions, and admissions refused by a busy gate.
    std::atomic<std::uint64_t> acquiredBackground{0};
    std::atomic<std::uint64_t> deniedContention{0};
};

namespace
{

// RAII try-lock on admissionGate; never waits, `operator bool` tells whether it was obtained.
class AdmissionGate
{
  public:
    explicit AdmissionGate(PromotionBudgetState &state) noexcept
        : m_state(state), m_acquired(!state.admissionGate.test_and_set(std::memory_order_acquire))
    {
    }

    ~AdmissionGate()
    {
        if (m_acquired)
        {
            m_state.admissionGate.clear(std::memory_order_release);
        }
    }

    explicit operator bool() const noexcept
    {
        return m_acquired;
    }

  private:
    PromotionBudgetState &m_state;
    bool m_acquired;
};

// Returns `bytes` of segment credit when its last shared owner is released (from SplitBytes).
struct ByteOwner
{
    ByteOwner(std::shared_ptr<PromotionBudgetState> ledger, std::uint64_t charge)
        : state(std::move(ledger)), bytes(charge)
    {
    }

    ~ByteOwner()
    {
        state->segmentBytes.fetch_sub(bytes, std::memory_order_relaxed);
    }

    std::shared_ptr<PromotionBudgetState> state;
    std::uint64_t bytes;
};

// Adds `amount` to a usage gauge and updates its peak.
void AddCharge(std::atomic<std::uint64_t> &current, std::atomic<std::uint64_t> &peak, std::uint64_t amount) noexcept
{
    const std::uint64_t value = current.fetch_add(amount, std::memory_order_relaxed) + amount;

    // Admissions are serialized and releases only decrease, so the peak has a single writer.
    if (value > peak.load(std::memory_order_relaxed))
    {
        peak.store(value, std::memory_order_relaxed);
    }
}

} // namespace

// Destructor and move-assignment release whatever the lease holds; a moved-from lease is empty.
PromotionLease::~PromotionLease()
{
    Complete();
}

PromotionLease::PromotionLease(PromotionLease &&other) noexcept
    : m_state(std::move(other.m_state)), m_unsplitBytes(other.m_unsplitBytes), m_window(other.m_window),
      m_capture(other.m_capture), m_background(other.m_background)
{
    other.m_unsplitBytes = 0;
    other.m_window = false;
    other.m_capture = false;
    other.m_background = false;
}

PromotionLease &PromotionLease::operator=(PromotionLease &&other) noexcept
{
    if (this != &other)
    {
        Complete();

        m_state = std::move(other.m_state);
        m_unsplitBytes = other.m_unsplitBytes;
        m_window = other.m_window;
        m_capture = other.m_capture;
        m_background = other.m_background;

        other.m_unsplitBytes = 0;
        other.m_window = false;
        other.m_capture = false;
        other.m_background = false;
    }

    return *this;
}

PromotionLease::operator bool() const noexcept
{
    return static_cast<bool>(m_state);
}

// Returns the capture-job credit (and the background-job credit if held).
void PromotionLease::ReleaseCapture() noexcept
{
    if (!m_state || !m_capture)
    {
        return;
    }

    if (m_background)
    {
        m_state->backgroundJobs.fetch_sub(1, std::memory_order_relaxed);
        m_background = false;
    }

    m_state->captureJobs.fetch_sub(1, std::memory_order_relaxed);
    m_capture = false;
}

// Returns the window-row credit only.
void PromotionLease::ReleaseWindow() noexcept
{
    if (!m_state || !m_window)
    {
        return;
    }

    // Byte owners stay live: a prepared Demand result may still own bytes.
    m_state->windowRows.fetch_sub(1, std::memory_order_relaxed);
    m_window = false;
}

// Returns every credit still held (capture, window, unsplit bytes); the lease is then empty.
void PromotionLease::Complete() noexcept
{
    if (!m_state)
    {
        return;
    }

    ReleaseCapture();
    ReleaseWindow();
    m_state->segmentBytes.fetch_sub(m_unsplitBytes, std::memory_order_relaxed);
    m_unsplitBytes = 0;
    m_state.reset();
}

// Moves `bytes` of segment credit into a shared owner; throws above the unsplit amount.
std::shared_ptr<const void> PromotionLease::SplitBytes(std::uint64_t bytes)
{
    if (!m_state || bytes > m_unsplitBytes)
    {
        throw std::invalid_argument("promotion byte split exceeds attached reservation");
    }

    if (bytes == 0)
    {
        return {};
    }

    // Allocate first: on failure all bytes stay with this lease.
    auto owner = std::make_shared<ByteOwner>(m_state, bytes);
    m_unsplitBytes -= bytes;
    return owner;
}

PromotionBudget::PromotionBudget(PromotionBudgetConfig config)
    : m_state(std::make_shared<PromotionBudgetState>(config))
{
}

// Takes one window row, capture job, background job and `bytes` of segment credit into `out`
// atomically, without blocking. Returns Acquired or the denial reason.
PromotionAdmission PromotionBudget::TryAcquire(std::uint64_t bytes,
                                                                   PromotionLease &out) noexcept
{
    auto &state = *m_state;
    const PromotionBudgetConfig &config = state.config;

    if (out || bytes == 0)
    {
        return PromotionAdmission::InvalidInput;
    }

    if (config.windowRows == 0 || config.captureJobs == 0 || config.segmentBytes == 0)
    {
        return PromotionAdmission::Disabled;
    }

    // The configured byte limit, or the snapshot restore's while it runs.
    const std::uint64_t limitOverride =
        state.segmentByteLimitOverride.load(std::memory_order_acquire);
    const std::uint64_t byteLimit = limitOverride ? limitOverride : config.segmentBytes;
    if (bytes > byteLimit)
    {
        return PromotionAdmission::TooLarge;
    }

    AdmissionGate gate(state);
    if (!gate)
    {
        // The only counted denial.
        state.deniedContention.fetch_add(1, std::memory_order_relaxed);
        return PromotionAdmission::Contention;
    }

    // Racing releases only make a refusal conservative; no admission can add while gated.
    const std::uint64_t rows = state.windowRows.load(std::memory_order_relaxed);
    const std::uint64_t captures = state.captureJobs.load(std::memory_order_relaxed);
    const std::uint64_t backgrounds = state.backgroundJobs.load(std::memory_order_relaxed);
    const std::uint64_t usedBytes = state.segmentBytes.load(std::memory_order_relaxed);

    if (rows >= config.windowRows)
    {
        return PromotionAdmission::WindowLimit;
    }

    if (captures >= config.captureJobs)
    {
        return PromotionAdmission::CaptureLimit;
    }

    if (backgrounds >= config.backgroundJobs)
    {
        return PromotionAdmission::BackgroundLimit;
    }

    // A lowered limit may lie below the bytes still charged; then nothing is admitted.
    if (usedBytes > byteLimit || bytes > byteLimit - usedBytes)
    {
        return PromotionAdmission::ByteLimit;
    }

    // Charge all resources and fill the lease.
    AddCharge(state.windowRows, state.peakWindowRows, 1);
    AddCharge(state.captureJobs, state.peakCaptureJobs, 1);
    state.backgroundJobs.fetch_add(1, std::memory_order_relaxed);
    AddCharge(state.segmentBytes, state.peakSegmentBytes, bytes);
    state.acquiredBackground.fetch_add(1, std::memory_order_relaxed);

    out.m_state = m_state;
    out.m_unsplitBytes = bytes;
    out.m_window = true;
    out.m_capture = true;
    out.m_background = true;
    return PromotionAdmission::Acquired;
}

// Copies all counters with relaxed loads; not a consistent instant.
PromotionBudgetStats PromotionBudget::Snapshot() const noexcept
{
    PromotionBudgetStats stats;
#define SPTAG_PROMOTION_SNAPSHOT(field) stats.field = m_state->field.load(std::memory_order_relaxed)
    SPTAG_PROMOTION_SNAPSHOT(windowRows);
    SPTAG_PROMOTION_SNAPSHOT(captureJobs);
    SPTAG_PROMOTION_SNAPSHOT(backgroundJobs);
    SPTAG_PROMOTION_SNAPSHOT(segmentBytes);
    SPTAG_PROMOTION_SNAPSHOT(peakWindowRows);
    SPTAG_PROMOTION_SNAPSHOT(peakCaptureJobs);
    SPTAG_PROMOTION_SNAPSHOT(peakSegmentBytes);
    SPTAG_PROMOTION_SNAPSHOT(acquiredBackground);
    SPTAG_PROMOTION_SNAPSHOT(deniedContention);
#undef SPTAG_PROMOTION_SNAPSHOT
    return stats;
}

void PromotionBudget::SetSegmentByteLimit(std::uint64_t bytes) noexcept
{
    // Release pairs with TryAcquire's acquire load.
    m_state->segmentByteLimitOverride.store(bytes, std::memory_order_release);
}

} // namespace RVECTOR
} // namespace SPTAG
