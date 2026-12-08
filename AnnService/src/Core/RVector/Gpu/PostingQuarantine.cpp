#include "inc/Core/RVector/Gpu/PostingQuarantine.h"

#include <array>
#include <atomic>
#include <limits>
#include <utility>

// Process-wide quarantine of posting owners whose GPU work could not be proven drained.
// Retaining an owner poisons its device so no new service is admitted.
namespace SPTAG
{
namespace RVECTOR
{
namespace
{

// Capacity of the owner table and highest device index + 1.
constexpr std::size_t kOwnerCapacity = 128;
constexpr std::size_t kDeviceCapacity = 64;
constexpr std::size_t kInvalid = static_cast<std::size_t>(-1);

// Entry lifecycle: Free -> Reserved (claimed before initialization) -> Retained (owner kept
// forever). Only Reserved entries can return to Free.
enum class OwnerEntryState
{
    Free,
    Reserved,
    Retained
};

// One owner-table entry. `generation` increases on every reservation so stale handles cannot
// claim a later owner.
struct OwnerEntry
{
    OwnerEntryState state = OwnerEntryState::Free;
    std::uint64_t generation = 0;
    int device = -1;
    void *owner = nullptr;
};

// Process-lifetime storage without owning destructors: retained owners skip CUDA cleanup at exit.
struct DeviceState
{
    std::atomic<bool> poisoned{false};
};

// Process-lifetime state: a spin lock, the owner entries and a poison flag per device.
struct Registry
{
    std::atomic_flag lock = ATOMIC_FLAG_INIT;
    std::array<OwnerEntry, kOwnerCapacity> entries{};
    std::array<DeviceState, kDeviceCapacity> devices{};
};

Registry registry;

// RAII spin lock on the registry (cold paths only).
class RegistryLock
{
  public:
    RegistryLock() noexcept
    {
        while (registry.lock.test_and_set(std::memory_order_acquire))
        {
        }
    }

    ~RegistryLock()
    {
        registry.lock.clear(std::memory_order_release);
    }
};

// True for device indices that fit the table.
bool ValidDevice(int device) noexcept
{
    return device >= 0 && static_cast<std::size_t>(device) < kDeviceCapacity;
}

} // namespace

// A reservation handle is an (entry, generation) pair; destroying it releases an unused entry.
PostingQuarantineReservation::~PostingQuarantineReservation()
{
    Reset();
}

// Moves transfer the entry; the source is left invalid.
PostingQuarantineReservation::PostingQuarantineReservation(
    PostingQuarantineReservation &&other) noexcept
    : m_entry(std::exchange(other.m_entry, kInvalid)),
      m_generation(std::exchange(other.m_generation, 0))
{
}

PostingQuarantineReservation &PostingQuarantineReservation::operator=(PostingQuarantineReservation &&other) noexcept
{
    if (this != &other)
    {
        Reset();
        m_entry = std::exchange(other.m_entry, kInvalid);
        m_generation = std::exchange(other.m_generation, 0);
    }

    return *this;
}

// True while the entry is still Reserved or Retained under the same generation.
bool PostingQuarantineReservation::Valid() const noexcept
{
    RegistryLock lock;
    return m_entry < kOwnerCapacity && registry.entries[m_entry].generation == m_generation &&
           registry.entries[m_entry].state != OwnerEntryState::Free;
}

// Releases the reservation. Reserved entries become Free; Retained entries stay occupied.
void PostingQuarantineReservation::Reset() noexcept
{
    RegistryLock lock;
    if (m_entry < kOwnerCapacity)
    {
        auto &entry = registry.entries[m_entry];

        // Retained owners lack a drain proof, so only Reserved entries return to Free.
        if (entry.generation == m_generation && entry.state == OwnerEntryState::Reserved)
        {
            entry.state = OwnerEntryState::Free;
            entry.device = -1;
        }
    }

    m_entry = kInvalid;
    m_generation = 0;
}

// Claims a free entry for `device` and fills `out`. Fails for an invalid device, an already
// valid `out`, a poisoned device or a full table.
bool ReservePostingOwner(int device, PostingQuarantineReservation &out) noexcept
{
    if (!ValidDevice(device) || out.Valid())
    {
        return false;
    }

    RegistryLock lock;
    if (registry.devices[static_cast<std::size_t>(device)].poisoned.load(std::memory_order_acquire))
    {
        return false;
    }

    // The generation bump stops a moved or stale reservation from claiming a later owner.
    for (std::size_t index = 0; index < kOwnerCapacity; ++index)
    {
        auto &entry = registry.entries[index];
        if (entry.state != OwnerEntryState::Free ||
            entry.generation == (std::numeric_limits<std::uint64_t>::max)())
        {
            continue;
        }

        ++entry.generation;
        entry.state = OwnerEntryState::Reserved;
        entry.device = device;
        entry.owner = nullptr;

        out.m_entry = index;
        out.m_generation = entry.generation;
        return true;
    }

    return false;
}

// Quarantines `owner` in the reserved entry and poisons its device. False for a null owner or a
// stale/free reservation; repeating with the same owner succeeds, a different one is refused.
bool RetainPostingOwner(PostingQuarantineReservation &reservation, void *owner) noexcept
{
    if (!owner)
    {
        return false;
    }

    RegistryLock lock;
    if (reservation.m_entry >= kOwnerCapacity)
    {
        return false;
    }

    auto &entry = registry.entries[reservation.m_entry];
    if (entry.generation != reservation.m_generation || entry.state == OwnerEntryState::Free)
    {
        return false;
    }

    // Never replace the owner whose unproven GPU work is kept.
    if (entry.state == OwnerEntryState::Retained)
    {
        return entry.owner == owner;
    }

    // Keep the whole owner (and all its memory), then poison the device for new services.
    entry.owner = owner;
    entry.state = OwnerEntryState::Retained;
    registry.devices[static_cast<std::size_t>(entry.device)].poisoned.store(
        true, std::memory_order_release);
    return true;
}

// True when the device is poisoned (a retained owner exists) or the index is invalid. Lock-free.
bool PostingDeviceRestartRequired(int device) noexcept
{
    return !ValidDevice(device) ||
           registry.devices[static_cast<std::size_t>(device)].poisoned.load(std::memory_order_acquire);
}

} // namespace RVECTOR
} // namespace SPTAG
