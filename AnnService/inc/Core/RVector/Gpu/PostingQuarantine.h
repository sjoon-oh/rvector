// Process-wide quarantine of posting owners whose async GPU/IO work was not proven drained; a
// retained owner lives until process exit and marks its device for restart. No CUDA calls here.
#pragma once

#include <cstddef>
#include <cstdint>

namespace SPTAG
{
namespace RVECTOR
{

// Shutdown state: drain proofs, quarantine and restart flags; cudaError 0 = none.
struct PostingShutdownReport
{
    bool admissionStopped = false;
    bool cpuDrained = false;
    bool ioDrained = false;
    bool computeDrainProven = false;
    bool uploadDrainProven = false;

    bool ownershipRetained = false;
    bool restartRequired = false;

    int device = -1;
    int cudaError = 0;
    char diagnostic[256]{};

    bool SafeToDestroy() const noexcept
    {
        // Every async owner must prove retirement; a poisoned device always forces retention.
        return cpuDrained && ioDrained && computeDrainProven && uploadDrainProven && !restartRequired;
    }
};

// Move-only owner-entry handle; frees the entry on destruction unless its owner was retained.
class PostingQuarantineReservation
{
  public:
    PostingQuarantineReservation() noexcept = default;
    ~PostingQuarantineReservation();
    PostingQuarantineReservation(PostingQuarantineReservation &&other) noexcept;
    PostingQuarantineReservation &operator=(PostingQuarantineReservation &&other) noexcept;
    PostingQuarantineReservation(const PostingQuarantineReservation &) = delete;
    PostingQuarantineReservation &operator=(const PostingQuarantineReservation &) = delete;

    // True while reserved or retained under this handle's generation.
    bool Valid() const noexcept;

    // Releases an unused reservation; a retained entry stays occupied.
    void Reset() noexcept;

  private:
    friend bool ReservePostingOwner(int, PostingQuarantineReservation &) noexcept;
    friend bool RetainPostingOwner(PostingQuarantineReservation &, void *) noexcept;

    // Index in the owner table (-1 when empty).
    std::size_t m_entry = static_cast<std::size_t>(-1);

    // Generation at reservation; stale handles never match a later owner.
    std::uint64_t m_generation = 0;
};

// Call before any CUDA owner allocation; false (full or poisoned device) means do not proceed.
bool ReservePostingOwner(int device, PostingQuarantineReservation &out) noexcept;

// Commits an owned execution tree without allocating; keeps a raw pointer, so the caller must
// release its unique_ptr. Retained entries are never deleted or recycled in-process.
bool RetainPostingOwner(PostingQuarantineReservation &reservation, void *owner) noexcept;

// True when a retained owner poisoned the device (or the index is invalid). Lock-free.
bool PostingDeviceRestartRequired(int device) noexcept;

} // namespace RVECTOR
} // namespace SPTAG
