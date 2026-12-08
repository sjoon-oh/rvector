// PQ arena: shared, immutable device copy of the PQ side data that the GPU PQ row selection
// reads, made once at runtime start: code table (VID order), member lists (on-SSD row order) and
// float codebook [subspace][coordinate][centroid]. A posting's row count is its member list length.
// UInt8, Int8 and Float are accepted; integer ADC sums are exact, so order does not matter.
// No CUDA types in the interface; Create and the destructor are in PqArena.cu.
#pragma once

#include "inc/Core/Common.h"

#include <cstdint>
#include <memory>

namespace SPTAG
{
namespace RVECTOR
{
namespace PqSide
{
class PqSideIndex;
} // namespace PqSide

// Device arrays passed by value to kernels (no relocatable device code). Pointers are addresses on
// the arena's device, valid while the arena lives.
struct PqDeviceView
{
    const std::uint8_t *codes = nullptr;
    const std::uint64_t *listOffsets = nullptr;
    const std::int32_t *listVids = nullptr;
    const float *codebook = nullptr;

    std::uint64_t vectorCount = 0;

    // Postings with a member list; valid posting IDs (and route heads) are [0, postingCount).
    std::uint64_t postingCount = 0;

    std::uint32_t subspaces = 0;
    std::uint32_t subDimension = 0;
    std::uint32_t dimension = 0;
};

// Non-copyable owner of the four device arrays, freed by the destructor. Held by shared_ptr (in
// the backend config) so the arrays outlive every kernel that may read them.
class PqArena
{
  public:
    // Fills the copy on `device` synchronously. Throws std::invalid_argument for an unsupported
    // side index and std::runtime_error on CUDA failure or low memory; nothing stays allocated.
    static std::shared_ptr<const PqArena> Create(int device, const PqSide::PqSideIndex &pq);

    ~PqArena();
    PqArena(const PqArena &) = delete;
    PqArena &operator=(const PqArena &) = delete;

    const PqDeviceView &View() const noexcept
    {
        return m_view;
    }

    int Device() const noexcept
    {
        return m_device;
    }

    // Bytes of the four device arrays together.
    std::uint64_t DeviceBytes() const noexcept
    {
        return m_deviceBytes;
    }

    // Wall time of Create's allocations and copies, in ns.
    std::uint64_t UploadNs() const noexcept
    {
        return m_uploadNs;
    }

  private:
    // Defined in PqArena.cu, where Arrays is a complete type.
    PqArena();

    // Device arrays, only declared here to keep CUDA types out; m_view holds the same addresses.
    struct Arrays;

    int m_device = 0;
    PqDeviceView m_view;
    std::uint64_t m_deviceBytes = 0;
    std::uint64_t m_uploadNs = 0;
    std::unique_ptr<Arrays> m_arrays;
};

} // namespace RVECTOR
} // namespace SPTAG
