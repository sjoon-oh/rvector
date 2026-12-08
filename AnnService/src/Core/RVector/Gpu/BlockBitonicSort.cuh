// Block-wide bitonic sort of 64-bit keys in shared memory (head matrix router, GPU PQ row
// selection). No relocatable device code: each sorting .cu includes it at file scope.
#pragma once

#include <cstdint>

namespace SPTAG
{
namespace RVECTOR
{
namespace gpu_block_sort
{

// Smallest power of two >= value (1 for 0 or 1): the padded sort length.
__device__ __forceinline__ std::uint32_t PowerOfTwoAtLeast(std::uint32_t value)
{
    std::uint32_t result = 1;
    while (result < value)
        result <<= 1;
    return result;
}

// Sorts keys[0..count) ascending; `padded` = PowerOfTwoAtLeast(count) and `keys` holds that many
// (the tail gets the largest key). Key is 64-bit unsigned. All threads of the block must call it
// with the same arguments; it ends with a block barrier.
template <typename Key> __device__ void BlockBitonicSort(Key *keys, std::uint32_t count, std::uint32_t padded)
{
    for (std::uint32_t index = count + threadIdx.x; index < padded; index += blockDim.x)
        keys[index] = static_cast<Key>(~0ULL);
    __syncthreads();

    // `size`: merged sequence length; `stride`: pair distance; pairs are (index, index ^ stride).
    for (std::uint32_t size = 2; size <= padded; size <<= 1)
    {
        for (std::uint32_t stride = size >> 1; stride > 0; stride >>= 1)
        {
            for (std::uint32_t index = threadIdx.x; index < padded; index += blockDim.x)
            {
                const std::uint32_t partner = index ^ stride;
                if (partner > index)
                {
                    // Ascending where the `size` bit is clear, descending otherwise.
                    const bool ascending = (index & size) == 0;
                    const Key left = keys[index];
                    const Key right = keys[partner];
                    if ((left > right) == ascending)
                    {
                        keys[index] = right;
                        keys[partner] = left;
                    }
                }
            }

            // Settle this stride before the next one reads it.
            __syncthreads();
        }
    }
}

} // namespace gpu_block_sort
} // namespace RVECTOR
} // namespace SPTAG
