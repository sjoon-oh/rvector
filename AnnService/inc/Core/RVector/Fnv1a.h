// FNV-1a 64-bit hash 
#pragma once

#include <cstddef>
#include <cstdint>

namespace SPTAG
{
namespace RVECTOR
{

// FNV-1a 64 offset basis: the state a new hash starts from.
constexpr std::uint64_t kFnvOffsetBasis = 14695981039346656037ULL;

inline std::uint64_t Fnv1a64(const void *data, std::size_t bytes, std::uint64_t state = kFnvOffsetBasis)
{
    constexpr std::uint64_t prime = 1099511628211ULL;
    const auto *in = static_cast<const unsigned char *>(data);

    // Per byte: xor it into the state, then multiply by the FNV prime (mod 2^64).
    for (std::size_t index = 0; index < bytes; ++index)
    {
        state ^= in[index];
        state *= prime;
    }

    return state;
}

} // namespace RVECTOR
} // namespace SPTAG
