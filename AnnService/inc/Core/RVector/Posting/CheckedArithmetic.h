// Overflow-checked unsigned 64-bit arithmetic shared by the posting decoders, the QueryCache
// control plane and service, the runtime budget, the quality policy, the residency ledger and the
// GPU resident backend.

#pragma once

#include <cstdint>
#include <limits>

namespace SPTAG
{
namespace RVECTOR
{

// Overflow-checked left + right; returns false (result untouched) on overflow.
inline bool CheckedPostingAdd(std::uint64_t left, std::uint64_t right, std::uint64_t &result)
{
    // The sum fits exactly when right <= max - left (the boundary max itself is accepted).
    if (right > (std::numeric_limits<std::uint64_t>::max)() - left)
    {
        return false;
    }

    result = left + right;
    return true;
}

// Overflow-checked left * right; returns false (result untouched) on overflow.
inline bool CheckedPostingMultiply(std::uint64_t left, std::uint64_t right, std::uint64_t &result)
{
    // A zero factor never overflows; otherwise the product fits when right <= max / left.
    if (left != 0 && right > (std::numeric_limits<std::uint64_t>::max)() / left)
    {
        return false;
    }

    result = left * right;
    return true;
}

// left + right, or throws Exception(message) on overflow. Exception must be constructible from
// a const char * (every <stdexcept> type is).
template <class Exception>
inline std::uint64_t CheckedAddOrThrow(std::uint64_t left, std::uint64_t right, const char *message)
{
    std::uint64_t result = 0;
    if (!CheckedPostingAdd(left, right, result))
    {
        throw Exception(message);
    }

    return result;
}

// left * right, or throws Exception(message) on overflow.
template <class Exception>
inline std::uint64_t CheckedMultiplyOrThrow(std::uint64_t left, std::uint64_t right, const char *message)
{
    std::uint64_t result = 0;
    if (!CheckedPostingMultiply(left, right, result))
    {
        throw Exception(message);
    }

    return result;
}

} // namespace RVECTOR
} // namespace SPTAG
