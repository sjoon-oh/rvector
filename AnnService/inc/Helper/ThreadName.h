// Role labels for runtime threads.
//
// Linux stores a thread name ("comm") of at most 15 characters plus the terminating NUL.
// `ps -L`, `top -H` and `pidstat -t` print it, so naming each long-lived runtime thread by
// its role makes per-thread CPU readings attributable. Names are display labels only: they
// are set once at thread start, never read by the program, and a failure to set one is
// ignored. On platforms without pthread_setname_np the helpers do nothing.
//
// Name format used across the project:
//   SetCurrentThreadName("qc-dispatch")     -> "qc-dispatch"     (single thread of a role)
//   SetCurrentThreadName("qc-worker", 7)    -> "qc-worker-07"    (one of several threads)
// The numbered form appends "-%02d", so a prefix should be at most 12 characters long for the
// number to survive the 15-character limit; longer results are truncated at 15 characters.

#ifndef _SPTAG_HELPER_THREADNAME_H_
#define _SPTAG_HELPER_THREADNAME_H_

#include <cstddef>
#include <cstdio>
#include <cstring>

#if defined(__linux__)
#include <pthread.h>
#endif

namespace SPTAG
{
namespace Helper
{

// Longest thread name Linux keeps, without the terminating NUL.
constexpr std::size_t kMaxThreadNameLength = 15;

// Names the calling thread. A null or empty name is ignored and leaves the current name as is;
// a name longer than kMaxThreadNameLength is truncated to its first 15 characters.
inline void SetCurrentThreadName(const char *name) noexcept
{
    if (name == nullptr || name[0] == '\0')
        return;

#if defined(__linux__)
    // Copy into a fixed buffer because pthread_setname_np rejects names longer than 15
    // characters instead of truncating them.
    char buffer[kMaxThreadNameLength + 1];
    std::strncpy(buffer, name, kMaxThreadNameLength);
    buffer[kMaxThreadNameLength] = '\0';

    // The result is deliberately ignored: the name is only a label for monitoring tools.
    (void)pthread_setname_np(pthread_self(), buffer);
#endif
}

// Names the calling thread "<prefix>-<index as two digits>", for example ("qc-worker", 7) ->
// "qc-worker-07". Indices above 99 print with more digits; the result is truncated at 15
// characters like any other name. A null or empty prefix is ignored.
inline void SetCurrentThreadName(const char *prefix, int index) noexcept
{
    if (prefix == nullptr || prefix[0] == '\0')
        return;

    // Formatting into a larger scratch buffer keeps snprintf from truncating the number
    // before SetCurrentThreadName(const char *) applies the 15-character limit.
    char formatted[64];
    std::snprintf(formatted, sizeof(formatted), "%.40s-%02d", prefix, index);
    SetCurrentThreadName(formatted);
}

} // namespace Helper
} // namespace SPTAG

#endif // _SPTAG_HELPER_THREADNAME_H_
