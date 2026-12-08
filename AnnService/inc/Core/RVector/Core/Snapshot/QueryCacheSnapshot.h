// QueryCache snapshot files: the rows of a settled cache in LRU order, and the SPANN index's
// save/load steps. Host values only: per row the representative, radius, postings (ID and
// effective row count, base part first) and seeds (vector and head ID). The unused trust flag and
// trust model fields stay in the version-1 layout (written as 1 and zero, checked, ignored).
// A load re-reads postings from SSD and seed vectors from the head index (SnapshotRestore.h).
//
// A load is refused (the caller then prefills) when
//   1. the file's version differs from kQueryCacheSnapshotVersion,
//   2. the file is damaged or truncated (magic, sizes, limits, FNV-1a checksum),
//   3. an identity fingerprint line differs (index files digest, counts, value type, dimension,
//      or row shape); other lines are only reported unless the load is strict,
//   4. the posting arena is smaller than the rows' saved segment bytes,
//   5. a row does not match the index (CpuEvaluator::PlanSnapshotRestore), or
//   6. the runtime has already served a search.
// A restore that starts and then fails is rolled back, leaving the cache empty.
#pragma once

#include "inc/Core/RVector/Core/Snapshot/SnapshotRestore.h"

#include <cstdint>
#include <string>
#include <vector>

namespace SPTAG
{
namespace RVECTOR
{

class RVectorRuntime;

// Snapshot format version. Raise it only when the layout changes (a field added, removed,
// reordered or resized) or a stored value changes meaning; rule or setting changes keep it and
// show up as differing fingerprint lines. Files of another version are refused.
constexpr std::uint32_t kQueryCacheSnapshotVersion = 1;

// The contents of one snapshot file.
struct QueryCacheSnapshot
{
    // Vector type and dimension of the representatives.
    VectorValueType valueType = VectorValueType::Undefined;
    int dimension = 0;

    std::uint64_t segmentBytes = 0;
    
    // Canonical "key=value" lines; identity lines must match on load, others are reported.
    std::string fingerprint;
    
    // "key=value" lines recorded only (producing code, creation time, memory plan).
    std::string notes;
    
    // The rows, oldest LRU position first.
    std::vector<ControlSnapshotRow> rows;
};

std::string QueryCacheSnapshotFingerprintHex(const std::string &fingerprint);

// Writes `snapshot` to `path`: first to path + ".tmp", then renamed, so a reader never sees a
// partial file. False with `error` on any I/O failure (the temporary file is removed).
bool WriteQueryCacheSnapshot(const std::string &path, const QueryCacheSnapshot &snapshot,
                             std::string &error);

bool ReadQueryCacheSnapshot(const std::string &path, QueryCacheSnapshot &snapshot,
                            std::string &error);

bool ReadQueryCacheSnapshotHeader(const std::string &path, QueryCacheSnapshot &header,
                                  std::string &error);

struct QueryCacheSnapshotDifference
{
    std::string key;
    std::string saved;
    std::string current;
};

// Compares fingerprints by key: identity keys (index and row shape) must match, else false with
// `reason`; other differing keys go to `differences` (saved order, then current-only keys).
bool CompareQueryCacheSnapshotFingerprints(const std::string &saved, const std::string &current,
                                           std::vector<QueryCacheSnapshotDifference> &differences,
                                           std::string &reason);

// Identifies the index a snapshot belongs to; filled by the SPANN index.
struct QueryCacheIndexIdentity
{
    VectorValueType valueType = VectorValueType::Undefined;
    int dimension = 0;
    std::uint64_t vectors = 0;
    std::uint64_t heads = 0;

    // FILEIO index files; their contents are digested, so path and mtime do not matter.
    std::string indexDirectory;
    std::string mappingFile;
    std::string sizesFile;
    std::string checksumFile;

    // PQ side files of the selective read (empty directory without them).
    std::string pqSideDirectory;
    int pqSideSubspaces = 0;
};

// Builds the fingerprint from `identity`, the effective configuration (minus device, observation
// and memory-plan keys) and `prefillProvenance` as "prefill_<line>"; false if digesting fails.
bool MakeQueryCacheSnapshotFingerprint(const QueryCacheIndexIdentity &identity,
                                       const RVectorRuntime &runtime,
                                       const std::string &prefillProvenance, std::string &text,
                                       std::string &error);

// Result of SaveQueryCacheSnapshotFile.
struct QueryCacheSnapshotSaveReport
{
    std::string fingerprintHex;
    std::uint64_t rows = 0;
    std::uint64_t segmentBytes = 0;

    // Settle wait, export and file write.
    double seconds = 0;

    // Failure reason (empty on success).
    std::string reason;
};

// Outcome of LoadQueryCacheSnapshotFile.
enum class QueryCacheSnapshotLoadStatus
{
    // Every row was restored.
    Loaded,

    // Nothing restored (missing, damaged, other version or mismatch); the caller prefills.
    Refused,

    // Restore started, failed and was rolled back; the cache is empty and the caller prefills.
    Failed
};

// Result of LoadQueryCacheSnapshotFile.
struct QueryCacheSnapshotLoadReport
{
    QueryCacheSnapshotLoadStatus status = QueryCacheSnapshotLoadStatus::Refused;
    std::string reason;
    std::string fingerprintHex;

    // Non-identity fingerprint lines that differ; empty for an exact match.
    std::vector<QueryCacheSnapshotDifference> differences;

    std::string savedNotes;
    std::uint64_t rows = 0;
    std::uint64_t published = 0;
    
    // Restore groups (one residency transaction each), read tickets and prepared posting bytes.
    std::uint64_t groups = 0;
    std::uint64_t tickets = 0;
    std::uint64_t preparedBytes = 0;
    
    // Prepared host bytes one group could hold, and whether that budget was automatic.
    std::uint64_t hostBudgetBytes = 0;
    bool hostBudgetAutomatic = false;
    
    // Searches that arrived during the restore and waited for it.
    std::uint64_t searchesWaited = 0;

    double readSeconds = 0;
    double planSeconds = 0;
    double restoreSeconds = 0;
};

// Saves the settled cache to `path`, waiting up to `maxWaitSeconds` for Control to settle.
// False with report.reason on failure (no file written).
bool SaveQueryCacheSnapshotFile(RVectorRuntime &runtime, const QueryCacheIndexIdentity &identity,
                                const std::string &path, const std::string &prefillProvenance,
                                const std::string &notes, double maxWaitSeconds,
                                QueryCacheSnapshotSaveReport &report);

// Loads `path` into the empty cache after the checks at the top of this file.
// `restoreHostBytes` bounds one restore group's prepared host data (0 = automatic); `strict`
// requires every fingerprint line to match. True only when every row was restored.
bool LoadQueryCacheSnapshotFile(RVectorRuntime &runtime, const QueryCacheIndexIdentity &identity,
                                const std::string &path, const std::string &prefillProvenance,
                                std::uint64_t restoreHostBytes, bool strict,
                                QueryCacheSnapshotLoadReport &report);

} // namespace RVECTOR
} // namespace SPTAG
