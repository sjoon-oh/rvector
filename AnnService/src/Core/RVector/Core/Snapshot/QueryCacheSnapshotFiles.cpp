// QueryCache snapshot fingerprint, and save and load on top of a running runtime.
#include "inc/Core/RVector/Core/Snapshot/QueryCacheSnapshot.h"

#include "inc/Core/RVector/Core/Runtime.h"
#include "inc/Core/RVector/PqSide/PqSideFiles.h"

#include <chrono>
#include <cstdio>
#include <ctime>
#include <set>
#include <sstream>

namespace SPTAG
{
namespace RVECTOR
{
namespace
{

// Prefix of every effective configuration line.
constexpr const char *kEffectiveConfigPrefix = "QueryCache effective config:";

// Configuration keys kept out of the fingerprint (recorded in the notes): device numbers,
// observation switches, and GPU memory plan sizes that vary per run (a load checks the posting
// arena size instead).
const std::set<std::string> kExcludedConfigKeys = {
    "service_device",
    "gpu_device",
    "control_residency_device",
    "service_observation",
    "gpu_observation",
    "control_observation",
    "control_residency_observation",
    "service_captureStageTiming",
    "gpu_captureStageTiming",
    "service_cpuPipelineStats",
    "runtime_totalDeviceBudgetBytes",
    "gpu_deviceBudgetBytes",
    "control_residency_postingArenaBytes",
    "control_residency_metadataBytes",
    "control_residency_cacheBytes",
    "control_residency_retiredBytes",
    "control_residency_postingArenaLeaseCapacity",
};

// Splits effective configuration lines into "key=value" tokens (printed order), sorted into
// fingerprint (`kept`) and recorded-only (`excluded`) parts.
void SplitEffectiveConfig(const std::string &lines, std::vector<std::string> &kept,
                          std::vector<std::string> &excluded)
{
    std::istringstream input(lines);
    std::string line;

    while (std::getline(input, line))
    {
        // Each line is "<prefix> token token ...".
        const std::size_t prefix = line.find(kEffectiveConfigPrefix);
        if (prefix == std::string::npos)
            continue;

        std::istringstream tokens(line.substr(prefix + std::string(kEffectiveConfigPrefix).size()));
        std::string token;
        while (tokens >> token)
        {
            const std::size_t equals = token.find('=');
            if (equals == std::string::npos)
                continue;
            if (kExcludedConfigKeys.count(token.substr(0, equals)))
                excluded.push_back(token);
            else
                kept.push_back(token);
        }
    }
}

// First differing line as "saved ... / current ..."; empty stands for a missing line.
std::string FirstDifference(const std::string &saved, const std::string &current)
{
    std::istringstream left(saved);
    std::istringstream right(current);
    std::string leftLine;
    std::string rightLine;

    for (;;)
    {
        const bool leftMore = static_cast<bool>(std::getline(left, leftLine));
        const bool rightMore = static_cast<bool>(std::getline(right, rightLine));
        if (!leftMore && !rightMore)
            return "no line differs";
        if (!leftMore)
            leftLine.clear();
        if (!rightMore)
            rightLine.clear();
        if (leftLine != rightLine)
            return "saved '" + leftLine + "' / current '" + rightLine + "'";
    }
}

double SecondsSince(std::chrono::steady_clock::time_point start)
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

// Fingerprint keys that must be equal for a load: the index (index_*) and the row shape (route
// length H, posting limit P, row cut, segment size, radius policy). Other keys are only reported.
const std::set<std::string> kIdentityKeys = {
    "index_value_type",        "index_dimension",         "index_vectors",
    "index_heads",             "index_files_digest",      "cpu_searchInternalResultNum",
    "gpu_maxCandidatesPerRow", "cpu_rowHeadLimit",        "cpu_segmentBytes",
    "control_radiusPolicy"};

// A fingerprint's "key=value" lines as ordered pairs; repeated keys all count.
std::vector<std::pair<std::string, std::string>> FingerprintEntries(const std::string &text)
{
    std::vector<std::pair<std::string, std::string>> entries;
    std::istringstream lines(text);
    std::string line;

    while (std::getline(lines, line))
    {
        if (line.empty())
            continue;

        const auto equals = line.find('=');
        if (equals == std::string::npos)
            entries.emplace_back(line, std::string());
        else
            entries.emplace_back(line.substr(0, equals), line.substr(equals + 1));
    }

    return entries;
}

// Every value of `key`, in order (empty when missing).
std::vector<std::string> ValuesOf(const std::vector<std::pair<std::string, std::string>> &entries,
                                  const std::string &key)
{
    std::vector<std::string> values;
    for (const auto &entry : entries)
        if (entry.first == key)
            values.push_back(entry.second);
    return values;
}

// Values joined by ',' for a report line.
std::string JoinValues(const std::vector<std::string> &values)
{
    std::string joined;
    for (const auto &value : values)
        joined += (joined.empty() ? "" : ",") + value;
    return joined;
}

} // namespace

bool CompareQueryCacheSnapshotFingerprints(const std::string &saved, const std::string &current,
                                           std::vector<QueryCacheSnapshotDifference> &differences,
                                           std::string &reason)
{
    const auto savedEntries = FingerprintEntries(saved);
    const auto currentEntries = FingerprintEntries(current);

    // Phase 1: identity keys; a key missing on one side is a difference.
    for (const auto &key : kIdentityKeys)
    {
        const auto savedValues = ValuesOf(savedEntries, key);
        const auto currentValues = ValuesOf(currentEntries, key);
        if (savedValues != currentValues)
        {
            reason = "identity differs: " + key + " saved '" + JoinValues(savedValues) +
                     "' / current '" + JoinValues(currentValues) + "'";
            return false;
        }
    }

    // Phase 2: other keys, in saved order, then keys only the current fingerprint has.
    std::set<std::string> visited;
    std::vector<QueryCacheSnapshotDifference> found;

    for (const auto &entry : savedEntries)
    {
        if (kIdentityKeys.count(entry.first) || !visited.insert(entry.first).second)
            continue;

        const auto savedValues = ValuesOf(savedEntries, entry.first);
        const auto currentValues = ValuesOf(currentEntries, entry.first);
        if (savedValues != currentValues)
            found.push_back({entry.first, JoinValues(savedValues), JoinValues(currentValues)});
    }

    for (const auto &entry : currentEntries)
    {
        if (kIdentityKeys.count(entry.first) || !visited.insert(entry.first).second)
            continue;
        found.push_back(
            {entry.first, std::string(), JoinValues(ValuesOf(currentEntries, entry.first))});
    }

    differences.insert(differences.end(), found.begin(), found.end());
    return true;
}

bool MakeQueryCacheSnapshotFingerprint(const QueryCacheIndexIdentity &identity,
                                       const RVectorRuntime &runtime,
                                       const std::string &prefillProvenance, std::string &text,
                                       std::string &error)
{
    // Index identity: digest of the FILEIO size and checksum files, independent of path and time.
    std::uint64_t digest = 0;
    const PqSide::FileIoIndexFiles files =
        PqSide::IndexFilesIn(identity.indexDirectory, identity.mappingFile, identity.sizesFile,
                             identity.checksumFile);
    if (PqSide::DigestIndexFiles(files, digest, error) != ErrorCode::Success)
    {
        error = "index files: " + error;
        return false;
    }

    char digestText[17];
    std::snprintf(digestText, sizeof(digestText), "%016llx",
                  static_cast<unsigned long long>(digest));

    // One "key=value" per line: version, index, PQ side files, configuration, prefill provenance.
    std::ostringstream out;
    out << "snapshot_version=" << kQueryCacheSnapshotVersion << '\n';
    out << "index_value_type=" << int(identity.valueType) << '\n';
    out << "index_dimension=" << identity.dimension << '\n';
    out << "index_vectors=" << identity.vectors << '\n';
    out << "index_heads=" << identity.heads << '\n';
    out << "index_files_digest=" << digestText << '\n';
    out << "pq_side_directory=" << identity.pqSideDirectory << '\n';
    out << "pq_side_subspaces=" << identity.pqSideSubspaces << '\n';

    std::vector<std::string> kept;
    std::vector<std::string> excluded;
    SplitEffectiveConfig(runtime.EffectiveConfigText(), kept, excluded);
    for (const auto &token : kept)
        out << token << '\n';

    std::istringstream provenance(prefillProvenance);
    std::string line;
    while (std::getline(provenance, line))
        if (!line.empty())
            out << "prefill_" << line << '\n';

    text = out.str();
    return true;
}

bool SaveQueryCacheSnapshotFile(RVectorRuntime &runtime, const QueryCacheIndexIdentity &identity,
                                const std::string &path, const std::string &prefillProvenance,
                                const std::string &notes, double maxWaitSeconds,
                                QueryCacheSnapshotSaveReport &report)
{
    const auto start = std::chrono::steady_clock::now();
    report = QueryCacheSnapshotSaveReport{};

    // Phase 1: fingerprint.
    QueryCacheSnapshot snapshot;
    snapshot.valueType = identity.valueType;
    snapshot.dimension = identity.dimension;

    if (!MakeQueryCacheSnapshotFingerprint(identity, runtime, prefillProvenance,
                                           snapshot.fingerprint, report.reason))
        return false;
    report.fingerprintHex = QueryCacheSnapshotFingerprintHex(snapshot.fingerprint);

    // Phase 2: the rows, once Control has settled.
    if (runtime.ExportQueryCacheSnapshot(snapshot.rows, snapshot.segmentBytes, maxWaitSeconds,
                                         report.reason) != ErrorCode::Success)
        return false;

    // Phase 3: notes (recorded only): caller lines, save facts, excluded configuration values.
    std::ostringstream recorded;
    recorded << notes;
    if (!notes.empty() && notes.back() != '\n')
        recorded << '\n';

    recorded << "saved_unix_time=" << std::time(nullptr) << '\n';
    recorded << "saved_rows=" << snapshot.rows.size() << '\n';
    recorded << "saved_segment_bytes=" << snapshot.segmentBytes << '\n';
    recorded << "saved_posting_arena_bytes=" << runtime.PostingArenaCapacity() << '\n';

    std::vector<std::string> kept;
    std::vector<std::string> excluded;
    SplitEffectiveConfig(runtime.EffectiveConfigText(), kept, excluded);
    for (const auto &token : excluded)
        recorded << "saved_" << token << '\n';
    snapshot.notes = recorded.str();

    // Phase 4: write the file.
    if (!WriteQueryCacheSnapshot(path, snapshot, report.reason))
        return false;

    report.rows = snapshot.rows.size();
    report.segmentBytes = snapshot.segmentBytes;
    report.seconds = SecondsSince(start);
    return true;
}

bool LoadQueryCacheSnapshotFile(RVectorRuntime &runtime, const QueryCacheIndexIdentity &identity,
                                const std::string &path, const std::string &prefillProvenance,
                                std::uint64_t restoreHostBytes, bool strict,
                                QueryCacheSnapshotLoadReport &report)
{
    report = QueryCacheSnapshotLoadReport{};
    report.status = QueryCacheSnapshotLoadStatus::Refused;

    // Phase 1: current fingerprint (reported even when the load is refused).
    std::string current;
    if (!MakeQueryCacheSnapshotFingerprint(identity, runtime, prefillProvenance, current,
                                           report.reason))
        return false;
    report.fingerprintHex = QueryCacheSnapshotFingerprintHex(current);

    // Phase 2: read the file (version, damage, truncation).
    const auto readStart = std::chrono::steady_clock::now();
    QueryCacheSnapshot snapshot;
    if (!ReadQueryCacheSnapshot(path, snapshot, report.reason))
        return false;

    report.readSeconds = SecondsSince(readStart);
    report.savedNotes = snapshot.notes;
    report.rows = snapshot.rows.size();

    // Phase 3: identity lines must match (every line when strict); rows must fit the arena.
    if (snapshot.valueType != identity.valueType || snapshot.dimension != identity.dimension)
    {
        report.reason = "vector type or dimension differs";
        return false;
    }

    if (!CompareQueryCacheSnapshotFingerprints(snapshot.fingerprint, current, report.differences,
                                               report.reason))
        return false;

    if (strict && snapshot.fingerprint != current)
    {
        report.reason = "fingerprint differs (strict): " +
                        FirstDifference(snapshot.fingerprint, current);
        return false;
    }

    if (runtime.PostingArenaCapacity() < snapshot.segmentBytes)
    {
        report.reason = "posting arena " + std::to_string(runtime.PostingArenaCapacity()) +
                        " bytes is smaller than the saved rows (" +
                        std::to_string(snapshot.segmentBytes) + " bytes)";
        return false;
    }

    // Phase 4: restore; refused before publishing on a row mismatch or a runtime that served
    // searches, rolled back to an empty cache on a later failure.
    SnapshotImportReport restore;
    const ErrorCode status = runtime.ImportQueryCacheSnapshot(snapshot.rows, restoreHostBytes,
                                                              restore);

    report.reason = restore.reason;
    report.published = restore.published;
    report.groups = restore.groups;
    report.tickets = restore.tickets;
    report.preparedBytes = restore.preparedBytes;
    report.hostBudgetBytes = restore.hostBudgetBytes;
    report.hostBudgetAutomatic = restore.hostBudgetAutomatic;
    report.searchesWaited = restore.searchesWaited;
    report.planSeconds = restore.planSeconds;
    report.restoreSeconds = restore.seconds;

    if (restore.refused)
        return false;
    report.status = status == ErrorCode::Success ? QueryCacheSnapshotLoadStatus::Loaded
                                                 : QueryCacheSnapshotLoadStatus::Failed;
    return status == ErrorCode::Success;
}

} // namespace RVECTOR
} // namespace SPTAG
