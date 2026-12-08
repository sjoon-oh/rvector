// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// SkewWorkload.h: reading side of the similarity-skew workload family (format_version 3, written by
// semantic-vdb-workload) and the recall arithmetic of the search driver SkewSearchWorkload.
//
// Everything here is header-only and free of index and GPU code.
//
// Conventions of the files this header reads:
//   vector files   *.u8bin / *.i8bin / *.fbin : [uint32 rows][uint32 dim] + row-major elements
//                  (one byte for u8bin and i8bin, four-byte float32 for fbin)
//   truth tables   *.bin             : [uint32 rows][uint32 k] + int32 ids[rows*k] + float
//   dists[rows*k]
// Ids in a truth table are base row numbers: base row i has id i (the index holds exactly the
// base set, so its vector ids are the same numbers).
#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace SkewWorkload
{

namespace fs = std::filesystem;

// Throws std::runtime_error(message) when the condition does not hold.
inline void Check(bool condition, const std::string &message)
{
    if (!condition)
        throw std::runtime_error(message);
}

struct Matrix
{
    std::uint32_t rows = 0;
    std::uint32_t dim = 0;
    std::uint32_t elementBytes = 1;
    std::vector<std::uint8_t> data;

    // First byte of row `row`: rows are dim * elementBytes bytes apart.
    const std::uint8_t *Row(std::size_t row) const
    {
        return data.data() + row * dim * elementBytes;
    }
};

// Element width of a vector file, from its suffix (the generator's naming: .u8bin, .i8bin, .fbin).
inline std::uint32_t VectorElementBytes(const fs::path &path)
{
    const auto suffix = path.extension().string();
    if (suffix == ".u8bin" || suffix == ".i8bin")
        return 1;
    Check(suffix == ".fbin", "Unsupported vector file suffix of " + path.string());
    return 4;
}

inline Matrix ReadMatrixRows(const fs::path &path, std::uint64_t firstRow, std::uint64_t rowCount)
{
    std::ifstream input(path, std::ios::binary);
    Check(input.good(), "Cannot open " + path.string());
    
    std::uint32_t header[2] = {0, 0};
    input.read(reinterpret_cast<char *>(header), sizeof(header));
    
    Check(input.good(), "Truncated header of " + path.string());
    Check(header[1] > 0, "Zero dimension in " + path.string());
    Check(firstRow + rowCount <= header[0], "Row range beyond the end of " + path.string());
    
    const std::uint32_t elementBytes = VectorElementBytes(path);
    const std::uint64_t rowBytes = std::uint64_t(header[1]) * elementBytes;
    const std::uint64_t expectedBytes = 8 + std::uint64_t(header[0]) * rowBytes;
    Check(fs::file_size(path) == expectedBytes, "Unexpected size of " + path.string());

    Matrix matrix;
    matrix.rows = static_cast<std::uint32_t>(rowCount);
    matrix.dim = header[1];
    matrix.elementBytes = elementBytes;
    matrix.data.resize(std::size_t(rowCount * rowBytes));
    
    // The byte offset of row r is the 8-byte header plus r rows of dim * elementBytes bytes.
    input.seekg(static_cast<std::streamoff>(8 + firstRow * rowBytes));
    input.read(reinterpret_cast<char *>(matrix.data.data()),
               static_cast<std::streamsize>(matrix.data.size()));
    Check(input.good() || matrix.data.empty(), "Truncated matrix " + path.string());
    
    return matrix;
}

// Reads a whole vector file.
inline Matrix ReadMatrix(const fs::path &path)
{
    std::ifstream input(path, std::ios::binary);
    Check(input.good(), "Cannot open " + path.string());
    
    std::uint32_t rows = 0;
    input.read(reinterpret_cast<char *>(&rows), sizeof(rows));
    Check(input.good(), "Truncated header of " + path.string());
    
    input.close();
    return ReadMatrixRows(path, 0, rows);
}

// A truth table: for every query row the k nearest global ids and their squared distances.
struct Truth
{
    std::uint32_t rows = 0;
    std::uint32_t k = 0;
    std::vector<std::int32_t> ids; // rows * k, nearest first, ties by smaller id
    std::vector<float> distances;  // rows * k, same layout
};

inline Truth ReadTruth(const fs::path &path)
{
    std::ifstream input(path, std::ios::binary);
    Check(input.good(), "Cannot open " + path.string());

    Truth truth;
    input.read(reinterpret_cast<char *>(&truth.rows), sizeof(truth.rows));
    input.read(reinterpret_cast<char *>(&truth.k), sizeof(truth.k));
    Check(input.good(), "Truncated header of " + path.string());

    const std::uint64_t cells = std::uint64_t(truth.rows) * truth.k;

    // The size must match exactly: header + ids + distances.
    Check(fs::file_size(path) == 8 + cells * 8, "Unexpected size of " + path.string());

    truth.ids.resize(static_cast<std::size_t>(cells));
    truth.distances.resize(static_cast<std::size_t>(cells));
    
    input.read(reinterpret_cast<char *>(truth.ids.data()), static_cast<std::streamsize>(cells * 4));
    input.read(reinterpret_cast<char *>(truth.distances.data()),
               static_cast<std::streamsize>(cells * 4));

    Check(input.good() || cells == 0, "Truncated truth table " + path.string());
    return truth;
}

// File names

// "step_00007" + suffix, with the zero padding the generator uses (five digits, 1-based steps).
inline std::string StepFile(int step, const std::string &suffix)
{
    char name[48];
    std::snprintf(name, sizeof(name), "step_%05d", step);
    return std::string(name) + suffix;
}

// File suffix of a vector file for the manifest's dtype ("uint8", "int8" or "float32").
inline std::string VectorSuffix(const std::string &dtype)
{
    if (dtype == "uint8")
        return ".u8bin";
    if (dtype == "int8")
        return ".i8bin";
    Check(dtype == "float32", "Unsupported dtype " + dtype);
    return ".fbin";
}

// A small JSON reader
struct Json
{
    enum class Type
    {
        Null,
        Bool,
        Number,
        String,
        Array,
        Object
    };

    Type type = Type::Null;
    bool boolean = false;
    double number = 0;

    std::string text;
    std::vector<Json> items;                           // array elements
    std::vector<std::pair<std::string, Json>> members; // object members in file order

    const Json *Find(const std::string &key) const
    {
        for (const auto &member : members)
            if (member.first == key)
                return &member.second;
        return nullptr;
    }

    const Json &At(const std::string &key) const
    {
        Check(type == Type::Object, "Expected an object while looking for \"" + key + "\"");
        const Json *found = Find(key);
        Check(found != nullptr, "Missing key \"" + key + "\"");
        return *found;
    }

    // A non-negative integral number.
    std::uint64_t AsUnsigned(const std::string &what) const
    {
        Check(type == Type::Number && number >= 0 &&
                  number == static_cast<double>(static_cast<std::uint64_t>(number)),
              "Expected a non-negative integer for " + what);
        return static_cast<std::uint64_t>(number);
    }

    const std::string &AsString(const std::string &what) const
    {
        Check(type == Type::String, "Expected a string for " + what);
        return text;
    }

    const std::vector<Json> &AsArray(const std::string &what) const
    {
        Check(type == Type::Array, "Expected an array for " + what);
        return items;
    }
};

namespace detail
{

class JsonParser
{
  public:
    explicit JsonParser(const std::string &source) : m_source(source)
    {
    }

    Json ParseDocument()
    {
        Json value = ParseValue(0);
        SkipSpace();
        Check(m_position == m_source.size(), Where("Trailing characters after the document"));
        return value;
    }

  private:
    static constexpr int kMaxDepth = 64;

    std::string Where(const std::string &message) const
    {
        return message + " at offset " + std::to_string(m_position);
    }

    void SkipSpace()
    {
        while (m_position < m_source.size() &&
               (m_source[m_position] == ' ' || m_source[m_position] == '\n' ||
                m_source[m_position] == '\t' || m_source[m_position] == '\r'))
            ++m_position;
    }

    char Peek()
    {
        SkipSpace();
        Check(m_position < m_source.size(), Where("Unexpected end of the document"));
        return m_source[m_position];
    }

    void Expect(char expected)
    {
        Check(Peek() == expected, Where(std::string("Expected '") + expected + "'"));
        ++m_position;
    }

    bool ConsumeWord(const char *word)
    {
        const std::string text(word);
        if (m_source.compare(m_position, text.size(), text) != 0)
            return false;
        m_position += text.size();
        return true;
    }

    Json ParseValue(int depth)
    {
        Check(depth <= kMaxDepth, Where("Nesting too deep"));
        const char first = Peek();
        Json value;
        if (first == '{')
        {
            value.type = Json::Type::Object;
            ++m_position;
            if (Peek() == '}')
            {
                ++m_position;
                return value;
            }
            while (true)
            {
                Check(Peek() == '"', Where("Expected a member name"));
                
                std::string key = ParseString();
                Expect(':');
                
                value.members.emplace_back(std::move(key), ParseValue(depth + 1));
                const char separator = Peek();
                ++m_position;
                
                if (separator == '}')
                    return value;
                
                Check(separator == ',', Where("Expected ',' or '}'"));
            }
        }
        if (first == '[')
        {
            value.type = Json::Type::Array;
            ++m_position;
            if (Peek() == ']')
            {
                ++m_position;
                return value;
            }
            while (true)
            {
                value.items.push_back(ParseValue(depth + 1));
                const char separator = Peek();
                ++m_position;

                if (separator == ']')
                    return value;

                Check(separator == ',', Where("Expected ',' or ']'"));
            }
        }
        if (first == '"')
        {
            value.type = Json::Type::String;
            value.text = ParseString();
            return value;
        }
        if (ConsumeWord("true"))
        {
            value.type = Json::Type::Bool;
            value.boolean = true;
            return value;
        }
        if (ConsumeWord("false"))
        {
            value.type = Json::Type::Bool;
            return value;
        }
        if (ConsumeWord("null"))
            return value;
        return ParseNumber();
    }

    Json ParseNumber()
    {
        const std::size_t begin = m_position;
        while (m_position < m_source.size() &&
               (std::isdigit(static_cast<unsigned char>(m_source[m_position])) ||
                m_source[m_position] == '-' || m_source[m_position] == '+' ||
                m_source[m_position] == '.' || m_source[m_position] == 'e' ||
                m_source[m_position] == 'E'))
            ++m_position;

        Check(m_position > begin, Where("Unexpected character"));

        const std::string token = m_source.substr(begin, m_position - begin);
        char *end = nullptr;

        const double parsed = std::strtod(token.c_str(), &end);

        Check(end == token.c_str() + token.size(), Where("Malformed number \"" + token + "\""));

        Json value;
        value.type = Json::Type::Number;
        value.number = parsed;

        return value;
    }

    std::string ParseString()
    {
        Expect('"');
        std::string result;
        while (true)
        {
            Check(m_position < m_source.size(), Where("Unterminated string"));
            const char c = m_source[m_position++];
            if (c == '"')
                return result;
            if (c != '\\')
            {
                result.push_back(c);
                continue;
            }
            Check(m_position < m_source.size(), Where("Unterminated escape"));
            const char escape = m_source[m_position++];
            switch (escape)
            {
            case '"':
            case '\\':
            case '/':
                result.push_back(escape);
                break;
            case 'b':
                result.push_back('\b');
                break;
            case 'f':
                result.push_back('\f');
                break;
            case 'n':
                result.push_back('\n');
                break;
            case 'r':
                result.push_back('\r');
                break;
            case 't':
                result.push_back('\t');
                break;
            case 'u': {
                Check(m_position + 4 <= m_source.size(), Where("Truncated \\u escape"));

                const std::string digits = m_source.substr(m_position, 4);
                char *end = nullptr;
                const long code = std::strtol(digits.c_str(), &end, 16);
                Check(end == digits.c_str() + 4, Where("Malformed \\u escape"));

                m_position += 4;

                // Only the Basic Multilingual Plane, written as UTF-8.
                if (code < 0x80)
                {
                    result.push_back(static_cast<char>(code));
                }
                else if (code < 0x800)
                {
                    result.push_back(static_cast<char>(0xC0 | (code >> 6)));
                    result.push_back(static_cast<char>(0x80 | (code & 0x3F)));
                }
                else
                {
                    result.push_back(static_cast<char>(0xE0 | (code >> 12)));
                    result.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
                    result.push_back(static_cast<char>(0x80 | (code & 0x3F)));
                }
                break;
            }
            default:
                Check(false, Where("Unknown escape"));
            }
        }
    }

    const std::string &m_source;
    std::size_t m_position = 0;
};

} // namespace detail

inline Json ParseJson(const std::string &text)
{
    return detail::JsonParser(text).ParseDocument();
}

// Manifest (workload.json of one set)
// The search-only part of a set's workload.json. The generator's search-only files and the older
// files (which also carry update schedules, now ignored) store these keys under the same names, so
// one reader serves both.
struct Manifest
{
    std::string baseSetDirectory; 
    std::string dtype;
    std::string metric = "l2";
    std::uint32_t dim = 0;
    std::uint64_t numBase = 0;
    int stepCount = 0;
    std::vector<std::string> streamNames; // for example "stream_zipf_0.9"
};

inline Manifest ParseManifest(const std::string &text)
{
    const Json root = ParseJson(text);
    Check(root.type == Json::Type::Object, "workload.json is not an object");
    Check(root.At("format_version").AsUnsigned("format_version") == 3,
          "Unsupported workload format_version");

    Manifest manifest;
    const Json &baseSet = root.At("base_set");
    manifest.baseSetDirectory = baseSet.At("directory").AsString("base_set.directory");
    manifest.dtype = baseSet.At("dtype").AsString("base_set.dtype");

    VectorSuffix(manifest.dtype); // validates the dtype

    if (const Json *metric = baseSet.Find("metric"))
        manifest.metric = metric->AsString("base_set.metric");

    Check(manifest.metric == "l2" || manifest.metric == "ip", "Unsupported base_set.metric");

    manifest.dim = static_cast<std::uint32_t>(baseSet.At("dim").AsUnsigned("base_set.dim"));
    manifest.numBase = baseSet.At("num_base").AsUnsigned("base_set.num_base");
    Check(manifest.dim > 0 && manifest.numBase > 0, "Empty base set in workload.json");

    const auto steps =
        root.At("config").At("stream").At("num_steps").AsUnsigned("config.stream.num_steps");
    Check(steps > 0 && steps <= 1000000, "config.stream.num_steps must be in [1, 1000000]");
    manifest.stepCount = static_cast<int>(steps);

    for (const auto &member : root.At("streams").members)
        manifest.streamNames.push_back(member.first);

    return manifest;
}

// Distances and recall

// Sums over a set of scored rows. recall = hits / (rows * cutoff).
struct ScoreSums
{
    std::uint64_t rows = 0;
    std::uint64_t hits = 0;    // returned ids that are among the cutoff nearest truth ids
    std::uint64_t tieHits = 0; // returned ids at most as far as the cutoff-th truth distance

    void Add(const ScoreSums &other)
    {
        rows += other.rows;
        hits += other.hits;
        tieHits += other.tieHits;
    }
};

// An id returned twice counts once. The tie-aware count accepts any distinct returned id whose true
// distance is at most the cutoff-th truth distance, so equal-distance neighbours are not penalized.
template <class DistanceFn>
ScoreSums ScoreRows(const std::int64_t *returned, int returnedStride, std::uint32_t rows,
                    int cutoff, const Truth &truth, DistanceFn &&distanceOf)
{
    Check(cutoff > 0 && cutoff <= returnedStride, "cutoff must be within the result width");
    Check(static_cast<std::uint32_t>(cutoff) <= truth.k, "cutoff exceeds the truth width");
    Check(rows <= truth.rows, "More result rows than truth rows");

    ScoreSums sums;
    sums.rows = rows;

    std::unordered_set<std::int64_t> truthIds;
    std::unordered_set<std::int64_t> counted;

    for (std::uint32_t row = 0; row < rows; ++row)
    {
        const std::size_t truthBase = std::size_t(row) * truth.k;

        truthIds.clear();
        counted.clear();

        for (int rank = 0; rank < cutoff; ++rank)
            truthIds.insert(truth.ids[truthBase + rank]);

        // The cutoff-th nearest truth distance bounds the tie-aware acceptance.
        const float boundary = truth.distances[truthBase + cutoff - 1];
        for (int rank = 0; rank < cutoff; ++rank)
        {
            const std::int64_t global = returned[std::size_t(row) * returnedStride + rank];
            if (global < 0)
                continue;
            if (!counted.insert(global).second)
                continue; // duplicate
            if (truthIds.count(global))
                ++sums.hits;
            if (distanceOf(row, global) <= boundary)
                ++sums.tieHits;
        }
    }
    return sums;
}

// Stream recall of the search driver
struct StreamResults
{
    int k = 0;

    std::vector<std::vector<std::int32_t>> ids;
    std::vector<std::vector<float>> distances;

    // rowsPerStep[step] = query rows of that step (rowsPerStep[0] is ignored); width = search k.
    void Reserve(const std::vector<std::uint32_t> &rowsPerStep, int width)
    {
        Check(width > 0, "Stream recall needs k > 0");

        k = width;
        ids.assign(rowsPerStep.size(), {});
        distances.assign(rowsPerStep.size(), {});

        for (std::size_t step = 1; step < rowsPerStep.size(); ++step)
        {
            ids[step].assign(std::size_t(rowsPerStep[step]) * std::size_t(k), -1);
            distances[step].assign(std::size_t(rowsPerStep[step]) * std::size_t(k), 0.0f);
        }
    }

    // Copies the results of one search call: queries [firstRow, firstRow + count) of `step`, laid
    // out [count, k] (Result has the fields VID and Dist, e.g. SPTAG::BasicResult). Different calls
    // write disjoint row ranges of their step, so concurrent callers need no lock.
    template <class Result>
    void Record(int step, std::uint32_t firstRow, std::uint32_t count,
                const std::vector<Result> &results)
    {
        Check(step >= 1 && std::size_t(step) < ids.size(), "Stream recall step out of range");
        Check(results.size() == std::size_t(count) * std::size_t(k),
              "Search call returned an unexpected result count");
              
        const std::size_t first = std::size_t(firstRow) * std::size_t(k);
        Check(first + results.size() <= ids[step].size(), "Search call rows exceed the step");

        for (std::size_t entry = 0; entry < results.size(); ++entry)
        {
            ids[step][first + entry] = static_cast<std::int32_t>(results[entry].VID);
            distances[step][first + entry] = results[entry].Dist;
        }
    }
};

// Agreement of the reported distances with the truth distances (see ScoreStreamStep).
struct DistanceCheck
{
    std::uint64_t checked = 0;    // returned ids found in their row's truth list
    std::uint64_t mismatched = 0; // of those, reported distance != truth distance

    void Add(const DistanceCheck &other)
    {
        checked += other.checked;
        mismatched += other.mismatched;
    }
};

inline ScoreSums ScoreStreamStep(const StreamResults &results, int step, const Truth &truth,
                                 int cutoff, std::uint64_t idLimit, DistanceCheck *check)
{
    Check(step >= 1 && std::size_t(step) < results.ids.size(), "Stream recall step out of range");

    const int k = results.k;
    const auto &ids = results.ids[step];
    const auto &reported = results.distances[step];
    const std::uint32_t rows = static_cast<std::uint32_t>(ids.size() / std::size_t(k));
    Check(truth.rows == rows, "Stream truth rows differ from the recorded rows of the step");

    // Valid ids widened to the global-id form ScoreRows takes; invalid entries become -1.
    std::vector<std::int64_t> returned(ids.size(), -1);
    for (std::size_t entry = 0; entry < ids.size(); ++entry)
        if (ids[entry] >= 0 && std::uint64_t(ids[entry]) < idLimit)
            returned[entry] = ids[entry];

    if (check)
    {
        for (std::uint32_t row = 0; row < rows; ++row)
        {
            const std::size_t truthBase = std::size_t(row) * truth.k;
            for (int rank = 0; rank < k; ++rank)
            {
                const std::size_t entry = std::size_t(row) * k + rank;
                if (returned[entry] < 0)
                    continue;

                for (std::uint32_t position = 0; position < truth.k; ++position)
                {
                    if (truth.ids[truthBase + position] != returned[entry])
                        continue;

                    const float expected = truth.distances[truthBase + position];
                    const float difference = reported[entry] > expected
                                                 ? reported[entry] - expected
                                                 : expected - reported[entry];

                    ++check->checked;
                    if (difference > 1e-4f * (expected > 1.0f ? expected : 1.0f))
                        ++check->mismatched;

                    break;
                }
            }
        }
    }

    // The tie-aware count asks only for ids returned in the same row: answer with the reported
    // distance of the first entry holding that id (a duplicate carries the same distance).
    const auto distanceOf = [&](std::uint32_t row, std::int64_t global) -> float {
        for (int rank = 0; rank < k; ++rank)
            if (returned[std::size_t(row) * k + rank] == global)
                return reported[std::size_t(row) * k + rank];

        return 3.0e38f; // Not reached: ScoreRows only asks for ids it found in the row.
    };
    return ScoreRows(returned.data(), k, rows, cutoff, truth, distanceOf);
}

// Cache prefill stage
struct PrefillLimits
{
    int maxSteps = 0;
    double maxSeconds = 0;
};

enum class PrefillStop
{
    Continue,   // run the next step
    MaxSteps,   // maxSteps steps were searched
    MaxSeconds, // the stage ran for at least maxSeconds
    Exhausted   // every step of the prefill stream was searched
};

inline const char *PrefillStopName(PrefillStop stop)
{
    switch (stop)
    {
    case PrefillStop::Continue:
        return "continue";
    case PrefillStop::MaxSteps:
        return "max_steps";
    case PrefillStop::MaxSeconds:
        return "max_seconds";
    case PrefillStop::Exhausted:
        return "exhausted";
    }
    return "unknown";
}

inline PrefillStop DecidePrefillStop(const PrefillLimits &limits, int stepsDone, int stepsAvailable,
                                     double elapsedSeconds)
{
    if (limits.maxSteps > 0 && stepsDone >= limits.maxSteps)
        return PrefillStop::MaxSteps;
    if (limits.maxSeconds > 0 && elapsedSeconds >= limits.maxSeconds)
        return PrefillStop::MaxSeconds;
    if (stepsDone >= stepsAvailable)
        return PrefillStop::Exhausted;

    return PrefillStop::Continue;
}

inline std::string QueryCountText(std::uint64_t count)
{
    if (count >= 1000000 && count % 1000000 == 0)
        return std::to_string(count / 1000000) + "M";
    if (count >= 1000 && count % 1000 == 0)
        return std::to_string(count / 1000) + "K";

    return std::to_string(count);
}

// What the readable directory of a cache snapshot is made of. 
struct SnapshotLabelInputs
{
    std::string indexName;           // index directory name, e.g. sift1b_100m_r8
    fs::path prefillSet;
    std::string prefillStream;       // prefill stream, e.g. stream_zipf_0.9
    std::uint64_t prefillQueries = 0;
    
    double prefillMaxSeconds = 0;     // time limit of the prefill (0 = none)
    int cacheRows = 0;
    int h = 0;
    int maxPostingsPerRow = 0;
    int pqSubspaces = 0;
    int gpuTargetMB = 0;
};

// One path part with every character a directory name should not hold replaced by '-' (letters,
// digits, '.', '_' and '-' stay); an empty part becomes "-".
inline std::string SnapshotLabelPart(const std::string &text)
{
    std::string part;
    for (const char value : text)
    {
        const bool kept = std::isalnum(static_cast<unsigned char>(value)) || value == '.' ||
                          value == '_' || value == '-';
        part += kept ? value : '-';
    }
    return part.empty() ? std::string("-") : part;
}

// Readable directory of a snapshot below the snapshot root, three levels:
//   <index>/<pool>_<stream>_prefill<queries>[-max<S>s]/rows<R>_H<H>_P<auto|n>_pq<m>|nopq_gpu<MB>
inline std::string SnapshotLabel(const SnapshotLabelInputs &inputs)
{
    // Level 2, pool: the last three parts of the prefill set path.
    std::vector<std::string> setParts;
    for (const auto &part : inputs.prefillSet.lexically_normal())
    {
        const std::string text = part.string();
        if (!text.empty() && text != "/")
            setParts.push_back(text);
    }
    
    std::string pool;
    const std::size_t first = setParts.size() > 3 ? setParts.size() - 3 : 0;
    for (std::size_t index = first; index < setParts.size(); ++index)
        pool += (pool.empty() ? "" : "-") + setParts[index];

    // Level 2, stream: without the "stream_" prefix and without underscores
    // (stream_zipf_0.9 -> zipf0.9).
    std::string stream = inputs.prefillStream;
    const std::string streamPrefix = "stream_";
    if (stream.compare(0, streamPrefix.size(), streamPrefix) == 0)
        stream = stream.substr(streamPrefix.size());

    stream.erase(std::remove(stream.begin(), stream.end(), '_'), stream.end());

    // Level 2, prefill amount: the query count, plus the time limit when one can end it sooner.
    std::string amount = "prefill" + QueryCountText(inputs.prefillQueries);
    if (inputs.prefillMaxSeconds > 0)
    {
        char seconds[32];
        std::snprintf(seconds, sizeof(seconds), "%g", inputs.prefillMaxSeconds);
        amount += std::string("-max") + seconds + "s";
    }

    // Level 3, cache settings: P as the option value ("auto" for 0), PQ as its subspace count.
    const std::string postings = inputs.maxPostingsPerRow > 0
                                     ? std::to_string(inputs.maxPostingsPerRow)
                                     : std::string("auto");
    const std::string pq =
        inputs.pqSubspaces > 0 ? "pq" + std::to_string(inputs.pqSubspaces) : std::string("nopq");
    const std::string settings = "rows" + std::to_string(inputs.cacheRows) + "_H" +
                                 std::to_string(inputs.h) + "_P" + postings + "_" + pq + "_gpu" +
                                 std::to_string(inputs.gpuTargetMB);

    return SnapshotLabelPart(inputs.indexName) + "/" +
           SnapshotLabelPart(pool + "_" + stream + "_" + amount) + "/" +
           SnapshotLabelPart(settings);
}

} // namespace SkewWorkload
