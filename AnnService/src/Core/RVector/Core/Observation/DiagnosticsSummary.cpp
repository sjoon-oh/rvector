// The "summary:" diagnostics line: summary-level keys copied from their home lines.
#include "inc/Core/RVector/Core/Observation/DiagnosticsSummary.h"

#include <algorithm>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace SPTAG::RVECTOR
{
namespace
{
// One summary-level key and its home line label ("control" for "control: ...").
struct SummaryKey
{
    const char *line;
    const char *key;
};

// Appends a list entry whose summary column is true; an empty key (not printed) is skipped.
void AddSummaryKey(std::vector<SummaryKey> &keys, const char *line, const char *key, bool summary)
{
    if (summary && key[0] != '\0')
        keys.push_back({line, key});
}

// Summary keys of all diagnostics lists in summary-line order (per line: counters, then
// derived keys); group markers expand to nothing.
std::vector<SummaryKey> BuildSummaryKeys()
{
    std::vector<SummaryKey> keys;

    // "runtime:" line.
#define QUERY_CACHE_RUNTIME_GROUP(name, condition)
#define QUERY_CACHE_RUNTIME_KEY(key, unit, summary, description)                                  \
    AddSummaryKey(keys, "runtime", key, summary);
#include "inc/Core/RVector/Core/Observation/RuntimeKeys.def"
#undef QUERY_CACHE_RUNTIME_KEY
#undef QUERY_CACHE_RUNTIME_GROUP

    // "evaluator:" line.
#define QUERY_CACHE_EVALUATOR_COUNTER(field, key, unit, summary, description)                     \
    AddSummaryKey(keys, "evaluator", key, summary);
#include "inc/Core/RVector/Core/Observation/EvaluatorCounters.def"
#undef QUERY_CACHE_EVALUATOR_COUNTER

#define QUERY_CACHE_EVALUATOR_DERIVED_KEY(key, unit, summary, description)                        \
    AddSummaryKey(keys, "evaluator", key, summary);
#include "inc/Core/RVector/Core/Observation/EvaluatorDerivedKeys.def"
#undef QUERY_CACHE_EVALUATOR_DERIVED_KEY

    // "service:" line: counters and snapshot fields, then derived keys.
#define QUERY_CACHE_SERVICE_COUNTER(field, order, key, unit, summary, description)                \
    AddSummaryKey(keys, "service", key, summary);
#define QUERY_CACHE_SERVICE_FIELD(field, key, unit, summary, description)                         \
    AddSummaryKey(keys, "service", key, summary);
#include "inc/Core/RVector/Core/Observation/ServiceCounters.def"
#undef QUERY_CACHE_SERVICE_FIELD
#undef QUERY_CACHE_SERVICE_COUNTER

#define QUERY_CACHE_SERVICE_DERIVED_KEY(key, unit, summary, description)                          \
    AddSummaryKey(keys, "service", key, summary);
#include "inc/Core/RVector/Core/Observation/ServiceDerivedKeys.def"
#undef QUERY_CACHE_SERVICE_DERIVED_KEY

    // "control:" line: counters and snapshot fields, then derived keys.
#define QUERY_CACHE_CONTROL_COUNTER(field, key, unit, summary, description)                       \
    AddSummaryKey(keys, "control", key, summary);
#define QUERY_CACHE_CONTROL_FIELD(field, key, unit, summary, description)                         \
    AddSummaryKey(keys, "control", key, summary);
#include "inc/Core/RVector/Core/Observation/ControlCounters.def"
#undef QUERY_CACHE_CONTROL_FIELD
#undef QUERY_CACHE_CONTROL_COUNTER

#define QUERY_CACHE_CONTROL_DERIVED_KEY(key, unit, summary, description)                          \
    AddSummaryKey(keys, "control", key, summary);
#include "inc/Core/RVector/Core/Observation/ControlDerivedKeys.def"
#undef QUERY_CACHE_CONTROL_DERIVED_KEY

    // "observation:" line: the member name is the counter's key.
#define QUERY_CACHE_OBSERVATION_COUNTER(field, unit, summary, description)                        \
    AddSummaryKey(keys, "observation", #field, summary);
#include "inc/Core/RVector/Core/Observation/ObservationCounters.def"
#undef QUERY_CACHE_OBSERVATION_COUNTER

#define QUERY_CACHE_OBSERVATION_DERIVED_KEY(key, unit, summary, description)                      \
    AddSummaryKey(keys, "observation", key, summary);
#include "inc/Core/RVector/Core/Observation/ObservationDerivedKeys.def"
#undef QUERY_CACHE_OBSERVATION_DERIVED_KEY

    // "cpu_pipeline:" line.
#define QUERY_CACHE_CPU_PIPELINE_KEY(key, unit, summary, description)                             \
    AddSummaryKey(keys, "cpu_pipeline", key, summary);
#include "inc/Core/RVector/Core/Observation/CpuPipelineKeys.def"
#undef QUERY_CACHE_CPU_PIPELINE_KEY

    // "index:" line.
#define QUERY_CACHE_INDEX_GROUP(name, condition)
#define QUERY_CACHE_INDEX_KEY(key, unit, summary, description)                                    \
    AddSummaryKey(keys, "index", key, summary);
#include "inc/Core/RVector/Core/Observation/IndexKeys.def"
#undef QUERY_CACHE_INDEX_KEY
#undef QUERY_CACHE_INDEX_GROUP

    return keys;
}

// Key (text before the first '=') -> whole "key=value" token; views into the caller's text.
using LineTokens = std::unordered_map<std::string_view, std::string_view>;

// Maps each labeled line ("<label>: key=value ...") to its tokens; unlabeled lines are skipped.
std::unordered_map<std::string_view, LineTokens> TokensByLine(const std::string &text)
{
    std::unordered_map<std::string_view, LineTokens> lines;
    std::string_view rest(text);
    while (!rest.empty())
    {
        const std::uint64_t end = rest.find('\n');
        const std::string_view line = rest.substr(0, end);
        rest = end == std::string_view::npos ? std::string_view() : rest.substr(end + 1);

        // The label is the text before the first ':' when no blank precedes it.
        const std::uint64_t colon = line.find(':');
        const std::uint64_t blank = line.find(' ');
        if (colon == std::string_view::npos || (blank != std::string_view::npos && blank < colon))
            continue;
        auto &tokens = lines[line.substr(0, colon)];

        // Tokens without '=' are not keys.
        std::size_t position = colon + 1;
        while (position < line.size())
        {
            const std::uint64_t start = line.find_first_not_of(' ', position);
            if (start == std::string_view::npos)
                break;
            const std::size_t stop = std::min(line.find(' ', start), line.size());
            const std::string_view token = line.substr(start, stop - start);
            const std::uint64_t equals = token.find('=');
            if (equals != std::string_view::npos)
                tokens.emplace(token.substr(0, equals), token);
            position = stop;
        }
    }

    return lines;
}
} // namespace

std::string QueryCacheDiagnosticsSummaryLine(const std::string &diagnostics)
{
    // Compile-time data: built once, on first use.
    static const std::vector<SummaryKey> summaryKeys = BuildSummaryKeys();
    const std::unordered_map<std::string_view, LineTokens> lines = TokensByLine(diagnostics);

    // One copied token per summary key found on its home line, in table order.
    std::string summary = "summary:";
    for (const auto &entry : summaryKeys)
    {
        const auto line = lines.find(entry.line);
        if (line == lines.end())
            continue;
        const auto token = line->second.find(entry.key);
        if (token == line->second.end())
            continue;

        summary += ' ';
        summary.append(token->second);
    }

    return summary;
}
} // namespace SPTAG::RVECTOR
