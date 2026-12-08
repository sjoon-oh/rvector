#pragma once

#include <string>

namespace SPTAG::RVECTOR
{
// Returns the "summary:" line that Index::GetDiagnostics() prints first: every key whose summary
// column is true, in line order runtime, evaluator, service, control, observation, cpu_pipeline,
// index (counter list first, then derived keys). Each " key=value" token is copied from its home
// line in `diagnostics`, so values match; a key its home line does not print is left out.
std::string QueryCacheDiagnosticsSummaryLine(const std::string &diagnostics);
} // namespace SPTAG::RVECTOR
