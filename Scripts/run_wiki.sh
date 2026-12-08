#!/usr/bin/env bash
# Runs the search benchmark on the Wikipedia DPR 21M similarity-skew sets of this machine:
# index wiki_21m_r8_p64 (float, unit-length vectors, L2), the seed-1 trivia family with its
# "external" pool, PQ side files with m = 64 and a selective read of 2,000 rows, the library's
# head router layout, and the QueryCache options of the SPHERE 20M runs as starting values
# (H 1024, MAX_CHECK 1024, RATIO 10000, 8 workers, 4,096 cache rows, 256 probed heads, at least
# 8 selected rows, at most 256 postings per cache row). The Wiki values are chosen separately;
# the GPU target has no default and must be given (GPU_TARGET_MB).
#
# Everything of the run goes to Scripts/Logs/wiki-<YYYYMMDD-HHMMSS>/ (Common/run_logged.sh):
# the settings, the console output, the driver outputs with the counter dumps, and summary.md.
#
# Every value below is only a default: a variable that is already set in the environment wins.
# The other variables of Common/run_benchmark.sh (STEPS, STREAM_RECALL, the cache snapshot
# settings, PRINT_ARGS, NUMA_PIN, ...) and of Common/run_logged.sh (LOG_ROOT, SAMPLERS) pass
# through unchanged, and extra arguments go to the driver.
#   INDEX_NAME   index below DATA_ROOT/index (default wiki_21m_r8_p64)
#   POOL         pool of the sets (default external)
#   STREAM       query stream (default stream_zipf_0.99; the family has 0.3, 0.6 and 0.99)
#   PREFILL      1 = prefill stage on the prefill set of the same pool (default 0 = no stage)
#   DATA_ROOT    root of the indexes, working copies and PQ side files
#   SETS_ROOT    root of the similarity-skew workload families
#   PROBE_COUNT, MIN_SELECTED_ROWS, MAX_POSTINGS_PER_ROW   the three driver options above
#
# Example (3 steps with the stream recall):
#   GPU_TARGET_MB=<MiB> STEPS=3 STREAM_RECALL=1 Scripts/run_wiki.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# --- Machine roots ------------------------------------------------------------------------------
DATA_ROOT="${DATA_ROOT:-/data2/sukjoon/toucann-claude}"
SETS_ROOT="${SETS_ROOT:-/data2/sukjoon/workloads/similarity-skew}"

# --- Dataset: index, driver binary and workload sets --------------------------------------------
export RUN_LABEL="${RUN_LABEL:-wiki}"
INDEX_NAME="${INDEX_NAME:-wiki_21m_r8_p64}"
FAMILY_DIR="${SETS_ROOT}/wiki_21m/workloads"
POOL="${POOL:-external}"
export STREAM="${STREAM:-stream_zipf_0.99}"

export INDEX="${INDEX:-${DATA_ROOT}/index/${INDEX_NAME}}"
export WORK_INDEX_ROOT="${WORK_INDEX_ROOT:-${DATA_ROOT}/index-work}"
export BINARY="${BINARY:-${REPO_ROOT}/Release/SkewSearchWorkloadFloat}"
export SEARCH_SET_DIR="${SEARCH_SET_DIR:-${FAMILY_DIR}/wiki_21m_s1_trivia_workload/${POOL}/u0}"

# The prefill family has the same pools and the same base as the search family.
if [[ "${PREFILL:-0}" == "1" ]]; then
    export PREFILL_SET="${PREFILL_SET:-${FAMILY_DIR}/wiki_21m_s1_trivia_prefill/${POOL}/u0}"
fi

# --- Search budget and QueryCache settings (SPHERE 20M values as the starting point) ------------
export H="${H:-1024}"
export MAX_CHECK="${MAX_CHECK:-1024}"
export RATIO="${RATIO:-10000}"
export WORKERS="${WORKERS:-8}"
export CACHE_ROWS="${CACHE_ROWS:-4096}"
# The GPU budget of this data set comes from the SVFusion 100 % rule; no default.
export GPU_TARGET_MB="${GPU_TARGET_MB:?GPU_TARGET_MB is required for the Wiki runs}"
export RADIUS="${RADIUS:-head_min}"

# PQ side files: an explicitly empty PQ_SIDE turns PQ off (hence "-", not ":-"); then set
# PQ_READ_ROWS=0 as well, because the selective read needs the side files.
export PQ_SIDE="${PQ_SIDE-${DATA_ROOT}/pq-side/${INDEX_NAME}-m64}"
export PQ_SUBSPACES="${PQ_SUBSPACES:-64}"
export PQ_READ_ROWS="${PQ_READ_ROWS:-2000}"

# No layout file: use the library default (auto, inside the index directory).
export HEAD_LAYOUT="${HEAD_LAYOUT:-}"

# Driver options that run_benchmark.sh has no variable for: the number of probed heads (P), the
# minimum number of selected cache rows, and the posting limit per row.
PROBE_COUNT="${PROBE_COUNT:-256}"
MIN_SELECTED_ROWS="${MIN_SELECTED_ROWS:-8}"
MAX_POSTINGS_PER_ROW="${MAX_POSTINGS_PER_ROW:-256}"
WIKI_OPTIONS=(--param "HeadMatrixProbeCount=${PROBE_COUNT}"
              --param "QueryCacheMinSelectedRows=${MIN_SELECTED_ROWS}"
              --param "QueryCacheMaxPostingsPerRow=${MAX_POSTINGS_PER_ROW}")

# exec keeps one process; run_logged.sh creates the log directory and runs run_benchmark.sh.
# The options above come first, so extra arguments of the caller follow them.
exec "${SCRIPT_DIR}/Common/run_logged.sh" "${WIKI_OPTIONS[@]}" "$@"
