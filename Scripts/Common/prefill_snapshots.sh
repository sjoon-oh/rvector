#!/usr/bin/env bash
# Makes a list of cache snapshots ahead of the runs that will load them.
#
# Usage: CACHE_SNAPSHOT_ROOT=DIR Scripts/Common/prefill_snapshots.sh JOBS_FILE LOG_DIR
#   CACHE_SNAPSHOT_ROOT  snapshot root of every job (environment; a job line may not change it)
#   JOBS_FILE  one job per line: the VAR=value settings of Common/run_benchmark.sh for that
#              snapshot, separated by spaces (values without spaces). Empty lines and lines that
#              start with '#' are skipped. Settings shared by every job (for example GPU_ID or
#              BINARY) can come from the environment instead.
#   LOG_DIR    new directory: <LOG_DIR>/progress.txt and, per job, <LOG_DIR>/job-<n>/ with the
#              driver console (driver.out) and the run output (run/)
#
# Every job runs run_benchmark.sh with CACHE_SNAPSHOT_ONLY=prefill, one job after another. A
# fitting file that already exists is only checked (no prefill, no restore); a missing one is
# prefilled and saved with its description file. Nothing searches after the prefill. The first
# failing job stops the list (a failed job is not repeated).
#
# Example job line (the inputs run_benchmark.sh requires, plus the prefill set; BINARY,
# WORK_INDEX_ROOT, MAX_CHECK, RATIO and GPU_TARGET_MB may also come from the environment):
#   SEARCH_SET_DIR=/data2/.../sift1b_100m_s1_workload/o50/g200/u0 INDEX=/data2/.../sift1b_100m_r8
#   PREFILL_SET=/data2/.../sift1b_100m_s1_prefill/o50/g200/u0 STREAM=stream_zipf_0.9 H=64 ...
set -uo pipefail

if [[ $# -ne 2 ]]; then
    echo "usage: CACHE_SNAPSHOT_ROOT=DIR Scripts/Common/prefill_snapshots.sh JOBS_FILE LOG_DIR" >&2
    exit 2
fi
JOBS_FILE="$1"
LOG_DIR="$2"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${CACHE_SNAPSHOT_ROOT:-}"

# Inputs: the root and the job list must exist, the log directory must be new.
if [[ -z "${ROOT}" ]]; then
    echo "Set CACHE_SNAPSHOT_ROOT (the snapshot root of every job)" >&2
    exit 2
fi
if [[ ! -f "${JOBS_FILE}" ]]; then
    echo "No job list ${JOBS_FILE}" >&2
    exit 2
fi
if [[ -e "${LOG_DIR}" ]]; then
    echo "Log directory ${LOG_DIR} exists; choose a new one" >&2
    exit 2
fi
mkdir -p "${ROOT}" "${LOG_DIR}"
PROGRESS="${LOG_DIR}/progress.txt"

note() {
    echo "[$(date -Is)] $*" >> "${PROGRESS}"
}

# Phase 1: read and check every job line before anything runs, so a typo stops the list early.
JOBS=()
while IFS= read -r line || [[ -n "${line}" ]]; do
    # Skip empty lines and comments.
    [[ -z "${line//[[:space:]]/}" || "${line}" =~ ^[[:space:]]*# ]] && continue
    read -r -a fields <<< "${line}"
    for field in "${fields[@]}"; do
        if [[ ! "${field}" =~ ^[A-Za-z_][A-Za-z0-9_]*= ]]; then
            echo "Not a VAR=value setting: '${field}' in: ${line}" >&2
            exit 2
        fi
        # The batch decides these itself.
        case "${field%%=*}" in
        CACHE_SNAPSHOT_ROOT | CACHE_SNAPSHOT_DIR | CACHE_SNAPSHOT_ONLY | OUTPUT_DIR)
            echo "A job line may not set ${field%%=*}: ${line}" >&2
            exit 2
            ;;
        esac
    done
    JOBS+=("${line}")
done < "${JOBS_FILE}"
note "BEGIN ${#JOBS[@]} jobs, root ${ROOT}"

# Phase 2: the jobs, one after another.
number=0
for line in "${JOBS[@]}"; do
    number=$((number + 1))
    job_dir="${LOG_DIR}/job-${number}"
    mkdir -p "${job_dir}"
    read -r -a fields <<< "${line}"

    note "job ${number} start: ${line}"

    # The batch's own settings come after the job's, so they win in env.
    env "${fields[@]}" CACHE_SNAPSHOT_ROOT="${ROOT}" CACHE_SNAPSHOT_ONLY=prefill \
        OUTPUT_DIR="${job_dir}/run" \
        "${SCRIPT_DIR}/run_benchmark.sh" > "${job_dir}/driver.out" 2>&1
    status=$?

    # Result of the job: the snapshot was checked (it existed) or saved (it was made).
    result="$(grep -o '"cache_snapshot_load":"[a-z]*"\|"cache_snapshot_save":"[a-z]*"' \
        "${job_dir}/run/summary.json" 2>/dev/null | tr '\n' ' ')"
    file="$(grep -o '"cache_snapshot_file":"[^"]*"' "${job_dir}/run/summary.json" 2>/dev/null)"
    note "job ${number} end rc=${status} ${result}${file}"
    if (( status != 0 )); then
        note "STOPPED at job ${number} (see ${job_dir}/driver.out)"
        exit 1
    fi
done
note "ALL_DONE"
