#!/usr/bin/env bash
# Runs Common/run_benchmark.sh once and keeps everything of the run in one log directory,
#   <LOG_ROOT>/<RUN_LABEL>-<YYYYMMDD-HHMMSS>/   (LOG_ROOT default: Scripts/Logs)
# with
#   settings.env     every input variable of the run that is set (name=value, shell-quoted)
#   environment.txt  date, host, kernel and the GPU list
#   command.txt      the driver command line (PRINT_ARGS=1 of run_benchmark.sh, one word per line)
#   console.log      stdout and stderr of the run (also shown on the terminal)
#   driver/          the driver's output directory (OUTPUT_DIR): summary.json, step tables, the
#                    counter dumps diagnostics-*.txt, drain-trace.txt, library.log
#   sampler/         only with SAMPLERS=1: pidstat (threads, memory), iostat, mpstat, nvidia-smi
#   run-status.env   start and end time (epoch seconds) and the exit status
#   summary.md, counters-window-delta.tsv   written by Common/write_summary.py at the end
# The dataset scripts (Scripts/run_<dataset>.sh) set the dataset values and exec this script.
#
# Inputs (environment): RUN_LABEL (required), LOG_ROOT, LOG_DIR (an explicit directory instead of
# the generated name), SAMPLERS (0 or 1, default 0), and every input of Common/run_benchmark.sh.
# Extra arguments go to the driver. The exit status is the one of run_benchmark.sh.
set -euo pipefail

COMMON_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="$(cd "${COMMON_DIR}/.." && pwd)"

label="${RUN_LABEL:?RUN_LABEL is required (use a dataset script such as Scripts/run_sift.sh)}"
LOG_ROOT="${LOG_ROOT:-${SCRIPTS_DIR}/Logs}"
LOG_DIR="${LOG_DIR:-${LOG_ROOT}/${label}-$(date +%Y%m%d-%H%M%S)}"
if [[ -e "${LOG_DIR}" ]]; then
    echo "Log directory ${LOG_DIR} exists; choose another LOG_DIR" >&2
    exit 1
fi
mkdir -p "${LOG_DIR}"
export OUTPUT_DIR="${OUTPUT_DIR:-${LOG_DIR}/driver}"

# --- Settings and environment -------------------------------------------------------------------
# Every input of run_benchmark.sh and of the dataset scripts; only the ones that are set are kept.
INPUT_NAMES=(RUN_LABEL INDEX_NAME POOL PREFILL DATA_ROOT SETS_ROOT
    SEARCH_SET_DIR STREAM INDEX BINARY OUTPUT_DIR WORK_INDEX_ROOT REUSE_INDEX_DIR
    K H MAX_CHECK RATIO WORKERS STEPS WARMUP_STEPS STREAM_RECALL DISABLE_CHECKPOINT
    CACHE_ROWS GPU_TARGET_MB RADIUS HEAD_LAYOUT HEAD_LAYOUT_MODE HEAD_LAYOUT_SAVE
    PQ_SIDE PQ_SUBSPACES PQ_READ_ROWS PQ_READ_ROWS_MIN PQ_SKIP_COLD_SHARE PQ_NEAR_PERCENT
    PREFILL_SET PREFILL_STREAM PREFILL_MAX_STEPS PREFILL_MAX_SECONDS PREFILL_SETTLE_SECONDS
    CACHE_SNAPSHOT_DIR CACHE_SNAPSHOT_ROOT CACHE_SNAPSHOT_ONLY CACHE_SNAPSHOT_REFRESH
    CACHE_SNAPSHOT_FILE CACHE_SNAPSHOT_STRICT CACHE_SNAPSHOT_NOTE CACHE_QUIET_POLLS
    CACHE_QUIET_MAX_SECONDS NUMA_PIN GPU_ID CUDA_DEVICE_ORDER CUDA_VISIBLE_DEVICES SAMPLERS)
{
    for name in "${INPUT_NAMES[@]}"; do
        if [[ -n "${!name+set}" ]]; then
            printf '%s=%q\n' "${name}" "${!name}"
        fi
    done
    # Extra driver arguments, one per line, in order.
    for argument in "$@"; do
        printf 'DRIVER_ARGUMENT=%q\n' "${argument}"
    done
} > "${LOG_DIR}/settings.env"

{
    echo "date: $(date '+%F %T %z')"
    echo "host: $(hostname)"
    echo "kernel: $(uname -r)"
    echo "gpus:"
    nvidia-smi --query-gpu=index,name,pci.bus_id,memory.total,driver_version --format=csv,noheader \
        2>&1 | sed 's/^/  /'
} > "${LOG_DIR}/environment.txt"

# The driver command line; this also checks the inputs before anything runs.
if ! PRINT_ARGS=1 "${COMMON_DIR}/run_benchmark.sh" "$@" > "${LOG_DIR}/command.txt" \
    2>> "${LOG_DIR}/console.log"; then
    echo "The inputs were refused (see ${LOG_DIR}/console.log)" >&2
    cat "${LOG_DIR}/console.log" >&2
    exit 2
fi

# --- Optional system samplers -------------------------------------------------------------------
# Attached to the driver process once it runs; stopped when the run ends.
start_samplers() {
    local driver_pid="$1" directory="${LOG_DIR}/sampler" device=""
    mkdir -p "${directory}"
    : > "${directory}/sampler.pids"
    S_TIME_FORMAT=ISO pidstat -t -u -h -p "${driver_pid}" 30 \
        > "${directory}/pidstat-threads.txt" 2>&1 &
    echo $! >> "${directory}/sampler.pids"
    S_TIME_FORMAT=ISO pidstat -r -h -p "${driver_pid}" 10 > "${directory}/pidstat-memory.txt" 2>&1 &
    echo $! >> "${directory}/sampler.pids"
    S_TIME_FORMAT=ISO mpstat -P ALL 30 > "${directory}/mpstat.txt" 2>&1 &
    echo $! >> "${directory}/sampler.pids"
    local gpu_fields="index,timestamp,utilization.gpu,utilization.memory,memory.used,power.draw"
    nvidia-smi --format=csv -l 5 --query-gpu="${gpu_fields},clocks.sm" \
        > "${directory}/nvidia-smi.txt" 2>&1 &
    echo $! >> "${directory}/sampler.pids"
    # The block device under the index directory, for iostat (skipped when it cannot be found).
    device="$(lsblk -n -o PKNAME "$(findmnt -n -o SOURCE --target "${INDEX:-/}")" 2>/dev/null |
        head -n 1)"
    if [[ -n "${device}" ]]; then
        S_TIME_FORMAT=ISO iostat -x -t -d "${device}" 5 > "${directory}/iostat.txt" 2>&1 &
        echo $! >> "${directory}/sampler.pids"
    fi
}

stop_samplers() {
    local pid
    if [[ -f "${LOG_DIR}/sampler/sampler.pids" ]]; then
        while read -r pid; do
            kill "${pid}" 2> /dev/null || true
        done < "${LOG_DIR}/sampler/sampler.pids"
    fi
}

# --- Run ----------------------------------------------------------------------------------------
started=$(date +%s)
# The run goes through tee so that the terminal shows it too; pipefail keeps run_benchmark.sh's
# exit status. It runs in the background so that the samplers can attach to the driver.
(
    set -o pipefail
    "${COMMON_DIR}/run_benchmark.sh" "$@" 2>&1 | tee -a "${LOG_DIR}/console.log"
) &
runner=$!

if [[ "${SAMPLERS:-0}" == "1" ]]; then
    # The driver is the process whose command line holds this run's output directory.
    driver_pid=""
    while [[ -z "${driver_pid}" ]] && kill -0 "${runner}" 2> /dev/null; do
        driver_pid="$(pgrep -f -- "--output ${OUTPUT_DIR}( |$)" | head -n 1 || true)"
        [[ -n "${driver_pid}" ]] || sleep 1
    done
    if [[ -n "${driver_pid}" ]]; then
        start_samplers "${driver_pid}"
    fi
fi

set +e
wait "${runner}"
status=$?
set -e
stop_samplers
ended=$(date +%s)
printf 'started=%s\nended=%s\nexit_status=%s\n' "${started}" "${ended}" "${status}" \
    > "${LOG_DIR}/run-status.env"

# --- Summary ------------------------------------------------------------------------------------
python3 -I -B "${COMMON_DIR}/write_summary.py" "${LOG_DIR}" || \
    echo "summary.md could not be written (see the message above)" >&2
echo "Run log: ${LOG_DIR} (exit status ${status})"
exit "${status}"
