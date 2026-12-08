#!/usr/bin/env bash
# Shared logic of the build_specific_<dataset>.sh scripts. This file is SOURCED, never run.
#
# A dataset script sets four variables and then calls build_specific_main "$@":
#
#   DATASET       short name used in the log file name              (for example sift1b)
#   BASE_INI      base set configuration      (config/<...>_base_set.ini)
#   MAIN_INI      measured (main) workload    (config/<...>_workload.ini)
#   PREFILL_INI   prefill workload            (config/<...>_prefill_workload.ini)
#
# Stages, in the order they run (all of them when none is named):
#   base      the base set; an existing complete base set (base_set.json) is reused
#   main      the main workload family
#   prefill   the prefill family; it reads the seed file written by the main stage
#
# Options:  -n | --dry-run   check the inputs and print the commands, build nothing, no log file
#
# Environment overrides:
#   PYTHON            interpreter with numpy and cupy       (default: conda env "toucann")
#
# Log: script/log/<YYYY-MM-DD>/<dataset>_<HHMMSS>.log (Asia/Seoul), written to the screen too.
# The GPU and the NUMA node of the workload stages come from [parallel] in the .ini files
# (gpus = 1, numa_node = 1); this script therefore does NOT set CUDA_VISIBLE_DEVICES.

set -euo pipefail

COMMON_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${COMMON_DIR}/.." && pwd)"
PYTHON="${PYTHON:-${HOME}/.local/miniconda3/envs/toucann/bin/python}"

# Timestamps always use the Seoul time zone so that the log names match the round records.
now() { TZ=Asia/Seoul date "$@"; }
log() { printf '[%s] %s\n' "$(now '+%F %T')" "$*"; }
die() { log "error: $*" >&2; exit 1; }

# Directory the base set step writes to (<output.dir>/<output.name>), read with the tool's parser.
base_set_dir() {
    PYTHONPATH="${ROOT}/python" "${PYTHON}" -c '
import sys
from generator.config import load_base_set_config
config = load_base_set_config(sys.argv[1])
print(config.output_dir / config.name)' "${BASE_INI}"
}

# Runs one command, or only prints it in a dry run.
run() {
    log "run: $*"
    if [[ "${DRY_RUN}" -eq 0 ]]; then
        "$@"
    fi
}

# Logged at every exit, so the end of a log file always says how the run ended.
on_exit() {
    local code=$?
    if [[ "${code}" -eq 0 ]]; then
        log "finished: exit code 0"
    else
        log "FAILED: exit code ${code} (see the lines above; rerun the same command to resume)"
    fi
}

build_specific_main() {
    local stages=()
    DRY_RUN=0

    # ---- arguments -----------------------------------------------------------------
    while [[ $# -gt 0 ]]; do
        case "$1" in
            -n|--dry-run) DRY_RUN=1 ;;
            base|main|prefill) stages+=("$1") ;;
            -h|--help)
                sed -n '2,/^set -euo/p' "${COMMON_DIR}/build_specific_common.sh" \
                    | sed '$d' | sed 's/^# \{0,1\}//'
                exit 0
                ;;
            *) die "unknown argument: $1 (use: [-n] [base] [main] [prefill])" ;;
        esac
        shift
    done
    if [[ "${#stages[@]}" -eq 0 ]]; then
        stages=(base main prefill)
    fi
    has_stage() { [[ " ${stages[*]} " == *" $1 "* ]]; }

    # ---- inputs that must exist before anything starts ------------------------------
    [[ -x "${PYTHON}" ]] || die "PYTHON=${PYTHON} is not executable"
    has_stage base && { [[ -f "${BASE_INI}" ]] || die "missing ${BASE_INI}"; }
    has_stage main && { [[ -f "${MAIN_INI}" ]] || die "missing ${MAIN_INI}"; }
    has_stage prefill && { [[ -f "${PREFILL_INI}" ]] || die "missing ${PREFILL_INI}"; }

    # ---- log file: script/log/<date>/<dataset>_<time>.log ---------------------------
    if [[ "${DRY_RUN}" -eq 0 ]]; then
        local log_dir="${ROOT}/script/log/$(now '+%F')"
        mkdir -p "${log_dir}"
        LOG_FILE="${log_dir}/${DATASET}_$(now '+%H%M%S').log"
        # From here on everything printed also goes into the log file.
        exec > >(tee -a "${LOG_FILE}") 2>&1
        log "log: ${LOG_FILE}"
    fi
    trap on_exit EXIT

    # ---- header: what exactly this run uses ----------------------------------------
    log "dataset=${DATASET} stages=${stages[*]} dry_run=${DRY_RUN} python=${PYTHON}"
    for ini in "${BASE_INI}" "${MAIN_INI}" "${PREFILL_INI}"; do
        [[ -f "${ini}" ]] && log "ini: ${ini} sha256=$(sha256sum "${ini}" | cut -d' ' -f1)"
    done
    log "disk: $(df -h /data2 | tail -1)"
    if command -v nvidia-smi >/dev/null 2>&1; then
        log "gpu: $(nvidia-smi --query-gpu=index,memory.used,utilization.gpu \
            --format=csv,noheader | tr '\n' ';')"
    fi

    # Base set input file(s): fail now instead of in the middle of a run.
    if has_stage base; then
        while read -r raw; do
            [[ -e "${raw}" ]] || die "base set input missing: ${raw}"
            log "base set input ok: ${raw}"
        done < <(sed -n 's/^raw_file *= *//p' "${BASE_INI}")
    fi

    # ---- stage: base set ---------------------------------------------------------------
    if has_stage base; then
        local base_dir
        base_dir="$(base_set_dir)"
        if [[ -f "${base_dir}/base_set.json" ]]; then
            # The tool never overwrites a base set, so an existing one is reused.
            log "base set already built, skipping: ${base_dir}"
        else
            SECONDS=0
            run "${ROOT}/script/build_base_set.sh" "${BASE_INI}"
            [[ "${DRY_RUN}" -eq 1 ]] || log "base set done in ${SECONDS}s: ${base_dir}"
        fi
    fi

    # ---- stage: main workload ----------------------------------------------------------
    if has_stage main; then
        SECONDS=0
        run "${ROOT}/script/build_workload.sh" "${MAIN_INI}"
        [[ "${DRY_RUN}" -eq 1 ]] || log "main workload done in ${SECONDS}s"
    fi

    # ---- stage: prefill workload (reads the seed file the main stage wrote) -----------
    if has_stage prefill; then
        SECONDS=0
        run "${ROOT}/script/build_workload.sh" "${PREFILL_INI}"
        [[ "${DRY_RUN}" -eq 1 ]] || log "prefill workload done in ${SECONDS}s"
    fi
}
