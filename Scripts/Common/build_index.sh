#!/usr/bin/env bash
# Builds one SPANN FILEIO index for the search benchmark, with its indexloader.ini and its PQ side
# files, from a build ini of Scripts/Config. It assumes the project is built (Release/).
#
# Steps (each logged to its own file; the first failing step stops the build):
#   1. a copy of the build ini (build.ini) with IndexDirectory and TmpDir set to INDEX_DIR,
#   2. with HEADS_FROM: copy the head vectors and the head index of an existing index (the ini
#      must have SelectHead and BuildHead switched off),
#   3. Release/ssdserving build.ini,
#   4. Common/make_indexloader.py build.ini (writes INDEX_DIR/indexloader.ini),
#   5. with PQ_INI: Release/pqsidebuilder --index INDEX_DIR --config PQ_INI --output PQ_DIR.
# The log directory <LOG_ROOT>/build-<BUILD_LABEL>-<YYYYMMDD-HHMMSS>/ (LOG_ROOT default:
# Scripts/Logs) holds build.ini, one .log per step, steps.tsv and summary.md. The index itself goes
# to INDEX_DIR (a real file system: the posting file is opened with O_DIRECT, so not tmpfs).
#
# Inputs (environment; the dataset scripts Scripts/build_<dataset>.sh set them):
#   BUILD_LABEL, BUILD_INI, INDEX_DIR   required; INDEX_DIR must not exist yet
#   PQ_INI, PQ_DIR                      optional; PQ_DIR must not exist yet
#   HEADS_FROM                          optional index directory to take the heads from
#   DRY_RUN=1                           write build.ini and the command list only, run nothing
#   NUMA_PIN (default 1), BUILD_CPUS (default 16-31,48-63, the CPUs of NUMA node 1),
#   BUILD_MEMORY (numactl memory policy, default membind=1)
#   LOG_ROOT, LOG_DIR, CONDA_SH
set -euo pipefail

COMMON_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="$(cd "${COMMON_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${SCRIPTS_DIR}/.." && pwd)"

label="${BUILD_LABEL:?BUILD_LABEL is required (use a dataset script such as Scripts/build_sift.sh)}"
BUILD_INI="${BUILD_INI:?BUILD_INI is required}"
INDEX_DIR="${INDEX_DIR:?INDEX_DIR is required}"
PQ_INI="${PQ_INI:-}"
PQ_DIR="${PQ_DIR:-}"
HEADS_FROM="${HEADS_FROM:-}"
DRY_RUN="${DRY_RUN:-0}"

# --- NUMA pin (once): the whole build runs on the CPUs and memory policy given -------------------
if [[ "${NUMA_PIN:-1}" == "1" && -z "${NUMA_PINNED:-}" && "${DRY_RUN}" != "1" ]]; then
    export NUMA_PINNED=1
    exec numactl --physcpubind="${BUILD_CPUS:-16-31,48-63}" --"${BUILD_MEMORY:-membind=1}" \
        "$0" "$@"
fi

# Value of `key=` in one [section] of an ini file (empty when absent); sections are matched
# without regard to case, like the SPTAG reader does.
ini_value() {
    awk -v section="$2" -v key="$3" '
        # A section header: remember its name in lower case, without brackets and spaces.
        /^[[:space:]]*\[/ {
            current = tolower($0)
            gsub(/[][[:space:]]/, "", current)
            next
        }
        # The first "key=" line of the wanted section: print the value and stop.
        current == tolower(section) && index($0, key "=") == 1 {
            print substr($0, length(key) + 2)
            exit
        }' "$1"
}

# --- Inputs -------------------------------------------------------------------------------------
SSDSERVING="${REPO_ROOT}/Release/ssdserving"
PQSIDEBUILDER="${REPO_ROOT}/Release/pqsidebuilder"
problems=()
[[ -f "${BUILD_INI}" ]] || problems+=("no build ini ${BUILD_INI}")
if [[ ! -x "${SSDSERVING}" ]]; then
    problems+=("no ${SSDSERVING} (build the project first: Scripts/build.sh)")
fi
if [[ -n "${PQ_INI}" ]]; then
    [[ -f "${PQ_INI}" ]] || problems+=("no PQ ini ${PQ_INI}")
    [[ -n "${PQ_DIR}" ]] || problems+=("PQ_INI needs PQ_DIR")
    [[ -x "${PQSIDEBUILDER}" ]] || problems+=("no ${PQSIDEBUILDER}")
fi
# Existing outputs are never overwritten (a dry run only reports them).
for output in "${INDEX_DIR}" ${PQ_DIR:+"${PQ_DIR}"}; do
    if [[ -e "${output}" ]]; then
        if [[ "${DRY_RUN}" == "1" ]]; then
            echo "note: ${output} exists; a real build would stop here" >&2
        else
            problems+=("${output} exists; choose another INDEX_NAME (or INDEX_DIR / PQ_DIR)")
        fi
    fi
done
if [[ -n "${HEADS_FROM}" ]]; then
    if [[ ! -d "${HEADS_FROM}" ]]; then
        problems+=("HEADS_FROM ${HEADS_FROM} is not a directory")
    fi
    # Copied heads only fit an ini that does not select or build them again.
    for section in SelectHead BuildHead; do
        if [[ -f "${BUILD_INI}" &&
              "$(ini_value "${BUILD_INI}" "${section}" isExecute)" != "false" ]]; then
            problems+=("HEADS_FROM needs isExecute=false in [${section}] of ${BUILD_INI}")
        fi
    done
fi
if (( ${#problems[@]} )); then
    printf 'build_index.sh: %s\n' "${problems[@]}" >&2
    exit 2
fi

LOG_ROOT="${LOG_ROOT:-${SCRIPTS_DIR}/Logs}"
LOG_DIR="${LOG_DIR:-${LOG_ROOT}/build-${label}-$(date +%Y%m%d-%H%M%S)}"
if [[ -e "${LOG_DIR}" ]]; then
    echo "Log directory ${LOG_DIR} exists; choose another LOG_DIR" >&2
    exit 1
fi
mkdir -p "${LOG_DIR}"

# --- Step 1: the build ini of this index --------------------------------------------------------
# Only IndexDirectory and TmpDir change; every other line is copied as it is.
BUILT_INI="${LOG_DIR}/build.ini"
sed -e "s|^IndexDirectory=.*|IndexDirectory=${INDEX_DIR}|" \
    -e "s|^TmpDir=.*|TmpDir=${INDEX_DIR}/tmpdir|" "${BUILD_INI}" > "${BUILT_INI}"
if [[ "$(grep -c '^IndexDirectory=' "${BUILT_INI}")" != 1 ||
      "$(grep -c '^TmpDir=' "${BUILT_INI}")" != 1 ]]; then
    echo "The build ini must hold exactly one IndexDirectory= and one TmpDir= line" >&2
    exit 2
fi

HEAD_IDS="$(ini_value "${BUILT_INI}" Base HeadVectorIDs)"
HEAD_VECTORS="$(ini_value "${BUILT_INI}" Base HeadVectors)"
HEAD_FOLDER="$(ini_value "${BUILT_INI}" Base HeadIndexFolder)"

# --- Command list (also the dry-run output) -----------------------------------------------------
{
    echo "mkdir -p ${INDEX_DIR}/tmpdir"
    if [[ -n "${HEADS_FROM}" ]]; then
        echo "cp -p ${HEADS_FROM}/${HEAD_IDS} ${HEADS_FROM}/${HEAD_VECTORS} ${INDEX_DIR}/"
        echo "cp -rp ${HEADS_FROM}/${HEAD_FOLDER} ${INDEX_DIR}/ && chmod -R u+w ${INDEX_DIR}"
    fi
    echo "${SSDSERVING} ${BUILT_INI}"
    echo "python3 -I -B ${COMMON_DIR}/make_indexloader.py ${BUILT_INI}"
    if [[ -n "${PQ_INI}" ]]; then
        echo "${PQSIDEBUILDER} --index ${INDEX_DIR} --config ${PQ_INI} --output ${PQ_DIR}"
    fi
} > "${LOG_DIR}/commands.txt"

printf 'step\texit_status\tseconds\n' > "${LOG_DIR}/steps.tsv"
build_status=0

# Runs one step with its output in <name>.log and a row in steps.tsv; stops the build on failure.
run_step() {
    local name="$1" start status
    shift
    start=$(date +%s)
    set +e
    "$@" > "${LOG_DIR}/${name}.log" 2>&1
    status=$?
    set -e
    printf '%s\t%s\t%s\n' "${name}" "${status}" "$(( $(date +%s) - start ))" \
        >> "${LOG_DIR}/steps.tsv"
    echo "[$(date '+%F %T')] ${name}: exit status ${status}"
    if (( status != 0 )); then
        build_status=${status}
        tail -n 20 "${LOG_DIR}/${name}.log" >&2
        return 1
    fi
}

copy_heads() {
    cp -p "${HEADS_FROM}/${HEAD_IDS}" "${HEADS_FROM}/${HEAD_VECTORS}" "${INDEX_DIR}/" &&
        cp -rp "${HEADS_FROM}/${HEAD_FOLDER}" "${INDEX_DIR}/" && chmod -R u+w "${INDEX_DIR}"
}

started=$(date +%s)
if [[ "${DRY_RUN}" != "1" ]]; then
    # The binaries use the libraries of the conda environment (CUDA and BLAS).
    set +u
    # shellcheck disable=SC1090
    source "${CONDA_SH:-/home/sukjoon/.local/miniconda3/etc/profile.d/conda.sh}"
    conda activate toucann
    set -u

    {
        run_step mkdir mkdir -p "${INDEX_DIR}/tmpdir" &&
        { [[ -z "${HEADS_FROM}" ]] || run_step copy_heads copy_heads; } &&
        run_step ssdserving "${SSDSERVING}" "${BUILT_INI}" &&
        run_step make_indexloader \
            python3 -I -B "${COMMON_DIR}/make_indexloader.py" "${BUILT_INI}" &&
        { [[ -z "${PQ_INI}" ]] ||
          run_step pqsidebuilder "${PQSIDEBUILDER}" --index "${INDEX_DIR}" --config "${PQ_INI}" \
              --output "${PQ_DIR}"; }
    } || true
fi
ended=$(date +%s)

# --- Summary ------------------------------------------------------------------------------------
size_of() {
    if [[ -e "$1" ]]; then
        du -sh "$1" 2> /dev/null | cut -f1
    else
        echo "-"
    fi
}
{
    echo "# Index build ${LOG_DIR##*/}"
    echo
    echo "- result: $([[ "${DRY_RUN}" == "1" ]] && echo "dry run (nothing built)" ||
                      echo "exit status ${build_status}")"
    echo "- date: $(date -d "@${started}" '+%F %T') to $(date -d "@${ended}" '+%F %T')," \
         "$(( ended - started )) s, host $(hostname)"
    echo "- NUMA: NUMA_PIN=${NUMA_PIN:-1}, CPUs ${BUILD_CPUS:-16-31,48-63}," \
         "memory ${BUILD_MEMORY:-membind=1}"
    echo
    echo "## Inputs"
    echo
    echo "| name | value |"
    echo "|---|---|"
    for name in BUILD_LABEL BUILD_INI INDEX_DIR PQ_INI PQ_DIR HEADS_FROM; do
        echo "| ${name} | \`${!name:-}\` |"
    done
    echo
    echo "## Build ini changes (build.ini against ${BUILD_INI##*/})"
    echo
    echo '```'
    diff "${BUILD_INI}" "${BUILT_INI}" || true
    echo '```'
    echo
    echo "## Steps (steps.tsv; the output of each step is in <step>.log)"
    echo
    echo '```'
    cat "${LOG_DIR}/steps.tsv"
    echo '```'
    echo
    echo "## Outputs"
    echo
    echo "| output | path | size |"
    echo "|---|---|---|"
    echo "| index | \`${INDEX_DIR}\` | $(size_of "${INDEX_DIR}") |"
    echo "| indexloader.ini | \`${INDEX_DIR}/indexloader.ini\` |" \
         "$([[ -f "${INDEX_DIR}/indexloader.ini" ]] && echo present || echo missing) |"
    if [[ -n "${PQ_INI}" ]]; then
        echo "| PQ side files | \`${PQ_DIR}\` | $(size_of "${PQ_DIR}") |"
    fi
    echo
    echo "## Commands (commands.txt)"
    echo
    echo '```'
    cat "${LOG_DIR}/commands.txt"
    echo '```'
} > "${LOG_DIR}/summary.md"

echo "Build log: ${LOG_DIR} ($([[ "${DRY_RUN}" == "1" ]] && echo "dry run" ||
                                  echo "exit status ${build_status}"))"
exit "${build_status}"
