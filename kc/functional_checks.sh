#!/usr/bin/env bash
# RVector functional checks, all cells of run_matrix.sh with a tiny
# configuration in one session under the shared lock (taken once; the inner run_matrix.sh calls
# see KC_MATRIX_LOCKED and do not take it again).
#
# Usage: kc/functional_checks.sh <label prefix> [cells...]
#   default cells: A B Btcp E   (Btcp = cell B with KC_TRANSPORT=tcp, the remote option)
# Tiny configuration: PREFILL_STEPS=5, STEPS=3, WARMUP_STEPS=1 (override through the
# environment). After the cells, the FBSTRM01 ids of every cell are compared with cell A.
set -uo pipefail

PREFIX="${1:?usage: functional_checks.sh <label prefix> [cells...]}"
shift
CELLS=("$@")
if [[ ${#CELLS[@]} -eq 0 ]]; then
    CELLS=(A B Btcp E)
fi

WORKSPACE=/home/sukjoon/Workspace/ToucANN/kcloud-native/workspace
LOCK="${WORKSPACE}/.locks/gpu1-heavy.lock"
if [[ -z "${KC_MATRIX_LOCKED:-}" ]]; then
    export KC_MATRIX_LOCKED=1
    echo "waiting for ${LOCK} ($(date --iso-8601=seconds))"
    exec flock "${LOCK}" "$0" "${PREFIX}" "${CELLS[@]}"
fi
echo "lock held from $(date --iso-8601=seconds)"

REPO="${WORKSPACE}/toucann-remote"
OUT_ROOT=/data2/sukjoon/experiments/kcloud-0035/rvector
export PREFILL_STEPS="${PREFILL_STEPS:-5}"
export STEPS="${STEPS:-3}"
export WARMUP_STEPS="${WARMUP_STEPS:-1}"

declare -A RESULT_FILE
failed_cells=()
for cell in "${CELLS[@]}"; do
    echo "==== cell ${cell} $(date --iso-8601=seconds)"
    label="${PREFIX}"
    matrix_cell="${cell}"
    if [[ "${cell}" == "Btcp" ]]; then
        matrix_cell=B
        label="${PREFIX}-tcp"
        KC_TRANSPORT=tcp "${REPO}/kc/run_matrix.sh" "${matrix_cell}" "${label}"
    else
        "${REPO}/kc/run_matrix.sh" "${matrix_cell}" "${label}"
    fi
    cell_status=$?
    echo "==== cell ${cell} exit ${cell_status} $(date --iso-8601=seconds)"
    if (( cell_status != 0 )); then
        failed_cells+=("${cell}")
    fi

    # Driver cells write stream_results.bin at the top, serve cells under kcload/.
    out="${OUT_ROOT}/${matrix_cell}-${label}"
    if [[ -e "${out}/stream_results.bin" ]]; then
        RESULT_FILE["${cell}"]="${out}/stream_results.bin"
    elif [[ -e "${out}/kcload/stream_results.bin" ]]; then
        RESULT_FILE["${cell}"]="${out}/kcload/stream_results.bin"
    fi
done

# Ids of every cell against cell A (same queries, same steps).
reference="${RESULT_FILE[A]:-}"
if [[ -n "${reference}" ]]; then
    for cell in "${CELLS[@]}"; do
        [[ "${cell}" == "A" || -z "${RESULT_FILE[${cell}]:-}" ]] && continue
        echo "ids ${cell} vs A: $(python3 -I -B "${REPO}/kc/compare_results.py" "${reference}" \
            "${RESULT_FILE[${cell}]}")"
    done
fi
echo "session done $(date --iso-8601=seconds); failed cells: ${failed_cells[*]:-none}"
(( ${#failed_cells[@]} == 0 ))
