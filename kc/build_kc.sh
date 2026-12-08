#!/usr/bin/env bash
# Configures and builds toucann-remote with RVECTOR_KC=ON into build-kc / Release-kc.
# Usage: build_kc.sh <log file> [targets...]
set -uo pipefail
LOG="$1"
shift
REPO=/home/sukjoon/Workspace/ToucANN/kcloud-native/workspace/toucann-remote
BUILD_DIR="${REPO}/build-kc"
OUT_DIR="${REPO}/Release-kc"

set +u
source /home/sukjoon/.local/miniconda3/etc/profile.d/conda.sh
conda activate toucann
set -u

{
    echo "== configure $(date --iso-8601=seconds)"
    cmake -S "${REPO}" -B "${BUILD_DIR}" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DGPU_ROUTING=ON \
        -DCMAKE_CUDA_ARCHITECTURES=120 \
        -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
        -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
        -DRVECTOR_KC=ON \
        -DRVECTOR_OUTPUT_DIR="${OUT_DIR}"
    status=$?
    echo "== configure rc=${status}"
    if [[ ${status} -eq 0 ]]; then
        echo "== build $(date --iso-8601=seconds) targets: $*"
        ninja -C "${BUILD_DIR}" -j32 "$@"
        status=$?
        echo "== build rc=${status} $(date --iso-8601=seconds)"
    fi
} > "${LOG}" 2>&1
echo "${status}" > "${LOG}.rc"
