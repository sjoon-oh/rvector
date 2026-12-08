#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-${REPO_ROOT}/build/release}"

# ssdserving builds and searches SPANN indexes.
# GPU_ROUTING must stay ON: a GPU-less build is not supported.
GPU_ROUTING="${GPU_ROUTING:-ON}"
DEFAULT_TARGETS="ssdserving"

DEFAULT_TARGETS="${DEFAULT_TARGETS} SkewSearchWorkload SkewSearchWorkloadInt8"
DEFAULT_TARGETS="${DEFAULT_TARGETS} SkewSearchWorkloadFloat"

DEFAULT_TARGETS="${DEFAULT_TARGETS} quantizer pqsidebuilder"
TARGETS="${TARGETS:-${DEFAULT_TARGETS}}"

CUDA_ARCH="${CUDA_ARCH:-120}"
JOBS="${JOBS:-48}"

CONDA_SH="${CONDA_SH:-/home/sukjoon/.local/miniconda3/etc/profile.d/conda.sh}"

set +u

source "${CONDA_SH}"
conda activate toucann
set -u

cmake -S "${REPO_ROOT}" -B "${BUILD_DIR}" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DGPU_ROUTING="${GPU_ROUTING}" \
    -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5

ninja -C "${BUILD_DIR}" -j"${JOBS}" ${TARGETS}
echo "Built: ${TARGETS} -> ${REPO_ROOT}/Release/"