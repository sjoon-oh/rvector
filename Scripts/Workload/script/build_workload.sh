#!/usr/bin/env bash
# Build a family of search-only workload sets (one per pool) from an .ini file.
#
# Usage:  script/build_workload.sh <workload.ini>
#
# With "device = gpu" in the .ini the exact ground truth runs on a GPU; [parallel] gpus in the
# .ini names the GPU numbers it may use.
set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo "usage: $0 <workload.ini>" >&2
    exit 64
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-/home/sukjoon/.local/miniconda3/envs/toucann/bin/python}"

PYTHONPATH="${ROOT}/python" "${PYTHON}" -m generator workload --config "$1"
