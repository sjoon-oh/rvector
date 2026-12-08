#!/usr/bin/env bash
# Builds the Wikipedia DPR 21M index for the search benchmark (Common/build_index.sh): the SPANN
# FILEIO index, its indexloader.ini, and the PQ side files with m = 64 (wiki21m_pqside_m64.ini).
# The project must be built (Release/). The base set comes from
# Workload/script/build_specific_wiki21m_s1.sh (wiki_21m/base.fbin, unit-length vectors).
#
# The build is always a full build with wiki21m_skew_fileio_build_full.ini (head selection,
# head index and postings, the settings of the SPHERE 20M index). There is no heads-copied ini
# for this data set, so HEADS_FROM is not supported here (Common/build_index.sh would refuse it
# with the full ini anyway).
#
# Outputs: DATA_ROOT/index/<INDEX_NAME> and DATA_ROOT/pq-side/<INDEX_NAME>-m64; existing ones are
# never overwritten. Log: Scripts/Logs/build-wiki-<YYYYMMDD-HHMMSS>/. Memory is interleaved over
# the nodes by default (BUILD_MEMORY=interleave=all): the 65 GB base and the head index may not
# fit one node next to the build's own buffers.
# Afterwards: INDEX_NAME=<name> Scripts/run_wiki.sh
#
# Every value below is only a default (environment wins); see Common/build_index.sh for DRY_RUN,
# NUMA_PIN, BUILD_CPUS and LOG_ROOT.
# Example: DRY_RUN=1 Scripts/build_wiki.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Build and PQ configuration files of the datasets.
CONFIG_DIR="${SCRIPT_DIR}/Config"

if [[ -n "${HEADS_FROM:-}" ]]; then
    echo "build_wiki.sh: HEADS_FROM is not supported (full build only)" >&2
    exit 2
fi

DATA_ROOT="${DATA_ROOT:-/data2/sukjoon/toucann-claude}"
INDEX_NAME="${INDEX_NAME:-wiki_21m_r8_p64}"

export BUILD_LABEL="${BUILD_LABEL:-wiki}"
export BUILD_INI="${BUILD_INI:-${CONFIG_DIR}/wiki21m_skew_fileio_build_full.ini}"
export INDEX_DIR="${INDEX_DIR:-${DATA_ROOT}/index/${INDEX_NAME}}"
# An explicitly empty PQ_INI skips the PQ side files (hence "-", not ":-").
export PQ_INI="${PQ_INI-${CONFIG_DIR}/wiki21m_pqside_m64.ini}"
export PQ_DIR="${PQ_DIR:-${DATA_ROOT}/pq-side/${INDEX_NAME}-m64}"
export BUILD_MEMORY="${BUILD_MEMORY:-interleave=all}"

exec "${SCRIPT_DIR}/Common/build_index.sh" "$@"
