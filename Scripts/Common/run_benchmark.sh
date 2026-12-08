#!/usr/bin/env bash
# Runs the search driver (SkewSearchWorkload) on a similarity-skew set: the query stream of the u0
# set of one pool, with the GPU QueryCache, an optional cache prefill stage and the stream recall.
# The index is searched only (no updates).
#
# This script knows no dataset: every path and the search budget are inputs. The dataset scripts
# Scripts/run_sift.sh, run_spacev.sh and run_sphere.sh fill them with the settings of this
# machine's measurements and call this script through Common/run_logged.sh (log directory).
#
# Required inputs (environment):
#   SEARCH_SET_DIR   search set directory (workload.json and the query streams)
#   INDEX            READ-ONLY original index directory with indexloader.ini (see "Index" below)
#   BINARY           driver binary matching the value type of the index: SkewSearchWorkload
#                    (uint8), SkewSearchWorkloadInt8 (int8) or SkewSearchWorkloadFloat (float)
#   OUTPUT_DIR       new output directory of the run (must not exist yet)
#   WORK_INDEX_ROOT  parent directory of the index working copies (not needed with REUSE_INDEX_DIR)
#   H, MAX_CHECK, RATIO   search budget
#   GPU_TARGET_MB    the total GPU memory in MiB the QueryCache may use; the posting arena is what
#                    the head router, the PQ copy, the slots, the epochs and the reserve leave of it
#                    (the reserve is --param QueryCacheGpuReserveMB=N, default 512)
#
# Optional inputs (environment):
#   STREAM         query stream of the search set (default stream_zipf_0.9)
#   K (10), CACHE_ROWS (8192), RADIUS (number or head_min; default head_min)
#                  GPU promotion (Demand Push, the only promotion path) is always on.
#   HEAD_LAYOUT    GPU head router layout file of the index (HeadMatrixLayoutFile); empty = the
#                  library default. The QueryCache always requests the router first.
#   HEAD_LAYOUT_MODE  import (the file must fit the index), auto (import when it fits, else build
#                  on the GPU at start) or build; default import. HEAD_LAYOUT_SAVE=1 saves a built
#                  layout to HEAD_LAYOUT (HeadMatrixLayoutSave=true), so later runs import it.
#   WARMUP_STEPS (0), STEPS (0 = all), WORKERS (16)
#   STREAM_RECALL  1 = recall of every stream query, scored after the run. Default 0.
#   PQ side files and the PQ-guided selective read (all optional; see the PQ
#   sections of Scripts/README.md):
#     PQ_SIDE         side-file directory written by pqsidebuilder (empty = PQ off)
#     PQ_SUBSPACES    subspace count m of those files (default 32)
#     PQ_READ_ROWS    R (R_max), cold rows chosen by PQ per evaluation (default 128 with PQ_SIDE,
#                     0 = selective read off)
#     Dynamic R (empty = library default; each needs PQ_READ_ROWS):
#     PQ_READ_ROWS_MIN     R_min (library default 16; equal to PQ_READ_ROWS = fixed R)
#     PQ_SKIP_COLD_SHARE   skip threshold on the cold share of the near part (default 0.10, 0 = off)
#     PQ_NEAR_PERCENT      near part of the route in % (default 12.5)
#     GPU PQ row selection.
#
#   Cache prefill stage: a separate set of the same base is searched
#   before the run, outside every measured region, and the measured window then starts at step 1.
#     PREFILL_SET     prefill set directory (empty = no stage; the dataset scripts set it to the
#                     prefill set of the same pool with PREFILL=1)
#     PREFILL_STREAM  stream of the prefill set (default: the STREAM name)
#     PREFILL_MAX_STEPS, PREFILL_MAX_SECONDS   optional stop limits
#                     (default: none = the whole prefill stream)
#     PREFILL_SETTLE_SECONDS  idle wait after the stage (driver default 5)
#   Cache snapshot: the prefilled cache is saved to a file
#   named by its fingerprint, and a later run of the same index and row shape loads it instead of
#   prefilling.
#     CACHE_SNAPSHOT_DIR       directory of the snapshot files (empty = no snapshot)
#     CACHE_SNAPSHOT_ROOT      root of readable snapshot directories, used instead
#                              of CACHE_SNAPSHOT_DIR: the driver keeps each file in
#                              <root>/<index>/<pool>_<stream>_prefill<queries>/
#                              rows<R>_H<H>_P<auto|n>_pq<m>_gpu<MB>/ with a description file
#                              <name>.txt
#     CACHE_SNAPSHOT_ONLY      end after the snapshot step, no search:
#                              prefill = prefill and save when no fitting file exists;
#                              check = only check that a fitting file exists
#                              (Common/prefill_snapshots.sh runs a list of prefills)
#     CACHE_SNAPSHOT_REFRESH   1 = ignore an existing file, prefill and save again (default 0)
#     CACHE_SNAPSHOT_FILE      load (or check) this file instead of the directory's
#                              choice (its own file, else the newest file of the same index and
#                              row shape); the other differing settings are recorded in
#                              cache-snapshot-differences.txt
#     CACHE_SNAPSHOT_STRICT    1 = only the run's own file, every fingerprint line
#                              equal (default 0)
#     CACHE_SNAPSHOT_NOTE      one KEY=VALUE note recorded in a saved file (e.g. the patch sha)
#     CACHE_QUIET_POLLS, CACHE_QUIET_MAX_SECONDS   settle condition (driver defaults 3 and 300)
#   In-memory posting reads and huge pages (see Scripts/README.md):
#     POSTING_IN_MEMORY  1 = PostingInMemory=true: the load reads every posting into RAM (member
#                        lists + each vector once) and the CPU search reads rows from there;
#                        everything else is unchanged. Default 0 = the on-disk read. The memory
#                        comes from the run's NUMA node (numa_pin.sh: --membind=1).
#     HUGEPAGES          1 = GLIBC_TUNABLES=glibc.malloc.hugetlb=1 for the driver: malloc asks
#                        for transparent huge pages (THP mode madvise). It applies to every
#                        allocation of the process, so compare disk and memory runs with the
#                        same value. Default 0.
#     WARMUP_STEPS defaults to 0 with or without a prefill set.
# Index: INDEX is the READ-ONLY original. The driver opens the posting file read-write (upstream
# FileIO uses O_RDWR), so every run uses a working copy instead: one copy per index,
# <WORK_INDEX_ROOT>/<index name>, made once
# from the original and then reused by every run. A manifest next to it (<copy>.manifest: file
# names, sizes, and a content sha256 for files up to 8 GiB or the modification time for the large
# posting file) is checked before and after every run. A run rewrites some small index files with
# identical bytes when the index closes; the content hash accepts that. If a run changed the
# copy, the script stops and asks to delete and recreate it (Common/index_work_copy.py).
# REUSE_INDEX_DIR=<dir> uses that directory instead (guarded the same way; its manifest is created
# on first use).
# Extra driver arguments after the environment, e.g. --param QueryCachePqReadRows=64.
#
# NUMA node 1 and GPU 1 by default: Common/numa_pin.sh pins the process, and CUDA_VISIBLE_DEVICES
# hides every other GPU (NUMA_PIN=0 turns the pin off; GPU_ID picks another GPU).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# shellcheck disable=SC1091
source "${SCRIPT_DIR}/numa_pin.sh"
if [[ -n "${NUMA_PINNED:-}" ]]; then
    export CUDA_VISIBLE_DEVICES="${GPU_ID}"
fi

STREAM="${STREAM:-stream_zipf_0.9}"
RADIUS="${RADIUS:-head_min}"

K="${K:-10}"
CACHE_ROWS="${CACHE_ROWS:-8192}"
for removed in DEVICE_MB PQ_DEVICE_MB; do
    if [[ -n "${!removed:-}" ]]; then
        echo "${removed} was removed: set GPU_TARGET_MB (total GPU memory in MiB)" >&2
        exit 2
    fi
done

# Required inputs: the paths and the search budget come from the caller (usually a dataset script).
# The working-copy root is needed only when no explicit working copy (REUSE_INDEX_DIR) is given.
required=(SEARCH_SET_DIR INDEX BINARY OUTPUT_DIR H MAX_CHECK RATIO GPU_TARGET_MB)
if [[ -z "${REUSE_INDEX_DIR:-}" ]]; then
    required+=(WORK_INDEX_ROOT)
fi
for required_name in "${required[@]}"; do
    if [[ -z "${!required_name:-}" ]]; then
        echo "${required_name} is required (see the header of this script, or use a dataset" \
            "script such as Scripts/run_sift.sh)" >&2
        exit 2
    fi
done

# The prefill stage is optional: an empty set means no stage.
PREFILL_SET="${PREFILL_SET:-}"

ARGS=(--search-set "${SEARCH_SET_DIR}" --stream "${STREAM}"
      --warmup-steps "${WARMUP_STEPS:-0}" --steps "${STEPS:-0}" --workers "${WORKERS:-16}"
      --k "${K}" --h "${H}" --max-check "${MAX_CHECK}" --ratio "${RATIO}"
      --param "DisableCheckpoint=${DISABLE_CHECKPOINT:-true}"
      --stream-recall "${STREAM_RECALL:-0}")

if [[ -n "${PREFILL_SET}" ]]; then
    ARGS+=(--prefill-set "${PREFILL_SET}")
    if [[ -n "${PREFILL_STREAM:-}" ]]; then
        ARGS+=(--prefill-stream "${PREFILL_STREAM}")
    fi
    if [[ -n "${PREFILL_MAX_STEPS:-}" ]]; then
        ARGS+=(--prefill-max-steps "${PREFILL_MAX_STEPS}")
    fi
    if [[ -n "${PREFILL_MAX_SECONDS:-}" ]]; then
        ARGS+=(--prefill-max-seconds "${PREFILL_MAX_SECONDS}")
    fi
    if [[ -n "${PREFILL_SETTLE_SECONDS:-}" ]]; then
        ARGS+=(--prefill-settle-seconds "${PREFILL_SETTLE_SECONDS}")
    fi
elif [[ -n "${PREFILL_STREAM:-}${PREFILL_MAX_STEPS:-}" ||
        -n "${PREFILL_MAX_SECONDS:-}${PREFILL_SETTLE_SECONDS:-}" ]]; then
    echo "The PREFILL_* settings need PREFILL_SET (PREFILL=1 in the dataset scripts)" >&2
    exit 2
fi

# Cache snapshot arguments only when a snapshot place is given: the flat directory
# or the root of readable directories, never both. The driver refuses them without
# a prefill set, so the script checks that first.
if [[ -n "${CACHE_SNAPSHOT_DIR:-}" && -n "${CACHE_SNAPSHOT_ROOT:-}" ]]; then
    echo "Set CACHE_SNAPSHOT_DIR or CACHE_SNAPSHOT_ROOT, not both" >&2
    exit 2
fi

if [[ -n "${CACHE_SNAPSHOT_DIR:-}${CACHE_SNAPSHOT_ROOT:-}" ]]; then
    if [[ -z "${PREFILL_SET}" ]]; then
        echo "CACHE_SNAPSHOT_DIR and CACHE_SNAPSHOT_ROOT need PREFILL_SET" \
            "(PREFILL=1 in the dataset scripts)" >&2
        exit 2
    fi
    if [[ -n "${CACHE_SNAPSHOT_DIR:-}" ]]; then
        ARGS+=(--cache-snapshot-dir "${CACHE_SNAPSHOT_DIR}")
    else
        ARGS+=(--cache-snapshot-root "${CACHE_SNAPSHOT_ROOT}")
    fi
    ARGS+=(--cache-snapshot-refresh "${CACHE_SNAPSHOT_REFRESH:-0}")
    # Snapshot-only runs: the driver checks the value (prefill or check).
    if [[ -n "${CACHE_SNAPSHOT_ONLY:-}" ]]; then
        ARGS+=(--cache-snapshot-only "${CACHE_SNAPSHOT_ONLY}")
    fi
    if [[ -n "${CACHE_SNAPSHOT_NOTE:-}" ]]; then
        ARGS+=(--cache-snapshot-note "${CACHE_SNAPSHOT_NOTE}")
    fi

    if [[ -n "${CACHE_SNAPSHOT_FILE:-}" ]]; then
        ARGS+=(--cache-snapshot-file "${CACHE_SNAPSHOT_FILE}")
    fi
    if [[ -n "${CACHE_SNAPSHOT_STRICT:-}" ]]; then
        ARGS+=(--cache-snapshot-strict "${CACHE_SNAPSHOT_STRICT}")
    fi
    if [[ -n "${CACHE_QUIET_POLLS:-}" ]]; then
        ARGS+=(--cache-quiet-polls "${CACHE_QUIET_POLLS}")
    fi
    if [[ -n "${CACHE_QUIET_MAX_SECONDS:-}" ]]; then
        ARGS+=(--cache-quiet-max-seconds "${CACHE_QUIET_MAX_SECONDS}")
    fi
elif [[ -n "${CACHE_SNAPSHOT_REFRESH:-}${CACHE_SNAPSHOT_NOTE:-}${CACHE_SNAPSHOT_ONLY:-}" ||
        -n "${CACHE_SNAPSHOT_FILE:-}${CACHE_SNAPSHOT_STRICT:-}" ||
        -n "${CACHE_QUIET_POLLS:-}${CACHE_QUIET_MAX_SECONDS:-}" ]]; then
    echo "The CACHE_SNAPSHOT_* and CACHE_QUIET_* settings need CACHE_SNAPSHOT_DIR or" \
        "CACHE_SNAPSHOT_ROOT" >&2
    exit 2
fi

# GPU QueryCache settings. The driver always runs the GPU QueryCache (it has no mode option), so
# these arguments are always passed.
ARGS+=(--cache-rows "${CACHE_ROWS}" --gpu-target-mb "${GPU_TARGET_MB}")
if [[ "${RADIUS}" == "head_min" ]]; then
    ARGS+=(--param QueryCacheRadiusPolicy=head_min)
else
    # A numeric radius is used only by the fixed policy (the library default is head_min), so
    # the policy is set explicitly.
    ARGS+=(--radius-squared "${RADIUS}" --param QueryCacheRadiusPolicy=fixed)
fi
if (( K > H )); then
    echo "K <= H is required (K=${K}, H=${H}); raise H" >&2
    exit 2
fi
# PQ side files and the selective read: with PQ_SIDE the measured configuration is the
# default (m = 32, R = 128); without it no PQ argument is passed.
if [[ -n "${PQ_SIDE:-}" ]]; then
    ARGS+=(--param "PqSideDirectory=${PQ_SIDE}" --param "PqSideSubspaces=${PQ_SUBSPACES:-32}")
    PQ_READ_ROWS="${PQ_READ_ROWS:-128}"
fi
# Head router layout of the index: imported by default; auto/build may build it on the GPU, and
# HEAD_LAYOUT_SAVE=1 writes a built layout to the file for later runs.
if [[ -n "${HEAD_LAYOUT:-}" ]]; then
    ARGS+=(--param "HeadMatrixLayoutFile=${HEAD_LAYOUT}"
           --param "HeadMatrixLayoutMode=${HEAD_LAYOUT_MODE:-import}")
    if [[ "${HEAD_LAYOUT_SAVE:-0}" == "1" ]]; then
        ARGS+=(--param HeadMatrixLayoutSave=true)
    fi
fi
if [[ "${PQ_READ_ROWS:-0}" != "0" ]]; then
    if [[ -z "${PQ_SIDE:-}" ]]; then
        echo "PQ_READ_ROWS=${PQ_READ_ROWS} needs PQ_SIDE (the PQ side-file directory)" >&2
        exit 2
    fi
    ARGS+=(--param "QueryCachePqReadRows=${PQ_READ_ROWS}")
fi
# Dynamic R: only meaningful with the selective read on. Each variable that is
# set becomes one --param; unset ones keep the library defaults (R_min 16, skip 0.10, 12.5 %).
if [[ -n "${PQ_READ_ROWS_MIN:-}${PQ_SKIP_COLD_SHARE:-}${PQ_NEAR_PERCENT:-}" &&
      "${PQ_READ_ROWS:-0}" == "0" ]]; then
    echo "PQ_READ_ROWS_MIN, PQ_SKIP_COLD_SHARE and PQ_NEAR_PERCENT need PQ_READ_ROWS" >&2
    exit 2
fi
if [[ -n "${PQ_READ_ROWS_MIN:-}" ]]; then
    ARGS+=(--param "QueryCachePqReadRowsMin=${PQ_READ_ROWS_MIN}")
fi
if [[ -n "${PQ_SKIP_COLD_SHARE:-}" ]]; then
    ARGS+=(--param "QueryCachePqSkipColdShare=${PQ_SKIP_COLD_SHARE}")
fi
if [[ -n "${PQ_NEAR_PERCENT:-}" ]]; then
    ARGS+=(--param "QueryCachePqNearPercent=${PQ_NEAR_PERCENT}")
fi
# GPU PQ row selection: PQ_GPU_SELECT is refused (PQ_READ_ROWS > 0 always selects on the GPU).
if [[ -n "${PQ_GPU_SELECT:-}" ]]; then
    echo "PQ_GPU_SELECT was removed: PQ_READ_ROWS > 0 always selects on the GPU" >&2
    exit 2
fi

# In-memory posting reads: one load option of the library (see the header).
if [[ "${POSTING_IN_MEMORY:-0}" == "1" ]]; then
    ARGS+=(--param PostingInMemory=true)
fi

# --- Toolchain ---------------------------------------------------------------------------------
CONDA_SH="${CONDA_SH:-/home/sukjoon/.local/miniconda3/etc/profile.d/conda.sh}"

# conda's activation reads unset variables, so "nounset" is relaxed around it.
set +u

source "${CONDA_SH}"
conda activate toucann
set -u
export OMP_NUM_THREADS=1

if [[ -e "${OUTPUT_DIR}" ]]; then
    echo "Output ${OUTPUT_DIR} exists; choose another OUTPUT_DIR." >&2
    exit 1
fi
for needed in "${SEARCH_SET_DIR}/workload.json" "${INDEX}/indexloader.ini" "${BINARY}" \
    ${PREFILL_SET:+"${PREFILL_SET}/workload.json"}; do
    if [[ ! -e "${needed}" ]]; then
        echo "Missing ${needed}" >&2
        exit 1
    fi
done

# The working copy every run of this index uses (see the header) and its manifest.
WORK_INDEX="${REUSE_INDEX_DIR:-${WORK_INDEX_ROOT}/$(basename "${INDEX}")}"
WORK_MANIFEST="${WORK_INDEX}.manifest"
GUARD=(python3 -I -B "${SCRIPT_DIR}/index_work_copy.py")

# PRINT_ARGS=1 prints the driver command line and stops before anything is copied or written (a
# dry run to check the arguments; the index path is the working copy the run would use).
if [[ "${PRINT_ARGS:-0}" == "1" ]]; then
    printf '%s\n' "${BINARY}" --index "${WORK_INDEX}" \
        --output "${OUTPUT_DIR}" "${ARGS[@]}" "$@"
    exit 0
fi

# --- Index working copy ------------------------------------------------------------------------
mkdir -p "$(dirname "${OUTPUT_DIR}")"
if [[ -n "${REUSE_INDEX_DIR:-}" ]]; then
    # An explicit directory: record it on first use, guard it like the default copy afterwards.
    if [[ ! -f "${WORK_MANIFEST}" ]]; then
        "${GUARD[@]}" write "${WORK_INDEX}" "${WORK_MANIFEST}"
    fi
elif [[ ! -e "${WORK_INDEX}" ]]; then

    # First run of this index: copy the read-only original once. The copy is made under a
    # temporary name and renamed when complete, so an interrupted copy is never reused; the
    # manifest is written last. Sparse copy: the preallocated posting file has a large unused tail.
    mkdir -p "${WORK_INDEX_ROOT}"
    rm -rf "${WORK_INDEX:?}.partial"
    cp -r --sparse=always "${INDEX}" "${WORK_INDEX}.partial"
    chmod -R u+w "${WORK_INDEX}.partial"
    mv "${WORK_INDEX}.partial" "${WORK_INDEX}"
    "${GUARD[@]}" write "${WORK_INDEX}" "${WORK_MANIFEST}"
    echo "Created the index working copy ${WORK_INDEX} (manifest ${WORK_MANIFEST})"
fi

# Guard before the run: the copy must still be exactly what its manifest recorded.
set +e
"${GUARD[@]}" check "${WORK_INDEX}" "${WORK_MANIFEST}"
guard_status=$?
set -e
if [[ ${guard_status} -ne 0 ]]; then
    echo "The index working copy ${WORK_INDEX} is not as recorded; delete it and its manifest" \
        "(${WORK_MANIFEST}) so that the next run copies the original again." >&2
    exit 3
fi

# Huge pages through glibc's malloc (see the header); only the driver process sees the tunable.
DRIVER_ENV=()
if [[ "${HUGEPAGES:-0}" == "1" ]]; then
    DRIVER_ENV=(GLIBC_TUNABLES=glibc.malloc.hugetlb=1)
fi
# The in-memory store is allocated on the run's NUMA node: log its free memory before the load.
if [[ "${POSTING_IN_MEMORY:-0}" == "1" ]]; then
    echo "PostingInMemory: NUMA free memory before the load:" \
        "$(numactl -H | grep -E '^node [0-9]+ free' | tr '\n' ' ')" >&2
fi

# Run 
set +e
env "${DRIVER_ENV[@]}" "${BINARY}" --index "${WORK_INDEX}" --output "${OUTPUT_DIR}" \
    "${ARGS[@]}" "$@"
status=$?
set -e

# Guard after the run: a search-only run must leave the working copy unchanged. A change is
# reported even when the driver itself succeeded, because later runs would read a modified index.
set +e
"${GUARD[@]}" check "${WORK_INDEX}" "${WORK_MANIFEST}"
guard_status=$?
set -e
if [[ ${guard_status} -ne 0 ]]; then
    echo "The run changed the index working copy ${WORK_INDEX}; delete it and its manifest" \
        "(${WORK_MANIFEST}) before the next run." >&2
    exit 3
fi
exit ${status}
