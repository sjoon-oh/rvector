#!/usr/bin/env bash
# One cell of the RVector run matrix.
#
# Usage: kc/run_matrix.sh [--backing file] <cell> [label]
#   A  driver (SkewSearchWorkloadFloat), KcDataMode=file: the original local posting file
#   B  driver, KcDataMode=KC_MODE: posting bytes from kcstore over gRPC
#   E  kcload --request-mode KC_MODE -> KcSearchServerFloat with KcDataMode=KC_MODE
# B and E also run with KC_TRANSPORT=tcp (gRPC over TCP loopback instead of a unix socket).
# Outputs: /data2/sukjoon/experiments/kcloud-0035/rvector/<name>/ with <name> = A-<label> or
# <cell>-<grpc|opt>-<ram|ssd>-<label> (mode and backing; label default: the start time), or
# exactly KC_OUT_DIR when it is set (it must not exist yet). The last line printed (also
# summary.txt there) is the one-line summary:
#   CELL=<c> label=<l> qps=<window QPS> recall10=<window recall@10> gpu_peak_mib=<MiB>
#   kc_bytes=<window kcnet bytes> aio_bytes=<window local AIO bytes> ...
#
# Backing (--backing or KC_BACKING) of the kcstore object for cells B and E:
#   file    the posting file of the shared index read by kcstore with direct I/O (default)
#   memory  refused: the Wiki posting file is 412 GB, larger than the machine's memory, and
#           there is no compact posting store export
#
# The script takes the shared GPU/RAM lock itself (it re-executes under flock; a caller that
# already holds it sets KC_MATRIX_LOCKED=1), starts and stops kcstore for cells B and E, and runs
# every process (search, kcstore, kcload) on NUMA node 1 + GPU 1.
#
# Per run it also records: fincore of the backing file before and after, numastat, /proc/<pid>/io
# and /proc/<pid>/status of kcstore before it stops, and the kcnet call traces (KC_TRACE).
#
# Index protection: every run reads the shared Wiki index through a view directory under
# <output root>/index-view (symlinks), never the shared directory itself:
#   index-view/file    (cell A) symlinks + private copies of ssdmapping and
#                      ssdmapping_postings_blockpool, the two files a file-mode run rewrites (with
#                      identical bytes) when the index closes;
#   index-view/remote  (cells B, E) symlinks without the posting file and its block pool: a remote
#                      run opens neither, so a missing file proves it.
# Before and after every cell the shared index is checked against its manifest (read-only,
# Scripts/Common/index_work_copy.py check), and after cell A the
# view's two private copies must still hash like the manifest.
#
# Environment (defaults = the plan's settings):
#   PREFILL_STEPS (50), STEPS (20), WARMUP_STEPS (2)      tiny check: 5 / 3 / 1
#   GPU_TARGET_MB (61440), CACHE_ROWS (24576), H (56), WORKERS (8)
#   KC_TRANSPORT  unix (default) | tcp: kcstore also listens on ipv4:127.0.0.1:KC_TCP_PORT and
#                 the search process connects there (the "remote" option check)
#   KC_SERVE_URI  address of KcSearchServer for cell E (default a unix socket); e.g.
#                 ipv4:127.0.0.1:50436 puts kcload -> server on TCP loopback
#   KC_TCP_PORT (50435), KCSTORE_THREADS (16), KCLOAD_EXTRA (extra kcload arguments)
#   KC_READ_THREADS  kcstore's read pool (--read-threads): 64 for backing=file (direct I/O reads
#                 wait on the device), 8 (kcstore's default) for memory
#   KC_WORKER_THREADS (32)  kcnet client threads of the search process (KcWorkerThreads): each
#                 thread carries one blocking read call, so this bounds the remote reads in flight
#                 (the native AIO path has up to 512 searches with their requests in flight)
#   EXTRA_PARAMS  extra "Name=Value" --param entries for the search process (space separated)
#   KC_MODE       grpc (default, baseline gRPC) | grpc-opt (kcnet's optimized path): the data
#                 mode of cells B and E and the request mode of cell E
#   KC_BACKING    file (default) | memory (refused, see above); --backing overrides it
#   KC_ZIPF       0.6 (default) | 0.3 | 0.99: the Zipf stream of the measured and prefill sets
#   KC_OUT_DIR    exact output folder; default <root>/<cell>-<label>
#   KC_TRACE      1 (default) writes the kcnet per-call traces (kcstore --trace-file, the search
#                 process's KC_TRACE_FILE); 0 = off. kcload keeps its own per-call calls.csv.
#   KC_TRACE_DIR  folder of the trace files (default the output folder); a caller may put them
#                 on tmpfs during the run and move them into the output folder afterwards
#   HEAD_LAYOUT   head router layout file [/data2/sukjoon/kcloud-experiments/layouts/
#                 wiki_21m_r8_p64.head-matrix-layout]; the first run builds and saves it when
#                 it is missing
set -euo pipefail

# ---- Arguments: [--backing VALUE] <cell> [label] ----------------------------------------------
ORIG_ARGS=("$@")
POSITIONAL=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --backing) KC_BACKING="${2:?--backing needs file or memory}"; shift 2 ;;
        *) POSITIONAL+=("$1"); shift ;;
    esac
done
CELL="${POSITIONAL[0]:?usage: run_matrix.sh [--backing file] <A|B|E> [label]}"
LABEL="${POSITIONAL[1]:-$(date +%Y%m%d-%H%M%S)}"
KC_BACKING="${KC_BACKING:-file}"
case "${KC_BACKING}" in
    file) ;;
    memory)
        echo "backing=memory is not available for RVector: the Wiki posting file is 412 GB" >&2
        exit 2
        ;;
    *) echo "KC_BACKING must be file or memory (got ${KC_BACKING})" >&2; exit 2 ;;
esac
# Checked before the lock is taken; the set names are derived from it further below.
case "${KC_ZIPF:-0.6}" in
    0.3|0.6|0.99) ;;
    *) echo "KC_ZIPF must be 0.3, 0.6 or 0.99 (got ${KC_ZIPF})" >&2; exit 2 ;;
esac

# ---- The shared lock (one heavy run at a time on this machine) ---------------------------------
WORKSPACE=/home/sukjoon/Workspace/ToucANN/kcloud-native/workspace
LOCK="${WORKSPACE}/.locks/gpu1-heavy.lock"
if [[ -z "${KC_MATRIX_LOCKED:-}" ]]; then
    export KC_MATRIX_LOCKED=1
    echo "waiting for ${LOCK} ($(date --iso-8601=seconds))"
    exec flock "${LOCK}" "$0" "${ORIG_ARGS[@]}"
fi

# ---- Fixed paths --------------------------------------------------------------------------------
REPO="${WORKSPACE}/toucann-remote"
BIN="${REPO}/Release-kc"
KCNET_BUILD="${WORKSPACE}/kcnet/build"
INDEX_SHARED=/data2/sukjoon/compare-claude/analysis/0020-spann/index/wikiskew/b21M_p64
MANIFEST="${INDEX_SHARED}.manifest"
OUT_ROOT=/data2/sukjoon/experiments/kcloud-0035/rvector
VIEW_ROOT="${OUT_ROOT}/index-view"
FILE_VIEW="${VIEW_ROOT}/file/b21M_p64"
REMOTE_VIEW="${VIEW_ROOT}/remote/b21M_p64"

# Workload: the driver reads the similarity-skew sets, kcload the nested sets; the nested step
# files are symbolic links to the same skew step files, so both send identical queries.
KC_ZIPF="${KC_ZIPF:-0.6}"
case "${KC_ZIPF}" in
    0.3) ZIPF_TAG=z03 ;;
    0.6) ZIPF_TAG=z06 ;;
    0.99) ZIPF_TAG=z099 ;;
    *) echo "KC_ZIPF must be 0.3, 0.6 or 0.99 (got ${KC_ZIPF})" >&2; exit 2 ;;
esac
SKEW_FAMILY=/data2/sukjoon/workloads/similarity-skew/wiki_21m/workloads
SKEW_SET="${SKEW_FAMILY}/wiki_21m_s1_trivia_workload/external/u0"
SKEW_PREFILL="${SKEW_FAMILY}/wiki_21m_s1_trivia_prefill/external/u0"
NESTED_ROOT=/data2/sukjoon/compare-claude/workloads/wikiskew_nested
NESTED_SET="${NESTED_ROOT}/base_21M/upd_0/random/set_s1_ext_${ZIPF_TAG}"
NESTED_PREFILL="${NESTED_ROOT}/prefill_21M/set_s1_ext_${ZIPF_TAG}"
STREAM="stream_zipf_${KC_ZIPF}"

# Placement: GPU 1 and NUMA node 1 for every process. kcstore prefers node 1
# memory but may spill to node 0 (--preferred, never --membind, so it cannot be OOM-killed by
# the bind); kcload shares node 1's CPUs with the search process.
GPU_UUID=GPU-3c89c7f4-8ca4-73ca-7a67-47872acb6d70
SEARCH_NUMA=(numactl --cpunodebind=1 --membind=1)
STORE_NUMA=(numactl --cpunodebind=1 --preferred=1)
NODE1_CPUS=16-31,48-63

# Sockets of this script's processes.
RUNTIME_DIR="/run/user/$(id -u)"
STORE_SOCKET="unix:${RUNTIME_DIR}/kcstore-rvector.sock"
SEARCH_SOCKET="unix:${RUNTIME_DIR}/kcsearch-rvector.sock"
SEARCH_ADDRESS="${KC_SERVE_URI:-${SEARCH_SOCKET}}"
KC_TCP_PORT="${KC_TCP_PORT:-50435}"

# ---- Settings ------------------------------------------------------------------------------------
PREFILL_STEPS="${PREFILL_STEPS:-50}"
STEPS="${STEPS:-20}"
WARMUP_STEPS="${WARMUP_STEPS:-2}"
GPU_TARGET_MB="${GPU_TARGET_MB:-61440}"
CACHE_ROWS="${CACHE_ROWS:-24576}"
H="${H:-56}"
WORKERS="${WORKERS:-8}"
KC_TRANSPORT="${KC_TRANSPORT:-unix}"
KCSTORE_THREADS="${KCSTORE_THREADS:-16}"
# kcstore's read pool: direct I/O needs many reads in flight; memory copies do not.
if [[ "${KC_BACKING}" == file ]]; then
    KCSTORE_READ_THREADS="${KC_READ_THREADS:-64}"
else
    KCSTORE_READ_THREADS="${KC_READ_THREADS:-8}"
fi
KC_WORKER_THREADS="${KC_WORKER_THREADS:-32}"

# Index load and QueryCache parameters (H 56, P automatic, m 10, probe 64,
# PQ m64 with a selective read of 128 rows, slots / window / CpuSearchMaxActive 8 / 8 / 64,
# IOThreadsPerHandler 545).
LOAD_ARGS=(--workers "${WORKERS}" --k 10 --h "${H}" --max-check 1024 --ratio 10000
           --cache-rows "${CACHE_ROWS}" --gpu-target-mb "${GPU_TARGET_MB}")

# Head router layout: imported when the file exists; otherwise the first run builds it on the
# GPU (k-means, mode auto) and saves it there, and later runs import it.
LAYOUT_ROOT=/data2/sukjoon/kcloud-experiments/layouts
HEAD_LAYOUT="${HEAD_LAYOUT:-${LAYOUT_ROOT}/wiki_21m_r8_p64.head-matrix-layout}"
mkdir -p "$(dirname "${HEAD_LAYOUT}")"
if [[ -s "${HEAD_LAYOUT}" ]]; then
    LAYOUT_PARAMS=(HeadMatrixLayoutMode=import)
else
    LAYOUT_PARAMS=(HeadMatrixLayoutMode=auto HeadMatrixLayoutSave=true)
fi
PARAMS=(DisableCheckpoint=true
        QueryCacheRadiusPolicy=head_min
        PqSideDirectory=/data2/sukjoon/toucann-claude/pq-side/wiki_21m_r8_p64-m64
        PqSideSubspaces=64
        "HeadMatrixLayoutFile=${HEAD_LAYOUT}"
        "${LAYOUT_PARAMS[@]}"
        QueryCachePqReadRows=128
        HeadMatrixProbeCount=64
        QueryCacheMinSelectedRows=10
        QueryCacheMaxPostingsPerRow=0
        QueryCacheGpuSlots=8
        QueryCacheBatchWindow=8
        CpuSearchMaxActive=64
        IOThreadsPerHandler=545)

# ---- Cell definitions ----------------------------------------------------------------------------
KC_MODE="${KC_MODE:-grpc}"
if [[ "${KC_MODE}" != grpc && "${KC_MODE}" != grpc-opt ]]; then
    echo "KC_MODE must be grpc or grpc-opt (got ${KC_MODE})" >&2
    exit 2
fi
case "${CELL}" in
    A) DATA_MODE=file; REQUEST=inproc ;;
    B) DATA_MODE="${KC_MODE}"; REQUEST=inproc ;;
    E) DATA_MODE="${KC_MODE}"; REQUEST="${KC_MODE}" ;;
    *) echo "unknown cell ${CELL} (A, B or E)" >&2; exit 2 ;;
esac

# Default folder name: the mode (grpc | opt) and the backing (ram | ssd) of the remote cells.
if [[ "${CELL}" == A ]]; then
    RUN_NAME="A-${LABEL}"
else
    MODE_TAG="${KC_MODE/grpc-opt/opt}"
    BACKING_TAG=ssd
    [[ "${KC_BACKING}" == memory ]] && BACKING_TAG=ram
    RUN_NAME="${CELL}-${MODE_TAG}-${BACKING_TAG}-${LABEL}"
fi
OUT="${KC_OUT_DIR:-${OUT_ROOT}/${RUN_NAME}}"
if [[ -e "${OUT}" ]]; then
    echo "${OUT} exists; choose another label (or another KC_OUT_DIR)" >&2
    exit 2
fi
mkdir -p "${OUT}"
exec > >(tee -a "${OUT}/console.log") 2>&1
echo "cell ${CELL} label ${LABEL}: data ${DATA_MODE}, request ${REQUEST}, output ${OUT}"

# kcnet per-call traces: kcstore writes one record per served request
# (--trace-file), the search process one per remote read call (KC_TRACE_FILE; %p = its pid).
KC_TRACE="${KC_TRACE:-1}"
TRACE_DIR="${KC_TRACE_DIR:-${OUT}}"
STORE_TRACE_ARGS=()
SEARCH_TRACE_ENV=()
if [[ "${KC_TRACE}" == 1 ]]; then
    mkdir -p "${TRACE_DIR}"
    STORE_TRACE_ARGS=(--trace-file "${TRACE_DIR}/kcstore.kctrace")
    SEARCH_TRACE_ENV=("KC_TRACE_FILE=${TRACE_DIR}/client-%p.kctrace")
fi

# The store address the search process uses (unix socket, or TCP loopback for the remote check).
if [[ "${KC_TRANSPORT}" == "tcp" ]]; then
    STORE_ADDRESS="ipv4:127.0.0.1:${KC_TCP_PORT}"
else
    STORE_ADDRESS="${STORE_SOCKET}"
fi

# Mode parameters of the search process.
if [[ "${DATA_MODE}" != "file" ]]; then
    PARAMS+=(KcDataMode="${DATA_MODE}" KcStoreAddress="${STORE_ADDRESS}"
             KcPostingObject=rvector-postings KcWorkerThreads="${KC_WORKER_THREADS}")
fi
for entry in ${EXTRA_PARAMS:-}; do
    PARAMS+=("${entry}")
done
PARAM_ARGS=()
for entry in "${PARAMS[@]}"; do
    PARAM_ARGS+=(--param "${entry}")
done

{
    echo "CELL=${CELL}"
    echo "LABEL=${LABEL}"
    echo "DATA_MODE=${DATA_MODE}"
    echo "REQUEST=${REQUEST}"
    echo "KC_TRANSPORT=${KC_TRANSPORT}"
    echo "KC_MODE=${KC_MODE}"
    echo "KC_BACKING=${KC_BACKING}"
    echo "KCSTORE_THREADS=${KCSTORE_THREADS}"
    echo "KCSTORE_READ_THREADS=${KCSTORE_READ_THREADS}"
    echo "KC_ZIPF=${KC_ZIPF}"
    echo "HEAD_LAYOUT=${HEAD_LAYOUT}"
    echo "STORE_ADDRESS=${STORE_ADDRESS}"
    echo "SEARCH_ADDRESS=${SEARCH_ADDRESS}"
    printf 'LAYOUT_PARAM=%s\n' "${LAYOUT_PARAMS[@]}"
    echo "PREFILL_STEPS=${PREFILL_STEPS}"
    echo "STEPS=${STEPS}"
    echo "WARMUP_STEPS=${WARMUP_STEPS}"
    echo "GPU_TARGET_MB=${GPU_TARGET_MB}"
    echo "CACHE_ROWS=${CACHE_ROWS}"
    echo "H=${H}"
    echo "WORKERS=${WORKERS}"
    echo "STREAM=${STREAM}"
    printf 'PARAM=%s\n' "${PARAMS[@]}"
} > "${OUT}/settings.env"

# ---- Helpers -------------------------------------------------------------------------------------
STORE_PID=""
SAMPLER_PID=""

# Read-only manifest check of the shared index (content hash for files up to 8 GiB, modification
# time for the posting file and the head vectors).
guard_shared_index() {
    local when="$1"
    if ! python3 -I -B "${REPO}/Scripts/Common/index_work_copy.py" check "${INDEX_SHARED}" \
            "${MANIFEST}"; then
        echo "GUARD_FAILED ${when}: the shared index differs from ${MANIFEST}" >&2
        return 1
    fi
    echo "guard ${when}: shared index unchanged"
}

# The sha256 that the manifest records for a file of the shared index.
manifest_sha() {
    awk -F'\t' -v name="$1" '$1 == name { sub("sha256:", "", $3); print $3 }' "${MANIFEST}"
}

# The view's private copies must still equal the shared files (a file-mode run rewrites them).
check_file_view() {
    local name sum
    for name in ssdmapping ssdmapping_postings_blockpool; do
        sum="$(sha256sum "${FILE_VIEW}/${name}" | cut -d' ' -f1)"
        if [[ "${sum}" != "$(manifest_sha "${name}")" ]]; then
            echo "VIEW_CHANGED ${FILE_VIEW}/${name} no longer equals the shared index" >&2
            return 1
        fi
    done
    echo "file view copies unchanged"
}

# Creates the two view directories once (see the header).
make_views() {
    local entry name
    if [[ ! -e "${FILE_VIEW}.ready" ]]; then
        rm -rf "${FILE_VIEW}"
        mkdir -p "${FILE_VIEW}"
        for entry in "${INDEX_SHARED}"/*; do
            name="$(basename "${entry}")"
            case "${name}" in
                ssdmapping|ssdmapping_postings_blockpool) cp "${entry}" "${FILE_VIEW}/${name}" ;;
                *) ln -s "${entry}" "${FILE_VIEW}/${name}" ;;
            esac
        done
        check_file_view
        touch "${FILE_VIEW}.ready"
    fi
    if [[ ! -e "${REMOTE_VIEW}.ready" ]]; then
        rm -rf "${REMOTE_VIEW}"
        mkdir -p "${REMOTE_VIEW}"
        for entry in "${INDEX_SHARED}"/*; do
            name="$(basename "${entry}")"
            case "${name}" in
                ssdmapping_postings|ssdmapping_postings_blockpool) ;;
                *) ln -s "${entry}" "${REMOTE_VIEW}/${name}" ;;
            esac
        done
        touch "${REMOTE_VIEW}.ready"
    fi
}

# Every entry of the remote view must still be a symbolic link (nothing created or replaced).
check_remote_view() {
    local found
    found="$(find "${REMOTE_VIEW}" -mindepth 1 -maxdepth 1 ! -type l -printf '%f ')"
    if [[ -n "${found}" ]]; then
        echo "VIEW_CHANGED ${REMOTE_VIEW} now holds regular entries: ${found}" >&2
        return 1
    fi
    echo "remote view unchanged (no posting file, symlinks only)"
}

start_gpu_sampler() {
    nvidia-smi --id="${GPU_UUID}" --query-gpu=timestamp,memory.used \
        --format=csv,noheader,nounits -lms 500 > "${OUT}/gpu-memory.csv" 2>&1 &
    SAMPLER_PID=$!
}

stop_gpu_sampler() {
    if [[ -n "${SAMPLER_PID}" ]]; then
        kill "${SAMPLER_PID}" 2>/dev/null || true
        wait "${SAMPLER_PID}" 2>/dev/null || true
        SAMPLER_PID=""
    fi
}

# Page-cache residency of the backing file (direct I/O must leave it unchanged); WHEN = before
# or after.
record_backing_cache() {
    local when="$1"
    fincore --bytes --output RES,PAGES,SIZE,FILE "${INDEX_SHARED}/ssdmapping_postings" \
        > "${OUT}/fincore-${when}.txt" 2>&1 || true
}

# kcstore's memory placement and I/O counters, taken just before it stops.
record_store_stats() {
    [[ -n "${STORE_PID}" ]] || return 0
    numastat -p "${STORE_PID}" > "${OUT}/kcstore-numastat.txt" 2>&1 || true
    cat "/proc/${STORE_PID}/io" > "${OUT}/kcstore-proc-io.txt" 2>&1 || true
    grep -E '^(VmRSS|VmHWM|RssAnon|RssFile)' "/proc/${STORE_PID}/status" \
        > "${OUT}/kcstore-proc-status.txt" 2>&1 || true
}

# Starts kcstore on NUMA node 1 with the posting file of the shared index as one object of the
# chosen backing (file = direct I/O reads) and waits for KCSTORE_READY.
start_kcstore() {
    local object="rvector-postings=${INDEX_SHARED}/ssdmapping_postings,backing=${KC_BACKING}"
    local arguments=(--listen "${STORE_SOCKET}" --threads "${KCSTORE_THREADS}"
                     --read-threads "${KCSTORE_READ_THREADS}" --cpus "${NODE1_CPUS}"
                     --object "${object}")
    arguments+=("${STORE_TRACE_ARGS[@]}")
    local waited=0
    if [[ "${KC_TRANSPORT}" == "tcp" ]]; then
        arguments+=(--listen "ipv4:127.0.0.1:${KC_TCP_PORT}")
    fi
    echo "kcstore ${arguments[*]}" > "${OUT}/kcstore-command.txt"

    "${STORE_NUMA[@]}" "${KCNET_BUILD}/kcstore" "${arguments[@]}" > "${OUT}/kcstore.log" 2>&1 &
    STORE_PID=$!

    # A file-backed object only opens its file; the 30 min limit covers a slow, loaded machine.
    until grep -q KCSTORE_READY "${OUT}/kcstore.log"; do
        if ! kill -0 "${STORE_PID}" 2>/dev/null; then
            echo "kcstore exited before it was ready:" >&2
            tail -n 20 "${OUT}/kcstore.log" >&2
            return 1
        fi
        if (( waited >= 1800 )); then
            echo "kcstore not ready after ${waited} s" >&2
            return 1
        fi
        sleep 1
        waited=$(( waited + 1 ))
    done
    echo "kcstore ready after ${waited} s (pid ${STORE_PID})"
}

stop_kcstore() {
    if [[ -n "${STORE_PID}" ]]; then
        record_store_stats
        kill -TERM "${STORE_PID}" 2>/dev/null || true
        wait "${STORE_PID}" 2>/dev/null || true
        echo "kcstore stopped"
        STORE_PID=""
    fi
}

cleanup() {
    stop_gpu_sampler
    stop_kcstore
}
trap cleanup EXIT

# ---- Preconditions -------------------------------------------------------------------------------
for needed in "${BIN}/SkewSearchWorkloadFloat" "${MANIFEST}"; do
    [[ -e "${needed}" ]] || { echo "missing ${needed}" >&2; exit 2; }
done
if [[ "${DATA_MODE}" != "file" && ! -e "${KCNET_BUILD}/READY" ]]; then
    echo "kcnet is not built (${KCNET_BUILD}/READY missing)" >&2
    exit 2
fi
# GPU 1 must be free; the previous lock holder's process may need a few seconds to release it.
for attempt in $(seq 1 30); do
    used="$(nvidia-smi --id="${GPU_UUID}" --query-gpu=memory.used --format=csv,noheader,nounits)"
    (( used <= 1024 )) && break
    sleep 2
done
if (( used > 1024 )); then
    echo "GPU 1 is in use (${used} MiB); not starting" >&2
    exit 3
fi

make_views
guard_shared_index before
export CUDA_VISIBLE_DEVICES="${GPU_UUID}"
export OMP_NUM_THREADS=1

if [[ "${DATA_MODE}" == "file" ]]; then
    INDEX_VIEW="${FILE_VIEW}"
else
    INDEX_VIEW="${REMOTE_VIEW}"
    record_backing_cache before
    start_kcstore
fi

set +u
source /home/sukjoon/.local/miniconda3/etc/profile.d/conda.sh
conda activate toucann
set -u

# ---- The run -------------------------------------------------------------------------------------
started="$(date +%s)"
start_gpu_sampler
status=0

if [[ "${REQUEST}" == "inproc" ]]; then
    # Driver: prefill PREFILL_STEPS steps of the prefill stream, then STEPS measured steps with
    # WARMUP_STEPS warm-up steps, stream recall and the FBSTRM01 ids.
    DRIVER=("${BIN}/SkewSearchWorkloadFloat" --index "${INDEX_VIEW}" --output "${OUT}/driver"
            --search-set "${SKEW_SET}" --stream "${STREAM}"
            --warmup-steps "${WARMUP_STEPS}" --steps "${STEPS}"
            --prefill-set "${SKEW_PREFILL}" --prefill-max-steps "${PREFILL_STEPS}"
            --stream-recall 1 --stream-results-out "${OUT}/stream_results.bin"
            "${LOAD_ARGS[@]}" "${PARAM_ARGS[@]}")
    printf '%s\n' env "${SEARCH_TRACE_ENV[@]}" "${SEARCH_NUMA[@]}" "${DRIVER[@]}" \
        > "${OUT}/command.txt"
    set +e
    env "${SEARCH_TRACE_ENV[@]}" "${SEARCH_NUMA[@]}" "${DRIVER[@]}" > "${OUT}/driver.log" 2>&1 &
    driver_pid=$!
    wait "${driver_pid}"
    status=$?
    set -e
    tail -n 3 "${OUT}/driver.log"
else
    # Serve mode: the server loads the index (same options), kcload drives it (both on node 1).
    SERVER=("${BIN}/KcSearchServerFloat" --index "${INDEX_VIEW}" --output "${OUT}/server"
            --listen "${SEARCH_ADDRESS}" --max-batch 10000 "${LOAD_ARGS[@]}" "${PARAM_ARGS[@]}")
    printf '%s\n' env "${SEARCH_TRACE_ENV[@]}" "${SEARCH_NUMA[@]}" "${SERVER[@]}" \
        > "${OUT}/server-command.txt"
    env "${SEARCH_TRACE_ENV[@]}" "${SEARCH_NUMA[@]}" "${SERVER[@]}" > "${OUT}/server.log" 2>&1 &
    server_pid=$!

    # The index load takes about a minute; wait for the server's ready line (at most 20 min).
    waited=0
    until grep -q KCSERVE_READY "${OUT}/server.log"; do
        if ! kill -0 "${server_pid}" 2>/dev/null || (( waited >= 1200 )); then
            echo "KcSearchServer did not become ready:" >&2
            tail -n 20 "${OUT}/server.log" >&2
            kill -TERM "${server_pid}" 2>/dev/null || true
            exit 1
        fi
        sleep 1
        waited=$(( waited + 1 ))
    done
    echo "KcSearchServer ready after ${waited} s (pid ${server_pid})"

    LOAD=("${KCNET_BUILD}/kcload" --server "${SEARCH_ADDRESS}" --request-mode "${REQUEST}"
          --set "${NESTED_SET}" --steps "1:${STEPS}"
          --prefill-set "${NESTED_PREFILL}" --prefill-steps "${PREFILL_STEPS}"
          --batch 10000 --k 10 --warmup-steps "${WARMUP_STEPS}" --out "${OUT}/kcload"
          --cpus "${NODE1_CPUS}" --settle-seconds 5 --shutdown-at-end)
    for extra in ${KCLOAD_EXTRA:-}; do
        LOAD+=("${extra}")
    done
    printf '%s\n' "${STORE_NUMA[@]}" "${LOAD[@]}" > "${OUT}/kcload-command.txt"
    set +e
    "${STORE_NUMA[@]}" "${LOAD[@]}" > "${OUT}/kcload.log" 2>&1
    status=$?
    set -e
    tail -n 3 "${OUT}/kcload.log"

    # kcload --shutdown-at-end ends the server's serve loop (Shutdown RPC); it then writes
    # server-summary.json and exits. SIGTERM only if it is still running after 120 s (or kcload
    # failed before it could send Shutdown).
    waited=0
    while kill -0 "${server_pid}" 2>/dev/null && (( waited < 120 )); do
        sleep 1
        waited=$(( waited + 1 ))
    done
    if kill -0 "${server_pid}" 2>/dev/null; then
        echo "KcSearchServer still running after kcload; sending SIGTERM"
        kill -TERM "${server_pid}" 2>/dev/null || true
    fi
    set +e
    wait "${server_pid}"
    server_status=$?
    set -e
    echo "KcSearchServer exit ${server_status}"
    if (( status == 0 && server_status != 0 )); then
        status="${server_status}"
    fi
fi

stop_gpu_sampler
ended="$(date +%s)"
if [[ -n "${STORE_PID}" ]]; then
    stop_kcstore
    record_backing_cache after
fi
echo "run ${status}, $(( ended - started )) s"

# ---- After the run: protection checks and the summary --------------------------------------------
guard_ok=1
guard_shared_index after || guard_ok=0
if [[ "${DATA_MODE}" == "file" ]]; then
    check_file_view || guard_ok=0
else
    check_remote_view || guard_ok=0
fi

{
    echo "started=${started}"
    echo "ended=${ended}"
    echo "exit_status=${status}"
    echo "guard_ok=${guard_ok}"
} > "${OUT}/run-status.env"

python3 -I -B "${REPO}/kc/cell_summary.py" "${OUT}" "${CELL}" "${LABEL}" | tee "${OUT}/summary.txt"
if (( status != 0 || guard_ok == 0 )); then
    exit 1
fi
