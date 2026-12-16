#!/usr/bin/env bash
# Quick test of RVector on SIFT 1M with the posting data served remotely by kcstore (kcnet).
#
# Steps, in this order (a step whose output already exists is skipped, except build and run):
#   build     builds this repository with the kcnet adapters (RVECTOR_KC=ON) into Release-kc/;
#             kcnet must already be built (kcnet/README.md)
#   data      the first 1,000,000 BigANN SIFT base vectors and the 10,000 public queries
#   workload  base set, measured workload (Zipf 0.9 stream with exact ground truth) and the cache
#             prefill workload (the same groups with new member vectors, no ground truth)
#   index     SPANN index (ssdserving) and its indexloader.ini
#   pq        PQ side files (16 code bytes per vector)
#   run       kcstore serves the posting file; the search benchmark loads the index without its
#             posting file and reads postings from kcstore over gRPC (KcDataMode=grpc-opt). It first
#             fills the GPU query cache with the prefill stream (saved under cache-snapshots/, so a
#             later run restores it instead of prefilling again), then measures the workload stream.
#
# Usage: Scripts/quick_test_1m_remote.sh [build] [data] [workload] [index] [pq] [run]
#        (no step = all steps)
# Environment (defaults):
#   DATA=$HOME/rvector-data   data, index and results; a local SSD (O_DIRECT), not tmpfs
#   KCNET=<repo>/../kcnet     kcnet tree with build/kcstore and build/libkcclient.so
#   GPU=0                     GPU (nvidia-smi number) for the ground truth and the search
#   CUDA_ARCH=120             CMAKE_CUDA_ARCHITECTURES of the build (90 H100, 89 L40S, 86 A6000)
# Run it in a shell where `conda activate toucann` was done.
set -euo pipefail

RVECTOR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA="${DATA:-${HOME}/rvector-data}"
KCNET="${KCNET:-${RVECTOR}/../kcnet}"
GPU="${GPU:-0}"
CUDA_ARCH="${CUDA_ARCH:-120}"
BIN="${RVECTOR}/Release-kc"

# Data layout below DATA.
SIFT="${DATA}/sift"
CONFIG="${DATA}/config"
FAMILY_ROOT="${DATA}/workloads/sift1m/workloads"
SEARCH_SET="${FAMILY_ROOT}/sift1m_workload/o50/g100/u0"
PREFILL_SET="${FAMILY_ROOT}/sift1m_prefill/o50/g100/u0"
INDEX="${DATA}/index/sift1m"
REMOTE_VIEW="${DATA}/index-remote/sift1m"
PQ_SIDE="${DATA}/pq-side/sift1m-m16"
STREAM=stream_zipf_0.99

export CUDA_VISIBLE_DEVICES="${GPU}"
export PYTHONPATH="${RVECTOR}/Scripts/Workload/python"

# ---- build ---------------------------------------------------------------------------------------
step_build() {
    if [[ ! -e "${KCNET}/build/libkcclient.so" || ! -e "${KCNET}/build/kcstore" ]]; then
        echo "kcnet is not built in ${KCNET}/build (see kcnet/README.md)" >&2
        return 1
    fi

    cmake -S "${RVECTOR}" -B "${RVECTOR}/build-kc" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
        -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
        -DRVECTOR_KC=ON \
        -DKCNET_DIR="${KCNET}" \
        -DRVECTOR_OUTPUT_DIR="${BIN}"
    ninja -C "${RVECTOR}/build-kc" ssdserving pqsidebuilder SkewSearchWorkload
}

# ---- data ----------------------------------------------------------------------------------------
step_data() {
    local url=https://dl.fbaipublicfiles.com/billion-scale-ann-benchmarks/bigann
    mkdir -p "${SIFT}"

    if [[ ! -s "${SIFT}/query.public.10K.u8bin" ]]; then
        curl -fo "${SIFT}/query.public.10K.u8bin" "${url}/query.public.10K.u8bin"
    fi

    # A .u8bin file is an 8-byte header (uint32 rows, uint32 dimensions) and the vectors: the first
    # 1M vectors are the first 8 + 1,000,000 x 128 bytes; the header is then set to 1M rows.
    if [[ ! -s "${SIFT}/base.1M.u8bin" ]]; then
        curl -fo "${SIFT}/base.1M.u8bin" -r 0-128000007 "${url}/base.1B.u8bin"
        python3 -c "import struct, sys; f = open(sys.argv[1], 'r+b'); f.write(struct.pack('<II', 1000000, 128))" \
            "${SIFT}/base.1M.u8bin"
    fi
}

# ---- workload ------------------------------------------------------------------------------------
step_workload() {
    mkdir -p "${CONFIG}"

    # Base set: the 1M vectors, copied to workloads/sift1m/base.u8bin (row i = vector id i).
    cat > "${CONFIG}/sift1m_base_set.ini" << EOF
[input]
raw_file = ${SIFT}/base.1M.u8bin
metric = l2

[partition]
seed = 1
num_base = 1000000
base_selection = prefix

[output]
dir = ${DATA}/workloads
name = sift1m
EOF

    # Measured workload: 1,000 public queries as group seeds, 100 similar queries per seed (each
    # shares on average 5 of its top-10 answers with its seed), a Zipf 0.9 stream of 100,000
    # queries in 10 steps and the exact top-120 of every stream query (GPU).
    cat > "${CONFIG}/sift1m_workload.ini" << EOF
[workload]
name = sift1m_workload

[base_set]
dir = ${DATA}/workloads/sift1m

[seeds]
mode = public_queries
query_file = ${SIFT}/query.public.10K.u8bin
num_groups = 1000
seed = 1

[groups]
group_size = 100
neighbours = 100
target_overlap = 0.5
calibration_queries = 200

[stream]
total_requests = 100000
num_steps = 10
zipf_exponents = 0.9
seed = 31

[evaluation]
eval_k = 100

[groundtruth]
stream_groundtruth = true
stream_k = 120
device = gpu

[parallel]
gpus = ${GPU}
numa_node = none
EOF

    # Cache prefill workload: the seeds of the measured workload in its group order and the same
    # stream seed (so the same groups are popular), but new member vectors (another member seed,
    # seeds not included), 200,000 queries in 20 steps and no ground truth.
    cat > "${CONFIG}/sift1m_prefill_workload.ini" << EOF
[workload]
name = sift1m_prefill

[base_set]
dir = ${DATA}/workloads/sift1m

[seeds]
mode = public_queries
query_file = ${SEARCH_SET}/seeds.u8bin
num_groups = all
seed = 12

[groups]
group_size = 100
include_original = false
neighbours = 100
target_overlap = 0.5
calibration_queries = 200

[stream]
total_requests = 200000
num_steps = 20
zipf_exponents = 0.9
seed = 31

[evaluation]
eval_k = 100

[groundtruth]
stream_groundtruth = false
device = gpu

[parallel]
gpus = ${GPU}
numa_node = none
EOF

    # The generator never overwrites a base set or a family, so existing ones are kept.
    [[ -d "${DATA}/workloads/sift1m" ]] ||
        python3 -m generator base-set --config "${CONFIG}/sift1m_base_set.ini"
    [[ -d "${FAMILY_ROOT}/sift1m_workload" ]] ||
        python3 -m generator workload --config "${CONFIG}/sift1m_workload.ini"
    [[ -d "${FAMILY_ROOT}/sift1m_prefill" ]] ||
        python3 -m generator workload --config "${CONFIG}/sift1m_prefill_workload.ini"
}

# ---- index ---------------------------------------------------------------------------------------
step_index() {
    if [[ -e "${INDEX}/indexloader.ini" ]]; then
        echo "index exists: ${INDEX}"
        return 0
    fi

    mkdir -p "${INDEX}/tmpdir"

    # The settings of the SIFT 100M index (Scripts/Config/sift1b_100M_skew_fileio_build.ini) with
    # the paths, the vector count and the posting file sizes set for 1M vectors. Only whole lines
    # starting with ';' are comments.
    cat > "${CONFIG}/sift1m_build.ini" << EOF
[Base]
ValueType=UInt8
DistCalcMethod=L2
IndexAlgoType=BKT
Dim=128
VectorPath=${DATA}/workloads/sift1m/base.u8bin
VectorType=DEFAULT
VectorSize=1000000
VectorDelimiter=
QueryPath=${SIFT}/query.public.10K.u8bin
QueryType=DEFAULT
QuerySize=10000
QueryDelimiter=
IndexDirectory=${INDEX}
HeadVectorIDs=head_vectors_ID_UInt8_L2_base_100M.bin
HeadVectors=head_vectors_UInt8_L2_base_100M.bin
HeadIndexFolder=head_index

[SelectHead]
isExecute=true
TreeNumber=1
BKTKmeansK=32
BKTLeafSize=8
SamplesNumber=1000
NumberOfThreads=32
Ratio=0.1
SelectDynamically=true
SelectThreshold=12
SplitFactor=9
SplitThreshold=18
RecursiveCheckSmallCluster=true
CalcStd=true
PrintSizeCount=true
SaveBKT=false
AnalyzeOnly=false
NoOutput=false

[BuildHead]
isExecute=true
NumberOfThreads=32
NeighborhoodSize=32
TPTNumber=32
TPTLeafSize=2000
RefineIterations=3
MaxCheck=16324
MaxCheckForRefineGraph=16324

[BuildSSDIndex]
Storage=FILEIO
SpdkBatchSize=64
StartFileSizeGB=4
GrowthFileSizeGB=4
MaxFileSizeGB=64
Update=false
LatencyLimit=1000
AsyncMergeInSearch=false
ChecksumInRead=false
isExecute=true
BuildSsdIndex=true
InternalResultNum=64
ReplicaCount=8
RNGFactor=1.0
MaxCheck=8192
HashTableExponent=4
PostingPageLimit=4
NumberOfThreads=32
ExcludeHead=true
OutputEmptyReplicaID=1
TmpDir=${INDEX}/tmpdir
SearchInternalResultNum=64
SearchPostingPageLimit=4
MaxDistRatio=10000
ResultNum=10
EOF

    "${BIN}/ssdserving" "${CONFIG}/sift1m_build.ini"
    python3 "${RVECTOR}/Scripts/Common/make_indexloader.py" "${CONFIG}/sift1m_build.ini"
}

# ---- pq ------------------------------------------------------------------------------------------
step_pq() {
    if [[ -d "${PQ_SIDE}" ]]; then
        echo "PQ side files exist: ${PQ_SIDE}"
        return 0
    fi

    "${BIN}/pqsidebuilder" --index "${INDEX}" \
        --config "${RVECTOR}/Scripts/Config/sift1b_100M_pqside_m16.ini" --output "${PQ_SIDE}"
}

# ---- run -----------------------------------------------------------------------------------------
step_run() {
    local name
    name="sift1m-remote-$(date +%Y%m%d-%H%M%S)"
    local run="${DATA}/runs/${name}"
    local socket="unix:${XDG_RUNTIME_DIR:-/tmp}/rvector-kcstore-$$.sock"
    mkdir -p "${DATA}/runs" "${DATA}/cache-snapshots"

    # Remote view of the index: links to every index file except the posting file and its block
    # pool, which the search reads from kcstore instead.
    if [[ ! -d "${REMOTE_VIEW}" ]]; then
        mkdir -p "${REMOTE_VIEW}"
        local entry
        for entry in "${INDEX}"/*; do
            case "$(basename "${entry}")" in
                ssdmapping_postings | ssdmapping_postings_blockpool) ;;
                *) ln -s "${entry}" "${REMOTE_VIEW}/" ;;
            esac
        done
    fi

    # kcstore serves the posting file as object rvector-postings (direct I/O reads) and prints
    # KCSTORE_READY when it accepts requests; it is stopped when this script exits.
    "${KCNET}/build/kcstore" --listen "${socket}" --read-threads 16 \
        --object "rvector-postings=${INDEX}/ssdmapping_postings,backing=file" \
        > "${run}.kcstore.log" 2>&1 &
    local store_pid=$!
    trap "kill ${store_pid} 2> /dev/null || true" EXIT
    until grep -q KCSTORE_READY "${run}.kcstore.log"; do
        if ! kill -0 "${store_pid}" 2> /dev/null; then
            cat "${run}.kcstore.log" >&2
            return 1
        fi
        sleep 1
    done

    # Search: the prefill stream fills the GPU query cache (or a saved prefill is restored), then
    # the measured stream runs; postings come from kcstore over gRPC.
    "${BIN}/SkewSearchWorkload" \
        --index "${REMOTE_VIEW}" \
        --search-set "${SEARCH_SET}" \
        --stream "${STREAM}" \
        --prefill-set "${PREFILL_SET}" \
        --cache-snapshot-dir "${DATA}/cache-snapshots" \
        --output "${run}" \
        --k 10 --h 64 --max-check 1024 --ratio 10000 \
        --workers 4 --cache-rows 8192 --gpu-target-mb 4096 \
        --stream-recall 1 \
        --param DisableCheckpoint=true \
        --param PqSideDirectory="${PQ_SIDE}" \
        --param PqSideSubspaces=16 \
        --param QueryCachePqReadRows=128 \
        --param KcDataMode=grpc-opt \
        --param KcStoreAddress="${socket}" \
        --param KcPostingObject=rvector-postings \
        2>&1 | tee "${run}.console.log"

    kill "${store_pid}" 2> /dev/null || true
    wait "${store_pid}" 2> /dev/null || true
    trap - EXIT

    python3 "${RVECTOR}/Scripts/Common/summarize_runs.py" "${DATA}/runs"
}

# ---- main ----------------------------------------------------------------------------------------
steps=("$@")
if [[ ${#steps[@]} -eq 0 ]]; then
    steps=(build data workload index pq run)
fi

for step in "${steps[@]}"; do
    case "${step}" in
        build | data | workload | index | pq | run)
            echo "== ${step} $(date '+%F %T')"
            "step_${step}"
            ;;
        *)
            echo "unknown step: ${step} (build, data, workload, index, pq, run)" >&2
            exit 2
            ;;
    esac
done
