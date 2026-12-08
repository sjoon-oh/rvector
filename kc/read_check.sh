#!/usr/bin/env bash
# Byte check of the remote posting data plane (no GPU, little
# RAM, so it does not take the shared lock).
#
# Usage: kc/read_check.sh <output dir> [postings per mode (default 2000)]
#
# Starts kcstore (NUMA node 1) with the Wiki posting file as a file-backed object (direct I/O
# reads) on a unix socket and on TCP loopback, then runs rvector_kc_read_check (NUMA node 1)
# for grpc and grpc-opt, each over the unix socket and over ipv4:127.0.0.1 (the remote option).
# Each run reads random postings' block runs through the local native AIO batch, the kcnet batch
# and the kcnet synchronous read, and compares the bytes. The posting file is opened read-only
# by both kcstore and the check. fincore-before/after.txt record the posting file's page-cache
# residency around the check (the store's direct I/O must not add to it; the check's own local
# AIO reads may).
set -euo pipefail

OUT="${1:?usage: read_check.sh <output dir> [postings]}"
POSTINGS="${2:-2000}"
WORKSPACE=/home/sukjoon/Workspace/ToucANN/kcloud-native/workspace
CHECK="${WORKSPACE}/toucann-remote/Release-kc/rvector_kc_read_check"
KCSTORE="${WORKSPACE}/kcnet/build/kcstore"
INDEX=/data2/sukjoon/compare-claude/analysis/0020-spann/index/wikiskew/b21M_p64
SOCKET="unix:/run/user/$(id -u)/kcstore-rvector-check.sock"
TCP=ipv4:127.0.0.1:50436

mkdir -p "${OUT}"
fincore --bytes --output RES,PAGES,SIZE,FILE "${INDEX}/ssdmapping_postings" \
    > "${OUT}/fincore-before.txt" 2>&1 || true
numactl --cpunodebind=1 --preferred=1 "${KCSTORE}" --listen "${SOCKET}" --listen "${TCP}" \
    --threads 16 --read-threads 64 --cpus 16-31,48-63 \
    --object "rvector-postings=${INDEX}/ssdmapping_postings,backing=file" \
    > "${OUT}/kcstore.log" 2>&1 &
store_pid=$!
trap 'kill -TERM "${store_pid}" 2>/dev/null || true; wait "${store_pid}" 2>/dev/null || true' EXIT

waited=0
until grep -q KCSTORE_READY "${OUT}/kcstore.log"; do
    kill -0 "${store_pid}" 2>/dev/null || { cat "${OUT}/kcstore.log"; exit 1; }
    (( waited < 120 )) || { echo "kcstore not ready"; exit 1; }
    sleep 1
    waited=$(( waited + 1 ))
done

status=0
# Baseline gRPC and the optimized path (grpc-opt), each over the unix socket and TCP loopback.
for run in "grpc ${SOCKET} 1" "grpc ${TCP} 3" "grpc-opt ${SOCKET} 1" "grpc-opt ${TCP} 3"; do
    read -r mode address seed <<< "${run}"
    name="${mode}-$(echo "${address}" | cut -d: -f1)"
    echo "== ${name}: ${address}"
    if ! numactl --cpunodebind=1 --membind=1 "${CHECK}" --index "${INDEX}" --store "${address}" \
            --mode "${mode}" --postings "${POSTINGS}" --threads 8 --seed "${seed}" \
            > "${OUT}/${name}.log" 2>&1; then
        status=1
    fi
    cat "${OUT}/${name}.log"
done

kill -TERM "${store_pid}"
wait "${store_pid}" || true
trap - EXIT
fincore --bytes --output RES,PAGES,SIZE,FILE "${INDEX}/ssdmapping_postings" \
    > "${OUT}/fincore-after.txt" 2>&1 || true
tail -n 3 "${OUT}/kcstore.log"
exit "${status}"
