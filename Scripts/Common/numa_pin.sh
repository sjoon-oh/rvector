#!/usr/bin/env bash
# Pins the calling script to NUMA node 1 (source this file near the top of a measurement script).
#
# Why: the NVMe device of /data2 (nvme4n1; the kernel numbers NVMe devices at boot) and GPU 1
# (PCI bus B7:00.0) sit on NUMA node 1. On this machine (1M, search only) the placement gives
# +12% with the index on disk, 1.9x with the index in memory, and a much smaller run-to-run
# variation.
#
# What it does when the caller is not pinned yet: it re-executes the calling script under
#   numactl --physcpubind=16-31,48-63 --membind=1
# (the 32 logical CPUs of node 1) and selects GPU 1 by PCI bus order. The re-executed script gets
# the same arguments and NUMA_PINNED=1, so the pin is applied exactly once.
#
# Switches (environment): NUMA_PIN=0 turns the pin off; GPU_ID overrides the GPU (default 1).
if [[ "${NUMA_PIN:-1}" == "1" && -z "${NUMA_PINNED:-}" ]]; then
    export NUMA_PINNED=1
    # Make GPU indexes follow the PCI bus order, so that index 1 is bus B7:00.0 (NUMA node 1).
    export CUDA_DEVICE_ORDER=PCI_BUS_ID
    export GPU_ID="${GPU_ID:-1}"
    # "$0" is the script that sourced this file; "$@" are its own arguments.
    exec numactl --physcpubind=16-31,48-63 --membind=1 "$0" "$@"
fi
# After the re-execution (or with NUMA_PIN=0) report what applies, for the run log.
if [[ -n "${NUMA_PINNED:-}" ]]; then
    echo "NUMA pin: node 1, cpus=$(taskset -cp $$ | sed 's/.*: //'), GPU_ID=${GPU_ID:-unset}" >&2
else
    echo "NUMA pin: off (NUMA_PIN=0)" >&2
fi
