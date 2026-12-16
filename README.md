# RVector

RVector is a remote approximate nearest-neighbour (ANN) search engine. It extends the SPANN index of Microsoft SPTAG with a GPU query cache.
The search service keeps the head index and the query cache on its GPU and reads the posting data
of the index either from a local file or from a remote store (`kcstore` of kcnet) over gRPC.

## Repository layout

| Path | Content |
|---|---|
| `AnnService/` | the library (SPTAG with the RVector QueryCache in `Core/RVector`) and the index tools `ssdserving` (index build) and `pqsidebuilder` (PQ side files) |
| `Test/benchmark/` | the search benchmark driver `SkewSearchWorkload` (uint8 vectors), `SkewSearchWorkloadInt8` (int8) and `SkewSearchWorkloadFloat` (float32) |
| `Scripts/` | how to build an index and run the benchmark by hand ([`Scripts/README.md`](Scripts/README.md)), index build settings ([`Scripts/Config/`](Scripts/Config/README.md)) and the workload generator ([`Scripts/Workload/`](Scripts/Workload/README.md)) |
| `conda/environment.yml` | the conda environment for building and running |
| `Scripts/quick_test_1m_remote.sh` | the SIFT 1M quick test below, all steps in one script |
| `kc/` | scripts of the kcloud experiments with the remote store |

## Requirements

- Linux on x86-64 and an NVIDIA GPU with CUDA 12.8 or newer. A build without a GPU is not supported.
  The project was developed on an NVIDIA RTX PRO 6000 Blackwell Server Edition (compute capability
  12.0); set `CMAKE_CUDA_ARCHITECTURES` for your GPU.
- [conda](https://docs.conda.io/) (Miniconda or Miniforge). `conda/environment.yml` installs the
  compilers, the CUDA toolkit, CMake, Ninja, Boost, TBB, liburing, libaio, NumPy and CuPy.
- A local file system on an SSD for the indexes. The posting file is opened with `O_DIRECT`, which
  tmpfs (`/dev/shm`) does not support.
- For the remote mode: a built [kcnet](../kcnet) tree (`kcstore` and `libkcclient.so`, built in its
  own conda env, see kcnet's README), by default next to this repository (`../kcnet`).
- The SIFT 1M test below needs about 6 GB of free disk space, a few GB of host memory and about 4
  GiB of GPU memory.

## Build

```bash
# Once: create the conda environment "toucann".
conda env create -f conda/environment.yml

# In every shell that builds or runs RVector.
conda activate toucann

# Configure and build. 120 = compute capability 12.0; use yours (for example 90 for H100, 89 for
# L40S, 86 for RTX A6000).
cmake -S . -B build/release -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES=120
ninja -C build/release ssdserving pqsidebuilder \
    SkewSearchWorkload SkewSearchWorkloadInt8 SkewSearchWorkloadFloat
```

The binaries are written to `Release/` in the repository root.

Remote mode (kcnet adapters): the same build with `-DRVECTOR_KC=ON` reads posting data from
kcstore when `KcDataMode=grpc-opt`. The quick test below builds it into `Release-kc/`:

```bash
cmake -S . -B build-kc -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120 \
    -DRVECTOR_KC=ON -DKCNET_DIR=$HOME/kcnet -DRVECTOR_OUTPUT_DIR=$PWD/Release-kc
ninja -C build-kc ssdserving pqsidebuilder SkewSearchWorkload
```

## Quick test: SIFT 1M, remote posting store

This test builds a small workload on the first 1,000,000 BigANN SIFT1B vectors, builds the index,
starts `kcstore` with the index's posting file, and runs the search benchmark that reads the posting
data from `kcstore` over gRPC. The GPU query cache is filled with a separate prefill stream before
the measured stream, because the cache only helps once it holds earlier queries' data.

```bash
conda activate toucann
cd $HOME/toucann-remote               # this repository
export DATA=$HOME/rvector-data        # data, index and results: a local SSD, not tmpfs
export KCNET=$HOME/kcnet              # built kcnet tree
export GPU=0                          # GPU for the ground truth and the search
Scripts/quick_test_1m_remote.sh       # every step below; or name steps, e.g. "... run"
```

| Step | What it does | Output below `$DATA` |
|---|---|---|
| `build` | builds this repository with the kcnet adapters | `Release-kc/` (in the repository) |
| `data` | downloads the 10,000 public queries and the first 1M base vectors (128 MB) | `sift/` |
| `workload` | base set; measured workload: 1,000 query groups, a Zipf 0.9 stream of 100,000 queries with exact top-120 answers; prefill workload: the same groups with new queries, 200,000 queries, no answers | `workloads/sift1m/` (settings in `config/`) |
| `index` | SPANN index (about 100,000 head vectors, 8 replicas) and its `indexloader.ini` | `index/sift1m/` |
| `pq` | PQ side files (16 code bytes per vector) | `pq-side/sift1m-m16/` |
| `run` | starts `kcstore` with `index/sift1m/ssdmapping_postings`, prefills the cache (saved in `cache-snapshots/`, so the next run restores it), measures the stream, stops `kcstore` | `runs/sift1m-remote-<time>/` |

The `data`, `workload`, `index` and `pq` steps skip outputs that already exist, so the script can be
run again after a failure. The run prints one summary line per run at the end; in the run
directory `summary.json` holds the search rate (`window_search_qps`), the recall
(`window_recall_10`) and the time of one search call (`search_call_ms_p50`, `search_call_ms_p99`).
`<run>.kcstore.log` ends with kcstore's served calls and bytes.

The remote part of the run, by hand. `index-remote/sift1m` holds links to every file of
`index/sift1m` except `ssdmapping_postings` and `ssdmapping_postings_blockpool` (the script makes
it), so the search cannot read the posting file locally:

```bash
SOCK=unix:/run/user/$(id -u)/rvector-kcstore.sock
$KCNET/build/kcstore --listen $SOCK --read-threads 16 \
    --object rvector-postings=$DATA/index/sift1m/ssdmapping_postings,backing=file &

Release-kc/SkewSearchWorkload --index $DATA/index-remote/sift1m \
    --search-set $DATA/workloads/sift1m/workloads/sift1m_workload/o50/g100/u0 \
    --stream stream_zipf_0.9 \
    --prefill-set $DATA/workloads/sift1m/workloads/sift1m_prefill/o50/g100/u0 \
    --cache-snapshot-dir $DATA/cache-snapshots --output $DATA/runs/my-run \
    --k 10 --h 64 --max-check 1024 --ratio 10000 \
    --workers 4 --cache-rows 8192 --gpu-target-mb 4096 --stream-recall 1 \
    --param DisableCheckpoint=true \
    --param PqSideDirectory=$DATA/pq-side/sift1m-m16 --param PqSideSubspaces=16 \
    --param QueryCachePqReadRows=128 \
    --param KcDataMode=grpc-opt --param KcStoreAddress=$SOCK \
    --param KcPostingObject=rvector-postings
```

Local mode: leave out `kcstore` and the three `Kc*` parameters (`KcDataMode=file` is the default) and
give `--index` a copy of `index/sift1m` (the driver opens the posting file for writing).
[`Scripts/README.md`](Scripts/README.md) explains every option and output file.

## Based on Microsoft SPTAG

RVector is built on [Microsoft SPTAG](https://github.com/microsoft/SPTAG), the original SPTAG
repository. It starts from the following SPTAG commit on the `main` branch:

- Commit:
  [`cafdd0abf261a8b26fbbb5ece132a46c823572f5`](https://github.com/microsoft/SPTAG/commit/cafdd0abf261a8b26fbbb5ece132a46c823572f5) ([#471](https://github.com/microsoft/SPTAG/pull/471))
- Date: 2026-09-29

## License

RVector is released under the GNU Lesser General Public License v3.0
([`LICENSE-LGPL`](LICENSE-LGPL)), following the dual-license policy of the funding project
(see Acknowledgement): LGPL-3.0, complemented by the
[AGPL-3.0](https://www.gnu.org/licenses/agpl-3.0.html) terms when it is used as a network
service. For use in a paid service, please contact the project. The parts that come from
Microsoft SPTAG keep SPTAG's MIT License ([`LICENSE`](LICENSE)).

## Acknowledgement (사사)

이 연구는 2026년도 정부(과학기술정보통신부)의 재원으로 정보통신기획평가원의 지원을 받아 수행되었습니다.
(RS-2026-25507506, AI반도체 특화 클라우드 네이티브 SW 스택 및 모델 허브 기술 개발)

This work was supported by the Institute of Information & Communications Technology Planning &
Evaluation (IITP) grant funded by the Korea government (MSIT) in 2026 (RS-2026-25507506,
AI Accelerator–Optimized Cloud-Native Software Stack and Model Hub).
