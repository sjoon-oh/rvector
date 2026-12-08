# RVector

RVector is a remote approximate nearest-neighbour (ANN) search engine. It extends the SPANN index of Microsoft SPTAG with a GPU query cache.

## Repository layout

| Path | Content |
|---|---|
| `AnnService/` | the library (SPTAG with the RVector QueryCache in `Core/RVector`) and the index tools `ssdserving` (index build) and `pqsidebuilder` (PQ side files) |
| `Test/benchmark/` | the search benchmark driver `SkewSearchWorkload` (uint8 vectors), `SkewSearchWorkloadInt8` (int8) and `SkewSearchWorkloadFloat` (float32) |
| `Scripts/` | how to build an index and run the benchmark by hand ([`Scripts/README.md`](Scripts/README.md)), index build settings ([`Scripts/Config/`](Scripts/Config/README.md)) and the workload generator ([`Scripts/Workload/`](Scripts/Workload/README.md)) |
| `conda/environment.yml` | the conda environment for building and running |

## Requirements

- Linux on x86-64 and an NVIDIA GPU with CUDA 12.8 or newer. A build without a GPU is not supported.
  The project was developed on an NVIDIA RTX PRO 6000 Blackwell Server Edition (compute capability
  12.0); set `CMAKE_CUDA_ARCHITECTURES` for your GPU.
- [conda](https://docs.conda.io/) (Miniconda or Miniforge). `conda/environment.yml` installs the
  compilers, the CUDA toolkit, CMake, Ninja, Boost, TBB, liburing, libaio, NumPy and CuPy.
- A local file system on an SSD for the indexes. The posting file is opened with `O_DIRECT`, which
  tmpfs (`/dev/shm`) does not support.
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

## Quick test: SIFT 1M

This test runs the whole pipeline on the first 1,000,000 vectors of the BigANN SIFT1B base set: make
a workload with exact ground truth, build an index, build PQ side files and run the search
benchmark. Run it from the repository root in a shell where `conda activate toucann` was done.
Steps 2 and 3 need three configuration files: create each one with an editor and the content shown,
with `/path/to/rvector-data` replaced by your `DATA` directory.
[`Scripts/README.md`](Scripts/README.md) explains every step and its options.

```bash
# A directory on a local SSD (not tmpfs) for the data, the index and the results.
export DATA=/path/to/rvector-data
export RVECTOR=$PWD
mkdir -p $DATA/sift
```

**1. Data.** Download the first 1M base vectors and the 10,000 public queries of BigANN SIFT1B
([big-ann-benchmarks](https://big-ann-benchmarks.com/)). A `.u8bin` file is an 8-byte header
(`uint32` rows, `uint32` dimensions) followed by the vectors, so the first 1M vectors are the first
8 + 1,000,000 × 128 bytes; the header is then rewritten for 1M rows.

```bash
URL=https://dl.fbaipublicfiles.com/billion-scale-ann-benchmarks/bigann
curl -o $DATA/sift/query.public.10K.u8bin $URL/query.public.10K.u8bin
curl -r 0-128000007 -o $DATA/sift/base.1M.u8bin $URL/base.1B.u8bin
python3 -c "import struct, sys; f = open(sys.argv[1], 'r+b'); f.write(struct.pack('<II', 1000000, 128))" \
    $DATA/sift/base.1M.u8bin
```

**2. Workload.** The generator in `Scripts/Workload` copies the base vectors into a base set, makes
groups of similar queries around 1,000 of the public queries, draws a Zipf-skewed stream of 100,000
queries in 10 steps, and computes the exact top-k of every query on GPU 0.

Create `/path/to/rvector-data/sift1m_base_set.ini`, the base set (the vectors to index):

```ini
; Base set: the first 1M vectors, copied to <dir>/<name>/base.u8bin (row i = vector id i).
[input]
raw_file = /path/to/rvector-data/sift/base.1M.u8bin
metric = l2

[partition]
seed = 1
num_base = 1000000
; prefix = the first num_base rows of raw_file.
base_selection = prefix

[output]
dir = /path/to/rvector-data/workloads
name = sift1m
```

Create `/path/to/rvector-data/sift1m_workload.ini`, the workload (queries and ground truth):

```ini
[workload]
name = sift1m_workload

[base_set]
dir = /path/to/rvector-data/workloads/sift1m

[seeds]
; 1,000 of the public queries become the seeds of the groups.
mode = public_queries
query_file = /path/to/rvector-data/sift/query.public.10K.u8bin
num_groups = 1000
seed = 1

[groups]
; 100 similar queries per seed: noise along the main axes of the seed's 100 nearest neighbours,
; scaled so that a query shares on average 5 of its top-10 answers with its seed.
group_size = 100
neighbours = 100
target_overlap = 0.5
calibration_queries = 200

[stream]
; 100,000 queries in 10 steps; every query picks a group with Zipf skew 0.9.
total_requests = 100000
num_steps = 10
zipf_exponents = 0.9

[evaluation]
eval_k = 100

[groundtruth]
; The exact top-120 of every stream query, computed on the GPU after the build.
stream_groundtruth = true
stream_k = 120
device = gpu

[parallel]
; GPU 0 (nvidia-smi number), no NUMA pinning.
gpus = 0
numa_node = none
```

Then build the base set and the workload:

```bash
export PYTHONPATH=$RVECTOR/Scripts/Workload/python
python3 -m generator base-set --config $DATA/sift1m_base_set.ini
python3 -m generator workload --config $DATA/sift1m_workload.ini
```

The search set is `$DATA/workloads/sift1m/workloads/sift1m_workload/o50/g100/u0` (pool: overlap 0.5,
group size 100).

**3. Index.** Create `/path/to/rvector-data/sift1m_build.ini`, the SPANN build settings. They
are the settings of the SIFT 100M index (`Scripts/Config/sift1b_100M_skew_fileio_build.ini`)
with the paths, the vector count and the posting file sizes set for 1M vectors.

```ini
; SPANN FILEIO index of SIFT 1M: the base set of step 2 (128-d uint8, L2).
; Only whole lines starting with ';' are comments; a comment after a value becomes part of it.

[Base]
ValueType=UInt8
DistCalcMethod=L2
IndexAlgoType=BKT
Dim=128
; The base set file: vector id i = row i = id i of every ground-truth file.
VectorPath=/path/to/rvector-data/workloads/sift1m/base.u8bin
VectorType=DEFAULT
VectorSize=1000000
VectorDelimiter=
; Only used by the check at the end of the build.
QueryPath=/path/to/rvector-data/sift/query.public.10K.u8bin
QueryType=DEFAULT
QuerySize=10000
QueryDelimiter=
; Must exist before the build.
IndexDirectory=/path/to/rvector-data/index/sift1m
HeadVectorIDs=head_vectors_ID_UInt8_L2_base_100M.bin
HeadVectors=head_vectors_UInt8_L2_base_100M.bin
HeadIndexFolder=head_index

[SelectHead]
; Phase 1: choose the head vectors with a balanced k-means tree (BKT).
isExecute=true
TreeNumber=1
BKTKmeansK=32
BKTLeafSize=8
SamplesNumber=1000
NumberOfThreads=32
; Share of vectors that become heads (about 100,000 of 1M).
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
; Phase 2: in-memory head index (BKT and neighbourhood graph) over the heads.
isExecute=true
; The default is 1 thread.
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
; Posting file size in GB: preallocated, growth step, upper limit.
StartFileSizeGB=4
GrowthFileSizeGB=4
MaxFileSizeGB=64
; Search-only index: no SPFresh update threads. LatencyLimit: read time limit in ms.
Update=false
LatencyLimit=1000
AsyncMergeInSearch=false
ChecksumInRead=false
; Phase 3: write every vector into up to ReplicaCount postings.
isExecute=true
BuildSsdIndex=true
InternalResultNum=64
ReplicaCount=8
RNGFactor=1.0
; Head-search budget per vector; it dominates the build time.
MaxCheck=8192
HashTableExponent=4
; 4 pages (16 KiB) per posting = 123 rows of 133 B (4 B id, 1 B version, 128 B vector).
PostingPageLimit=4
NumberOfThreads=32
ExcludeHead=true
; 1 = write the ids of vectors with fewer than two replicas to EmptyReplicaID.bin.
OutputEmptyReplicaID=1
; Scratch directory; must exist before the build.
TmpDir=/path/to/rvector-data/index/sift1m/tmpdir
; Search defaults saved with the index; the search driver overrides them.
SearchInternalResultNum=64
SearchPostingPageLimit=4
MaxDistRatio=10000
ResultNum=10
```

Then build the index and write its `indexloader.ini` (the file the search driver loads the index
with):

```bash
mkdir -p $DATA/index/sift1m/tmpdir
Release/ssdserving $DATA/sift1m_build.ini
python3 Scripts/Common/make_indexloader.py $DATA/sift1m_build.ini
```

**4. PQ side files** (16 code bytes per vector).

```bash
Release/pqsidebuilder --index $DATA/index/sift1m \
    --config Scripts/Config/sift1b_100M_pqside_m16.ini --output $DATA/pq-side/sift1m-m16
```

**5. Search benchmark.** The driver opens the posting file for writing, so it runs on a copy of the
index. The run searches the whole stream on GPU 0 and scores the recall of every query.

```bash
mkdir -p $DATA/index-work $DATA/runs
cp -r --sparse=always $DATA/index/sift1m $DATA/index-work/sift1m

CUDA_VISIBLE_DEVICES=0 Release/SkewSearchWorkload \
    --index $DATA/index-work/sift1m \
    --search-set $DATA/workloads/sift1m/workloads/sift1m_workload/o50/g100/u0 \
    --stream stream_zipf_0.9 \
    --output $DATA/runs/sift1m-test \
    --k 10 --h 64 --max-check 1024 --ratio 10000 \
    --workers 4 --cache-rows 8192 --gpu-target-mb 4096 \
    --stream-recall 1 \
    --param DisableCheckpoint=true \
    --param PqSideDirectory=$DATA/pq-side/sift1m-m16 \
    --param PqSideSubspaces=16 \
    --param QueryCachePqReadRows=128 \
    2>&1 | tee $DATA/runs/sift1m-test.console.log
```

**6. Results.** The run directory holds the results and the logs; the summary tool prints one line
per run.

```bash
ls $DATA/runs/sift1m-test
python3 Scripts/Common/summarize_runs.py $DATA/runs
```

The console ends with a `SUMMARY {...}` line and `PASS`. `summary.json` holds the search rate
(`window_search_qps`), the recall (`window_recall_10`) and the time of one search call
(`search_call_ms_p50`, `search_call_ms_p99`); `library.log` is the library's log, and
`diagnostics-window-*.txt` are the counter dumps at the start and the end of the measured window.
[`Scripts/README.md`](Scripts/README.md) lists every output file.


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
