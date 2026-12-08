# Running RVector by hand

This guide builds an index and runs the search benchmark with the binaries of this repository, one
step at a time. The quick test in the top-level [`README.md`](../README.md) is a complete SIFT 1M
example of these steps; this page explains what each step needs, what it writes, and its options.

Before you start, build the project (top-level `README.md`, "Build"): the binaries are in
`Release/`. Run every step in a shell where `conda activate toucann` was done.

## Overview

```text
vectors (.u8bin/.i8bin/.fbin)
   |
   |  1. Scripts/Workload: base set + workload (query streams, exact ground truth)
   v
base set file ---- 2. Release/ssdserving <build ini> -------------> index directory
                   3. Scripts/Common/make_indexloader.py <build ini> -> indexloader.ini
                   4. Release/pqsidebuilder (optional) -----------> PQ side files
   |
   |  5. working copy of the index
   v
Release/SkewSearchWorkload --index <copy> --search-set <set> ... --> run directory (results, logs)
```

A suggested layout for the data, on a local SSD (the index must not be on tmpfs):

```text
$DATA/workloads/    base sets and workloads           $DATA/pq-side/      PQ side files
$DATA/index/        indexes (kept read-only)          $DATA/runs/         one directory per run
$DATA/index-work/   working copies of the indexes
```

## Vector files and value types

A vector file is an 8-byte header, `[uint32 rows][uint32 dimensions]`, followed by the vectors in
row-major order (the format of [big-ann-benchmarks](https://big-ann-benchmarks.com/)). The file
extension gives the element type, and the element type selects the index value type and the driver:

| File | Element | Index `ValueType` | Driver |
|---|---|---|---|
| `.u8bin` | uint8 | `UInt8` | `Release/SkewSearchWorkload` |
| `.i8bin` | int8 | `Int8` | `Release/SkewSearchWorkloadInt8` |
| `.fbin` | float32 | `Float` | `Release/SkewSearchWorkloadFloat` |

## 1. Workload

The benchmark searches a **search set**, made by the workload generator in
[`Workload/`](Workload/README.md) from a base set and seed queries:

```bash
export PYTHONPATH=<repository>/Scripts/Workload/python
python3 -m generator base-set --config <base_set.ini>     # once per base vector set
python3 -m generator workload --config <workload.ini>     # one workload family
```

- The base set holds the vectors to index (`<base set>/base.<ext>`; row `i` has id `i`). Build the
  index from this file, so that the ids of the index are the ids of the ground truth.
- A workload family has one search set per pool,
  `<base set>/workloads/<name>/o<overlap>/g<size>/u0`. A search set holds `workload.json`, the query
  streams (`stream_zipf_<s>/step_NNNNN.<ext>`, one file per step), the evaluation queries and the
  exact ground truth (`groundtruth/`).
- [`Workload/README.md`](Workload/README.md) explains every setting; `Workload/config/` has the
  settings of our SIFT, SPACEV, SPHERE and Wikipedia DPR 21M workloads. The quick test in the
  top-level `README.md` shows two complete small example files (`sift1m_base_set.ini`,
  `sift1m_workload.ini`).

## 2. Build the index

Copy a build file of [`Config/`](Config/README.md) and set the paths, the vector type and count, and
the posting file sizes ("Adapting a build file" there). The quick test in the top-level `README.md`
shows a complete example for 1M vectors (`sift1m_build.ini`). Then:

```bash
mkdir -p <IndexDirectory>/tmpdir
Release/ssdserving <build ini>
```

`ssdserving` runs three phases: choosing the heads (`SelectHead`), building the head index
(`BuildHead`) and writing the postings (`BuildSSDIndex`). The index directory then holds the head
vectors and their ids, `head_index/`, the posting file `ssdmapping_postings` and its metadata. The
first 1M vectors of SIFT take about one minute with 32 threads.

## 3. Write `indexloader.ini`

```bash
python3 Scripts/Common/make_indexloader.py <build ini>    # writes <IndexDirectory>/indexloader.ini
```

The driver loads an index through `<index>/indexloader.ini`, which `ssdserving` does not write. The
helper writes it from the build file and the head index's own saved settings
(`head_index/indexloader.ini`). It copies the head index settings into `[BuildHead]` because SPANN
passes only the `[BuildHead]` keys to the head index, and the head index would otherwise fall back
to its default distance (Cosine) instead of the `[Base] DistCalcMethod`; the driver would then stop
with `Malformed valid L2 result`. Options: `--index-dir DIR` (another index directory),
`--output FILE`, `--force` (overwrite an existing file).

## 4. PQ side files (optional)

```bash
Release/pqsidebuilder --index <index directory> --config <PQ ini> --output <new PQ directory>
```

The PQ ini sets the number of subspaces m (code bytes per vector) and the training sample; see
[`Config/README.md`](Config/README.md), "PQ side files". The search uses them only when they are
given (step 5).

## 5. Run the benchmark

### Working copy of the index

The driver opens the posting file for reading and writing (the file I/O layer of SPANN always does),
although a search never changes the index. Keep the built index read-only and run on a copy:

```bash
cp -r --sparse=always <index directory> $DATA/index-work/<name>
```

`--sparse=always` keeps the unused tail of the preallocated posting file out of the copy. One copy
can serve every run of that index. To check that runs leave it unchanged, compare checksums of its
files (for example `sha256sum`) before and after a run.

### Command

```bash
CUDA_VISIBLE_DEVICES=0 Release/SkewSearchWorkload \
    --index $DATA/index-work/<name> \
    --search-set <search set> \
    --stream stream_zipf_0.9 \
    --output $DATA/runs/<new run name> \
    --k 10 --h 64 --max-check 1024 --ratio 10000 \
    --workers 4 --cache-rows 8192 --gpu-target-mb 4096 \
    --stream-recall 1 \
    --param DisableCheckpoint=true \
    2>&1 | tee $DATA/runs/<new run name>.console.log
```

The driver loads the index, searches the stream step by step through the QueryCache, and writes its
results to the `--output` directory, which must not exist yet. `CUDA_VISIBLE_DEVICES` chooses the
GPU. On a machine with several NUMA nodes, running the driver on the node of that GPU (for example
`numactl --cpunodebind=0 --membind=0`) keeps the measurements steady; our measurements also set
`OMP_NUM_THREADS=1`.

### Driver options

`Release/SkewSearchWorkload --help` prints this list.

| Option | Default | Meaning |
|---|---|---|
| `--index DIR` | required | index directory (the working copy) with `indexloader.ini` |
| `--search-set DIR` | required | search set (`.../u0`) |
| `--stream NAME` | required | stream of the search set, for example `stream_zipf_0.9` |
| `--output DIR` | required | new directory for the results |
| `--gpu-target-mb N` | required | total GPU memory in MiB that the QueryCache may use (see below) |
| `--steps N` | 0 = all | search steps to run |
| `--warmup-steps N` | 0 | steps searched before the measured window |
| `--workers N` | 16 | CPU workers that search the misses |
| `--k N` | 10 | results per query (`k` must not exceed `--h`) |
| `--h N` | 64 | heads (postings) searched per query |
| `--max-check N` | 1024 | head index search budget |
| `--ratio X` | 2 | `MaxDistRatio` of SPANN: postings farther than X times the nearest head distance are skipped; 10000 keeps all `--h` postings |
| `--cache-rows N` | 8192 | rows of the QueryCache |
| `--radius-squared X` | 1e9 | squared radius of the `fixed` radius policy (with `--param QueryCacheRadiusPolicy=fixed`; the default policy is `head_min`) |
| `--stream-recall 0\|1` | 0 | 1 = score the recall of every stream query against the set's ground truth after the run (`stream-recall.csv`) |
| `--prefill-set DIR` | none | a search set of the same base set whose stream is searched before the run to fill the cache (not measured) |
| `--prefill-stream NAME` | `--stream` | stream of the prefill set |
| `--prefill-max-steps N`, `--prefill-max-seconds S` | 0 = off | limits of the prefill |
| `--prefill-settle-seconds S` | 5 | idle wait after the prefill |
| `--cache-snapshot-dir DIR` | none | save the prefilled cache to a file, and load it instead of prefilling in later runs of the same index and cache shape (needs `--prefill-set`) |
| `--cache-snapshot-root DIR` | none | the same, in readable sub-directories (`<index>/<pool>_<stream>_prefill<queries>/rows<R>_H<H>_P<auto\|n>_pq<m>_gpu<MB>/`) |
| `--cache-snapshot-only prefill\|check` | none | stop after the snapshot step: `prefill` makes a missing file, `check` only checks that one exists |
| `--cache-snapshot-refresh 0\|1` | 0 | 1 = prefill and save again even when a file exists |
| `--cache-snapshot-file FILE` | none | load (or check) this file |
| `--cache-snapshot-strict 0\|1` | 0 | 1 = only the run's own file, with every fingerprint line equal |
| `--cache-quiet-polls N`, `--cache-quiet-max-seconds S` | 3, 300 | the cache counts as settled after N quiet polls 1 s apart (waiting at most S) |
| `--cache-snapshot-note KEY=VALUE` | none | a note stored in a saved file (repeatable) |
| `--param Name=Value` | none | an index parameter for `[BuildSSDIndex]` (repeatable; an unknown name stops the run) |

### Index parameters (`--param`)

| Parameter | Default | Meaning |
|---|---|---|
| `DisableCheckpoint` | `false` | `true` = write no checkpoint of the index when it closes (a search changes nothing) |
| `PqSideDirectory` | empty (off) | directory of the PQ side files (step 4) |
| `PqSideSubspaces` | 32 | m of those files; a different m refuses them |
| `QueryCachePqReadRows` | 0 (off) | R_max: the most uncached rows chosen by PQ and read per miss evaluation (needs `PqSideDirectory`; 128 in our measurements) |
| `QueryCachePqReadRowsMin` | 16 | R_min of the dynamic R (equal to R_max = a fixed R) |
| `QueryCachePqSkipColdShare` | 0.10 | when the share u of uncached ("cold") rows in the near part of the route is at most this, the evaluation reads no cold posting (0 = never skip) |
| `QueryCachePqNearPercent` | 12.5 | the near part of the route, in % of `--h` postings |
| `QueryCacheRadiusPolicy` | `head_min` | how the radius of a cache row is set (`head_min`, or `fixed` with `--radius-squared`) |
| `QueryCacheGpuReserveMB` | 512 | GPU memory in MiB kept free inside `--gpu-target-mb` |
| `HeadMatrixLayoutFile` | `HeadMatrixLayout.bin` | file of the GPU head router layout |
| `HeadMatrixLayoutMode` | `auto` | `import` (the file must fit the index), `auto` (import when it fits, otherwise build it on the GPU at start) or `build` |
| `HeadMatrixLayoutSave` | `false` | `true` = save a layout built at start to `HeadMatrixLayoutFile`, so that later runs import it |
| `PostingInMemory` | `false` | `true` = read the posting rows from RAM instead of the SSD (see [In-memory posting reads](#in-memory-posting-reads)) |

With PQ side files, the dynamic R works per miss evaluation: when u is at most
`QueryCachePqSkipColdShare`, no cold posting is read; otherwise R = clamp(round(R_max × u), R_min,
R_max) rows are chosen by PQ distance from all cold postings. For a fixed R, set
`QueryCachePqReadRowsMin` to R_max and `QueryCachePqSkipColdShare=0`.

### GPU memory (`--gpu-target-mb`)

`--gpu-target-mb` is the total GPU memory of the QueryCache. The head router, the PQ codes, the
query slots, the row metadata and the reserve (`QueryCacheGpuReserveMB`) are taken from it, and the
rest holds the cached postings. `library.log` shows the split at start
(`QueryCache GPU memory plan`). The SIFT 1M test uses 4096 MiB; our 100M measurements used about 14
GiB.

### Cache prefill and snapshots

Without `--prefill-set`, the cache starts empty and fills during the measured stream. With it, the
driver first searches the stream of the prefill set (a workload of the same base set with other
queries, for example a `_prefill` family made by the generator), waits until the cache settles, and
then measures. The measured window starts at step 1. A cache snapshot saves the prefilled cache, so
that later runs of the same index and cache shape load it in seconds instead of prefilling.

### In-memory posting reads

The index is always built and stored on disk. `--param PostingInMemory=true` changes only where a
search reads the posting rows: at load, the driver reads the posting file once and keeps every
posting's list of vector ids and every vector once (by vector id; the replicas of a vector share
one copy) in RAM. The CPU search then takes the rows from there instead of reading posting blocks
from the SSD. Everything else (routing, the QueryCache, promotion, the PQ selective read, the
scoring) is unchanged, and the results are the same as on disk. The scripts set it with
`POSTING_IN_MEMORY=1`.

| Index | Rows (all postings) | RAM of the in-memory rows | Posting file on disk | Load time |
|---|---|---|---|---|
| SIFT 100M (`sift1b_100m_r8`) | 671,655,487 | 15.6 GB | 137.4 GB | 47 s |
| SPACEV 100M (`spacev1b_100m_r8`) | 598,274,606 | 12.5 GB | 137.4 GB | not measured |
| SPHERE 20M (`sphere_20m_r8_p64`) | 70,417,580 | 61.8 GB | 274.9 GB | not measured |

- The load needs `Storage=FILEIO`, `Update=false`, `CacheSizeGB=0`, no compression, no PQ-row
  quantizer, `Recovery=false` and `PreReassign=false`; otherwise it stops with an error. The
  iterative and debugging searches of SPFresh refuse to run with it.
- The memory comes from the run's NUMA node: `numa_pin.sh` uses `--membind=1`, so node 1 must have
  room for it (the script logs the free memory of each node before the load).
- `summary.json` reports `posting_storage` (`disk` or `memory`) and, for the measured window, the
  rows served from RAM (`memory_posting_reads`, `memory_posting_rows`, `memory_posting_page_bytes`
  = the bytes a disk read would have fetched, `memory_posting_touched_bytes`); `aio_requests` is 0
  with the option. `diagnostics-window-*.txt` holds the load statistics (`store_*`).
- `HUGEPAGES=1` runs the driver with `GLIBC_TUNABLES=glibc.malloc.hugetlb=1`, so malloc asks for
  transparent huge pages (this machine's THP mode is `madvise`). It applies to every allocation of
  the process, so compare disk and memory runs with the same value.

## 6. Results and logs

The `--output` directory of a run holds:

| File | Content |
|---|---|
| `summary.json` | settings and results: `window_search_qps` (queries per second in the measured window), `window_recall_10` and `all_recall_10` (with `--stream-recall 1`), `search_call_ms_p50` and `search_call_ms_p99` (time of one search call), `window_queries`, `window_s`, and the prefill and snapshot fields |
| `steps.csv` | one line per step: `step`, `search_queries`, `search_wall_ns` |
| `search-requests.csv` | one line per search call (the queries of a step are submitted as one call): `step`, `queries`, `begin_ns`, `end_ns` (since the start of the run) |
| `stream-recall.csv` | with `--stream-recall 1`, one line per step: `rows`, `recall_k`, `tie_recall_k`, `recall_10`, `tie_recall_10` |
| `library.log` | the library log: the settings in effect (`QueryCache effective config`), the GPU memory plan, warnings |
| `diagnostics-window-start-gpu.txt`, `diagnostics-window-end-gpu.txt` | all counters at the start and the end of the measured window |
| `diagnostics-cache-ready-gpu.txt`, `diagnostics-prefill-end-gpu.txt` | the counters when the cache settled and at the end of the prefill (with a prefill) |
| `drain-trace.txt` | the final counter values when the run shuts down |
| `prefill-steps.csv` | with a prefill: one line per prefill step |
| `cache-snapshot-*.txt` | with cache snapshots: fingerprint, differences and notes |

- The console shows the run's search set (`WORKLOAD ...`), the summary as one JSON line
  (`SUMMARY {...}`) and `PASS` at the end. The driver does not save it; keep it with `tee`.
- The measured window includes the first step unless `--warmup-steps` excludes it. The first step
  also pays for the GPU start, and on the first run after an index build for cold file caches: in
  the SIFT 1M test it took 4.5 s in the first run and 1.0 s in later runs (14,600 against about
  26,000 queries per second for the window). Compare runs made under the same conditions.
- The counters accumulate in the process; a window value is the end value minus the start value. The
  hit rate of the window is Δ`fast_hits` / (Δ`fast_hits` + Δ`demand_misses`).
- `python3 Scripts/Common/summarize_runs.py <directory of runs>` prints one line per run: QPS,
  recall@10, hit rate and the number of failure counters that are not zero (`invariant_violations`;
  0 in a valid run).
