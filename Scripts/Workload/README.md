# Workload generator

A **synthetic workload generator with semantic locality and Zipf skew** for approximate-caching
experiments on vector databases. For every seed query it makes a group of similar queries, puts a
Zipf-skewed stream on top of the groups, and also makes the **exact answers (ground truth)** of
every query. The workloads are **search-only**: every request is a query and the base never changes
(there is no insert or delete).


## Directory layout

```text
python/generator/  generator package: python -m generator base-set|workload --config <ini>
config/           settings used in the experiments: <dataset>_base_set.ini, <dataset>_s<n>_workload.ini (measured family),
                  <dataset>_s<n>_prefill_workload.ini (cache prefill family)
script/           run scripts (see "Usage" below)
conda/            conda environment (environment.yml)
```

## Structure: base set + workload sets

```text
<output_dir>/<base_set_name>/                 # shared base set (the index is also built only once)
  base_set.json  base.<ext>  base_row_ids.ibin
  query_rows.<ext>  query_row_ids.ibin        # only when num_query_rows > 0
  workloads/<workload_name>/                  # the family one build makes
    family.json                               # index of pools, overlaps and sets, and the common fingerprint (paths, query counts, workload.json hashes)
    build_report.json                         # time per stage and the resolved parallel settings (not hashed)
    build_report_extension_1.json ...         # one per run that added pools to the family (see "Adding pools to a family")
    build_report_stream_groundtruth_1.json .. # one per run of the stream ground-truth stage (see "Ground truth of the stream queries")
    shared/                                   # results that later runs reuse (see "Shared results shared/")
    o80/  o50/ ...                            # one per target overlap (o<percent>: 0.8 → o80, 0.125 → o12p5)
      g50/  g200/ ...                         # one pool per group size
        u0/                                   # the pool's workload set; one directory is complete on its own
          workload.json                       # parameters, α calibration, diagnostics, sha256 of every file
          pool/pool.<ext>  pool/pool_group_id.ibin  # query pool and group ids
          seeds.<ext>                         # original seed queries (absent in external mode)
          eval_query.<ext>                    # evaluation queries
          stream_zipf_<s>/step_00001.<ext> ...    # query vectors run in each step
          stream_zipf_<s>/step_00001.group_id.ibin  # the group of each query
          stream_uniform_unique/step_00001.<ext>    # (when uniform_unique = true) duplicate-free uniform stream, same layout
          groundtruth/stream_zipf_<s>/step_00001.bin  # made by the stream ground-truth stage (when stream_groundtruth = true)
          groundtruth/eval/step_00000.bin     # ground truth of the evaluation queries (one, since the base never changes)
    g1/u0/ ...                                # given queries (variants = none): no noise, so no overlap level
    external/u0/ ...                          # external groups (seeds mode external): no overlap level for the same reason
```

- All sets on the same base set search the same base, so they share one index.
- **Computed once and shared** within a family: the seed neighbour search, PCA (shared by all
  pools), the noise scale α (once **per overlap**: pools of the same overlap have the same α), and
  the evaluation queries with their ground truth. With the same seed and the same number of groups,
  **the groups are visited in the same order** across pools too (only the members differ). Pools of
  the same group size request the same groups and the same member numbers in the same order even at
  different overlaps (only the vectors differ).
- **Files with the same content are hard links** (copies on file systems without links): the seed
  and evaluation queries and the evaluation ground truth are one file for the whole family. Copying
  one set with `cp -r` makes an independent copy. The tool never modifies these files, so do not
  edit them by hand (being hard links, the other sets would change too).
- An existing base set or family directory is **never overwritten** (`FileExistsError`). A family
  can only **receive new pools** (`[workload] existing = extend`, see "Adding pools to a family"
  below).
- The build runs in `<name>.building` and is renamed when the **whole family** is done. Feasibility
  checks run for every set before any data is read, and a failure there leaves no trace.
- **An interrupted build continues.** When a build stops after finishing at least one stage (Ctrl-C,
  error, kill, power loss), `.building` stays, and **running the same command again skips the
  finished stages and continues** (see "Interruption and resume" below). When no stage was finished,
  the trace is removed as before.

### Interruption and resume

A workload build leaves a completion marker in `<name>.building/_resume/` each time it finishes a
stage. The marker is written **after** all files of the stage are on disk, so a stage that was cut
off has no marker and starts over.

| Stage (marker name) | Content | Resume unit |
|---|---|---|
| `seed_neighbours` | the `neighbours` nearest base vectors of every seed (base scan) | stage |
| `n2_bases` | PCA bases per seed (when done, their sha256 goes to `shared/cache.json`) | stage |
| `calibration_<o..>` | noise scale α calibration of one overlap | overlap |
| `pool_<o..>_<g..>` | variant generation and statistics of one pool (overlap re-measurement, base scan) | pool |
| `common`, `eval_step0` | files shared by the sets, evaluation ground truth of step 0 | stage |
| base scan (`eval`) | scans the base for the evaluation queries split into groups (`QUERY_GROUP_ROWS`) | **query group** (a `<name>_done/` marker per group) |
| `sets` | the sets of all pools (query files, hard links, `workload.json`) | stage |

- **On a rerun** the stored fingerprint (settings, id hash of the base set, content hash of the
  query file) is compared first. If it matches, the build continues; **if not, nothing is deleted:
  the build stops and says what differs.** To start over, delete the `<name>.building` directory by
  hand. The `[parallel]` settings do not affect the result, so they are not part of the fingerprint
  (starting on the GPU and continuing on the CPU gives the same files for integer data; float data
  needs the same batch sizes and stops if they differ).
- A resumed build gives **byte-identical files** to a build done in one go (confirmed by tests),
  because every random number of the pool generation comes from the seeds of the settings. Files
  that finished sets and resumed sets share are also one file through hard links.
- `resumed_from_stages` in `build_report.json` lists the stages taken over (their time is not in
  `stage_seconds`).
- The ground truth of the stream queries is computed in a separate stage **after the build**, and
  that stage resumes by its own rules, not by the table above (see "Ground truth of the stream
  queries" below).
- Not resumed: a base set build (`base-set`) starts over when interrupted. A **stage that was in
  progress** (for example while making one pool or writing the sets) starts over from the beginning
  of that stage.

## Shared results `shared/`

A finished family keeps **expensive results that can be reused** in `<family>/shared/`, so that
adding one more pool does not compute them again and pools can still be added even if one set was
deleted.

| Path | Content | Size |
|---|---|---|
| `shared/n2/` | exact neighbours of the seeds (`seed_neighbour_ids/dists.npy`) and the PCA bases per seed (`basis_axes/std/residual.npy`). The most expensive part: a full scan of the base set | about 0.3 GB for 10,000 seeds [computed: 256 MB + 40 MB of neighbours at 100 dimensions, 328 MB + 40 MB at 128] |
| `shared/cache.json` | **sha256 and fingerprint** of the files above (seed vectors, base set, `neighbours`, `axes`) and the **α calibration result per overlap** (target, tolerance, α, achieved overlap, iterations, settings used for the calibration) | small |
| `shared/common/` | seed queries and evaluation queries (hard-linked into every set) | small |
| `shared/eval_step0/` | evaluation ground truth (hard-linked into every set) | no extra space |
| `shared/stream_lists/segment_NNNNNN/` | lists of the stream ground-truth stage (the `stream_k` nearest per query vector), found by the content hash of the vector; size and sha256 per segment in `meta.json` | distinct vectors × `stream_k` × 8 bytes |

- Stored neighbours and bases are **checked before use**. If the fingerprint in `cache.json` differs
  from the current seeds, base set and settings, or a file's sha256 differs (changed or damaged),
  the build **stops and says so** (`N2Error`). They are never used silently.
- A stored α is used only when the settings it was found with (target overlap, tolerance, number of
  calibration queries, `residual`, seed) are the same as now.
- Pool vectors and Zipf streams are not stored (they are already in the sets, and a stream is made
  again at once from the seed and the group sizes). The lists of the stream ground truth **are
  stored** (`shared/stream_lists/`): they are the most expensive to compute, and adding pools or
  resuming after an interruption should not compute existing lists again.
- Adding pools to a family without `shared/n2` (deleted, or `variants = none`/`external`) computes
  the neighbours and bases again and stores them in the family.

## Adding pools to a family (`[workload] existing = extend`)

A finished family can receive **pools of new overlaps or new group sizes only**. The default
`existing = error` stops as before when the family exists and touches nothing. Adding has to be
switched on explicitly.

```ini
[workload]
name = spacev1b_100m_workload     ; name of the existing family
existing = extend
[groups]
group_size = 100, 200, 400, 1000  ; 400 and 1000 are new
target_overlap = 0.8, 0.5         ; 0.5 is new
```

The tool then compares the combinations of the settings (overlap × group size) with the pools in
`family.json` and does the following.

1. Existing pools are **skipped** (`[extend] the pool o80/g100 exists: skipped`). They are not
   touched (files, sizes, modification times and inodes unchanged: confirmed by tests).
2. Only the new pools are made. Neighbours, PCA and evaluation ground truth come from `shared/` (the
   evaluation ground truth is hard-linked into the new sets), so **only the generation, statistics
   and files of the new pools** cost anything. Adding only group sizes to an existing overlap needs
   no α calibration either.
3. The run is refused if anything that the new and the existing pools **share** has changed: the
   seeds and `num_groups`, the rest of `[groups]` (`neighbours`, `axes`, `residual`,
   `include_original`, number of calibration queries, tolerance), `[stream]`, `[evaluation]`,
   `[groundtruth]`, the base set, and the content of the query file. The error message says what
   changed and how (`groups.axes: was 4, now 3`) and points to making a **family with a new name**
   for such a change. `[parallel]` and the family name are not compared, nor is the tool version
   (each set records it in `workload.json`). **Where** the query file and the base set are (their
   paths) is not compared either, only **what they contain** (data may be moved, or pools added on
   another machine).
4. Families older than format 2 (`g100/u0/...`, without the overlap level) cannot receive pools
   (error: build them again under a new name).

**A family after adding is the same as a family built in one go.** Tests confirm that a family made
by adding has the same files, `workload.json`, `family.json` and `shared/cache.json` as a family
that made all pools at once (with `stream_groundtruth = true`, `distinct_query_vectors` differs
because it counts "the pools this run made". `pool_rows_*`, which counts how far pools of the same
overlap borrow answer lists from each other, can also differ with the pool mix. Both are diagnostics
only; every data file, the ground-truth files included, is always the same). Pools and sets in
`family.json` are sorted in the order of the settings (overlap, group size), and pools that the
settings no longer list are not deleted but placed behind.

**An interruption never leaves a half-changed family.**

- New pools are made in `<name>.extending/` next to the family, and the family is not touched
  meanwhile. After an interruption the same command continues from the finished stages (`resume`).
- When everything is made, the **journal** (`<name>.extending/journal.json`: the pools to move, the
  new `shared/cache.json`, the content of the new `family.json`) is written first; then the new pool
  folders are moved into the family, the report is written, and **`family.json` is replaced
  atomically at the end**. So every pool named in `family.json` is complete. If the move is cut off,
  the same command reads the journal and finishes the rest (every step gives the same result when
  repeated).
- If the family already has a pool folder that is not in `family.json` (made by someone else), the
  run stops **without overwriting** it.
- To prevent two additions at the same time, the process number is written to
  `<name>.extending.lock`. A lock of a living process refuses the run; a lock of a dead process is
  replaced.
- The run record goes to `build_report_extension_<n>.json` (pools made, pools skipped, time per
  stage).

## Ground truth generation

The ground truth is the exact top-k over the **whole base** (by distance; on equal distances the
smaller id first). The "universe" of the lists is the base.

1. For the evaluation queries during the build, and for the stream queries in the follow-up stage,
   the base is scanned **once per distinct query vector** to make the list of its `k` nearest
   entries (`eval_k`, `stream_k`). Since the base never changes, the list is the ground truth.
2. The queries are split into groups (`QUERY_GROUP_ROWS`); each group reads the base once, and the
   query ranges are handed to the workers (CPU processes, or one process per GPU). After an
   interruption, finished groups are skipped.


## File formats

| File | Format |
|---|---|
| vectors `*.u8bin` `*.i8bin` `*.fbin` `*.f16bin` | `[uint32 rows][uint32 columns]` + row-major values (the extension sets the element type) |
| id lists `*.ibin` | int32, `n × 1` |
| ground truth `*.bin` | `[uint32 queries][uint32 k]` + int32 ids (queries × k) + float32 distances (queries × k) |
| manifests `*.json` | sorted JSON (no timestamps) |

Ground-truth distances are squared L2 for `l2` and the negated inner product for `ip` (smaller is
closer).

## Id rules

- Row `i` of the base has id `i`.
- On equal distances the **smaller id comes first** (the CPU and the GPU give the same result).

## Group generation: N2

PCA runs on the `neighbours` neighbours of seed `q`, and noise is added along the top `axes` axes
only.

```text
q' = q + α · Σ_j  z_j · std_j · axis_j ,   z_j ~ N(0, 1)
```

- The mean is `q`, so the variants do not lean towards a particular neighbour; they spread to both
  sides within the `axes`-dimensional subspace.
- `α` is not set directly. Set `target_overlap` (how many of the top-10 answers a variant shares
  with its seed on average; 0.8 = 8 of 10) and the tool finds `α` by bisection. It searches with
  `calibration_queries` of the seeds, and after the calibration it measures the actual overlap and
  the `d1` distance ratio (nearest distance of the variant / nearest distance of the seed) again on
  **all seeds** and writes them to `workload.json`.
- A list such as `target_overlap = 0.8, 0.5` **finds α separately per overlap** and makes separate
  pools. A smaller overlap has a larger α (wider spread). The α of one overlap **does not depend on
  the other overlaps made with it** (calibration seeds and random numbers do not depend on the
  overlap value): a `0.5` pool made together with `0.8` is file-for-file the same as a `0.5` pool
  made alone (confirmed by tests). The neighbour search and PCA run once whatever the number of
  overlaps. `variants = none` and `external` have no noise, so the overlap list is ignored.
- The results are rounded and clipped to the original dtype, and **the ground truth is computed on
  the rounded vectors**.


## Stream kinds

One set holds several streams, and all streams of a set use the same pool.

| Stream (directory) | Setting | Skew | Exact repeats | Semantic similarity | Use |
|---|---|---|---|---|---|
| `stream_zipf_<s>` | `[stream] zipf_exponents` | yes (exponent `s`) | yes | yes | the default workload; exponent 0 is uniform without skew, drawn with replacement |
| `stream_uniform_unique` | `[stream] uniform_unique = true` | **no** | **no** | yes | exact-match cache hits are 0, so it shows the **pure effect** of an approximate cache |

- `uniform_unique` draws **uniformly without replacement** from the whole pool. Every request is a
  different vector. Example: with 10,000 groups × 200 and 1,000,000 queries, each group is requested
  100 times on average (74 to 129), and the group revisit fraction is 0.990 [computed, simulation].
- Skew and "no duplicates" cannot hold together (the top group of Zipf 0.99 receives about 10% of
  the requests but has only 200 members). That is why `uniform_unique` is uniform.
- If the number of queries (`total_requests`) exceeds the pool size (groups × `group_size`), the
  build fails before any data is read.
- The stream entries of the manifest carry a `kind` (`zipf` / `uniform_unique`).


### Keeping original queries (`[groups] variants = none`)

No noise variants are made: **the given queries themselves are the pool** (one group = one query,
`group_size` is 1). There is no N2 neighbour search and no `α` calibration. It is a control group
that uses only unprocessed queries for realism; public queries are independent of each other, so
almost no approximate hits are expected [inferred], but this was not measured.

| Goal | Settings |
|---|---|
| synthetic semantic groups + skew | `variants = n2`, `zipf_exponents = 0.3, 0.6, 0.99` |
| synthetic semantic groups, no duplicates | `variants = n2`, `uniform_unique = true` |
| every given query once without duplicates (one pass) | `variants = none`, `zipf_exponents = none`, `uniform_unique = true`, `total_requests` ≤ number of queries |
| uniform draws of the given queries with repeats | `variants = none`, `zipf_exponents = 0` (exact repeats dominate) |

Note: SIFT has 10,000 public queries. 1,000,000 requests then repeat the same query 100 times on
average (about 99% exact repeats), so the duplicate-free version is possible only with
`total_requests` at most the number of queries.


## Seed sources (`[seeds] mode`)

| Mode | Input | Description |
|---|---|---|
| `public_queries` | query file | the queries of the file are the seeds; `num_groups = all` gives one group per query |
| `base_rows` | rows reserved in the base set | when there are no public queries; the base set must be built with `num_query_rows > 0` |
| `external` | vector file + group id file | semantic queries made elsewhere (for example paraphrase embeddings); only the skew is added, no perturbation; the evaluation queries need `eval_file` |

In `external` mode the base must hold vectors of **the same embedding model** (dimension and dtype
are checked, normalisation is not).


## Evaluation queries

With `evaluation.source = original` all original (unperturbed) queries are used. The evaluation
queries measure the recall of the index itself while the stream runs, on the assumption that they do
not go through the cache. Since the base never changes, the ground truth is the single file
`groundtruth/eval/step_00000.bin`, and `checkpoint_every` (every how many steps to measure) is
recorded in `workload.json` for the consumer. Seeds and evaluation queries can be the same queries,
so do not tune parameters with the queries of this workload later; build a separate workload with
another seed for that.


### Ground truth of the stream queries: a follow-up stage after the build (`[groundtruth] stream_groundtruth`)

The exact answers of the stream queries (Zipf and `uniform_unique` requests) are computed by a
**separate stage after the build**. It has to scan the base once per distinct query vector, which
takes hours on large data, so it is kept apart from the build that makes the query files. The build
makes the query files (`step_xxxxx.<ext>`, `.group_id.ibin`), the pool and the **evaluation ground
truth** only; this stage makes the stream ground truth (`groundtruth/stream_*/`).

| Setting | Default | Meaning |
|---|---|---|
| `stream_groundtruth` | `false` | `true` runs this stage right after the build in the same command. To add only the ground truth to a finished family, run the same command again with `existing = extend` |
| `stream_k` | `120` | neighbours stored per request. Make it **larger than the k you evaluate (`eval_k`)** (for example 120 for recall@100). Smaller is an error, equal is a warning |
| `stream_pools` | `all` | the pools that get ground truth: `all`, or pool names and globs (`o50/g200`, `o80/*`). A chosen pool gets **every stream** |
| `progress_seconds` | `60` | interval of the progress lines (seconds) |


## Exact-repeat diagnostics

`streams` in `workload.json` records the following (descriptive values, not conditions of the
generation).

- `exact_repeat_fraction`: the fraction of requests whose exact vector came up before = the upper
  bound of the hit rate of an exact-match cache of unlimited size.
- `group_revisit_fraction`: the fraction of requests whose group came up before = the upper bound of
  an ideal approximate cache of unlimited size.

With 10,000 groups × 200 members and 1,000,000 queries, the exact-repeat upper bound is about 0.21
to 0.64 depending on the exponent [computed]. Fewer queries lower the bound. The values are recorded
per set in `workload.json`. To separate the effect of an approximate cache from the exact-match
effect, report exact hits and approximate hits separately and compare with a limited cache capacity.

## Usage

Environment: create the environment (name `toucann-workload`) with
`conda env create -f conda/environment.yml` and give the scripts `PYTHON=<env>/bin/python`. Without
it they use the path of the conda environment `toucann` on the development machine.

```bash
# 1) Shared base set (once). Copy a <dataset>_base_set.ini from config/ and fix the paths.
script/build_base_set.sh my_base_set.ini

# 2) Workload family (one set per combination of the target_overlap list × the group_size list)
script/build_workload.sh my_workload.ini

# 3) (optional) Add pools of new overlaps or new group sizes only to a finished family: write existing = extend in the ini and run the same command
script/build_workload.sh my_workload.ini

# 4) (optional) Ground truth of the stream queries: write stream_groundtruth = true in the ini and run the same command
#    (with existing = extend too for a family that already exists). The progress lines show the speed and the time left
script/build_workload.sh my_workload.ini
```

**A base set is made by reading the original file once, sequentially from front to back.** The row
numbers (base and reserved queries) are fixed all at once first (`partition.py`), and only those
rows are taken out in chunks (about 256 MiB by default). Stretches without wanted rows are not read.
For a file of 1 billion rows (128 GB) on a hard disk, reading through memmap takes hours, while this
method takes the time of one read of the file (about 25 minutes at 85 MB/s). Base sets made by an
earlier version also hold vectors for insertion (`insert_pool.<ext>`, `insert_row_ids.ibin`). Such
base sets are read as they are, and those files are neither checked nor read. `base-set` writes its
progress to stderr in steps of 5%.

With `device = gpu` the exact ground truth is computed on the GPU (cupy). The GPU and the NUMA node
to use are set with `[parallel]` (below). `device = cpu` gives the same result and is much slower.

### Machine resource settings (`[parallel]`)

| Setting | Default | Meaning |
|---|---|---|
| `gpus` | `1` | GPUs to use (`nvidia-smi` numbers). `auto` = every free GPU, `none`, `0,1`. A named GPU that is in use is an **error** (no silent switch to the CPU) |
| `gpu_max_used_mb` | `1024` | a GPU using less than this counts as "free" |
| `workers_per_gpu` | `1` | worker processes per GPU. Processes on the same GPU only take turns, so 1 is enough |
| `cpu_workers` | `auto` | processes for N2 pool generation, hashing, file writing and CPU ground truth. `auto` = the physical cores of `numa_node` (16 on node 1 of the development machine) |
| `numa_node` | `1` | pins this process and the workers to the CPUs of that node. `none`, `auto` (the node of the GPU), or a number |

- The defaults are the values of the development machine (GPU 1 sits on NUMA node 1). **On another
  machine without that GPU or node, the run stops with an error** that names the setting. With
  `device = cpu` the GPU settings are ignored.
- `base_batch_rows` and `query_chunk_rows` default to `auto`: 60% of the free memory of the chosen
  GPU (at most 8 GiB per worker) divided by about 40 bytes per pair. If memory runs out, the block
  is halved and the work is retried. For integer data the result does not depend on these values.
  The values actually used are recorded in `workload.json`.
- Before the start the host memory need is estimated, and if it does not fit, the run stops with the
  reason before any data is read.
- Workers start with `spawn` and pin BLAS to one thread, and the result files are **the same
  whatever the number of workers** (confirmed by tests).
