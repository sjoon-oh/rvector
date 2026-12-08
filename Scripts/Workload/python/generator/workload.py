"""Workload builder: seeds -> groups -> streams -> ground truth.

One build makes a FAMILY of search-only workload sets, one set per pool of group members
(one target overlap and one group size):

    <base_set>/workloads/<name>/
        family.json  build_report.json
        shared/                  results later runs reuse (shared_store.py): neighbours and PCA
                                 bases, noise scale per overlap, evaluation ground truth, ...
        o80/ o50/ ...            N2 pools: one directory per target overlap ("o<percent>")
            g50/ g200/ ...       one directory per group size
                u0/              the workload set of the pool (``layout.SET_NAME``)
        g1/                      pool of given queries (no noise: no overlap level)
        external/                externally grouped vectors (no noise: no overlap level)

``[workload] existing = extend`` adds missing pools to a finished family (``extend.py``);
pools that exist are never changed.

Every set holds ``total_requests`` queries in ``num_steps`` steps. The base never changes, so
the evaluation ground truth of step 0 holds for the whole stream. A set directory contains:

    pool/                   all group members (unique vectors) and their group ids
    seeds.<ext>             the original seed queries (not for external groups)
    eval_query.<ext>        the queries of the periodic recall checkpoints
    stream_zipf_<s>/        per Zipf exponent: the queries of every step
    stream_uniform_unique/  (optional) the same layout for the duplicate-free uniform stream
    groundtruth/            exact top-k over the base: eval/step_00000.bin for the evaluation
                            queries; <stream>/step_NNNNN.bin for the stream queries, written
                            later by the [groundtruth] stream_groundtruth stage
    workload.json           parameters, calibration, diagnostics and file hashes

Computed once and shared: the neighbour search and PCA bases (all pools), the noise scale
alpha (per target overlap) and the evaluation ground truth (one base scan, ``universe.py``).
Files that are identical in several sets are hard-linked (``layout.py``).
"""

from __future__ import annotations

import contextlib
import dataclasses
import os
import platform
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional

import numpy as np

from generator import __version__
from generator.base_set import BaseSet, load_base_set
from generator.binio import write_array, write_groundtruth, write_ids
from generator.config import WorkloadConfig
from generator.family import FAMILY_FORMAT_VERSION, ExistingFamily, common_fingerprint
from generator.layout import (
    PERSISTENT_SHARED_DIR,
    RESUME_DIR,
    SET_NAME,
    SHARED_DIR,
    UNIVERSE_DIR,
    BoundedWriter,
    hash_files,
    link_tree,
    overlap_dir_name,
    pool_dir_name,
)
from generator.manifest import read_json, sha256_file, write_json
from generator.n2 import (
    N2Shared,
    OverlapCalibration,
    calibrate_overlap,
    calibration_settings,
    make_pool,
    pool_statistics,
    prepare_neighbours_and_bases,
)
from generator.parallel import ParallelPlan, check_host_memory, resolve_plan
from generator.resume import ResumeError, ResumeState, array_digest
from generator.shared_store import SharedStore
from generator.sources import SeedSource, load_eval_queries, load_seed_source
from generator.stream import (
    Stream,
    build_stream,
    build_unique_stream,
    repeat_diagnostics,
    step_boundaries,
)
from generator.universe import UniverseLists, scan_lists

FORMAT_VERSION = FAMILY_FORMAT_VERSION

# [groundtruth] settings that only steer the follow-up stage (stream_gt.py): left out of
# fingerprints and of the configuration a set records.
STREAM_STAGE_SETTINGS = ("stream_groundtruth", "stream_k", "stream_pools", "progress_seconds")

# Directory name of the duplicate-free uniform stream and the second entry of its seed
# sequence (Zipf streams use their exponent position 0, 1, 2, ...), so adding an exponent
# never changes the uniform stream.
UNIQUE_STREAM_NAME = "stream_uniform_unique"
UNIQUE_STREAM_SEED_KEY = 1_000_003

# Host bytes per stream request (three int64 arrays), for the memory estimate.
BYTES_PER_STREAM_REQUEST = 24

Log = Callable[[str], None]


class WorkloadError(RuntimeError):
    """The workload cannot be built from the given configuration and data."""


def _no_log(message: str) -> None:
    return None


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------


def _fingerprint(config: WorkloadConfig, base_set: BaseSet) -> dict:
    """What an unfinished build must have in common with a build that continues it.

    Left out: [parallel] (the files do not depend on it) and the settings of the stream
    ground truth stage, which runs after the build.
    """
    description = dataclasses.asdict(config)
    description.pop("parallel", None)
    for key in STREAM_STAGE_SETTINGS:
        description["groundtruth"].pop(key, None)

    return {
        "format_version": FORMAT_VERSION,
        "tool_version": __version__,
        "config": description,
        "base_set": {
            "base_row_ids_sha256": base_set.base_row_ids_sha256,
            "num_base": base_set.num_base,
            "dtype": str(base_set.dtype),
            "dim": base_set.dim,
            "metric": base_set.metric,
        },
    }


def _open_work_dir(work_dir: Path, fingerprint: dict, log: Log) -> ResumeState:
    """Create the working directory of a build, or open the unfinished one it continues.

    A directory with the resume state of an earlier build is reused only when its fingerprint
    equals this build's; otherwise the build stops and says what differs. A directory without
    such a state is replaced.
    """
    if work_dir.exists() and ResumeState.exists(work_dir / RESUME_DIR):
        resume = ResumeState(work_dir / RESUME_DIR)
        try:
            resume.check_or_set("fingerprint", fingerprint)
        except ResumeError as error:
            raise WorkloadError(
                f"{work_dir} holds an unfinished build that does not match this configuration "
                f"({error}). Delete {work_dir} to start over, or restore the configuration."
            ) from error

        log(f"[resume] continuing the unfinished build in {work_dir}")
        return resume

    if work_dir.exists():
        shutil.rmtree(work_dir)  # not made by a build that can be continued

    work_dir.mkdir(parents=True)
    resume = ResumeState(work_dir / RESUME_DIR)
    resume.check_or_set("fingerprint", fingerprint)
    return resume


def _keep_or_remove(work_dir: Path, resume: ResumeState, log: Log) -> None:
    """After a failed build: keep the finished stages for a retry, or leave no trace."""
    if resume.any_progress():
        # Keep the finished stages; the .building / .extending name marks it as unfinished.
        log(
            f"[resume] the build stopped; {work_dir} keeps its finished stages "
            f"({', '.join(resume.completed())}). Run the same command again to continue."
        )
    else:
        shutil.rmtree(work_dir, ignore_errors=True)


def build_workload(config: WorkloadConfig, log: Log = _no_log) -> Path:
    """Build the family of workload sets next to its base set; return the family directory.

    The build runs in ``<name>.building``. If it stops after a finished stage, that directory
    stays and the same build continues with the first unfinished stage (``resume.py``). A
    build directory made for another configuration is never reused or deleted silently: the
    build stops with an error that says what differs.

    An existing family stops the build unless ``[workload] existing = extend``: then only the
    missing pools are added (``extend.py``).
    """
    base_set = load_base_set(config.base_set_dir)
    final_dir = base_set.directory / "workloads" / config.name

    if final_dir.exists():
        if config.existing != "extend":
            raise FileExistsError(
                f"{final_dir} already exists; refusing to overwrite a workload "
                "(set [workload] existing = extend to add missing pools to it)"
            )

        # Imported here: extend.py imports this module.
        from generator.extend import extend_family

        family_dir = extend_family(config, base_set, final_dir, log)
        _answer_stream_queries(config, base_set, family_dir, log)
        return family_dir

    work_dir = final_dir.with_name(config.name + ".building")
    resume = _open_work_dir(work_dir, _fingerprint(config, base_set), log)

    try:
        _build_family(config, base_set, work_dir, log, resume)

        # The staging areas only held data that the sets now link to (or have copied);
        # shared/ stays for later runs.
        for staging in (SHARED_DIR, UNIVERSE_DIR, RESUME_DIR):
            shutil.rmtree(work_dir / staging, ignore_errors=True)

        os.replace(work_dir, final_dir)
    except BaseException:
        _keep_or_remove(work_dir, resume, log)
        raise

    # The family is complete. The stream answers are a separate stage: its failure leaves a
    # usable family, and the same command continues it.
    _answer_stream_queries(config, base_set, final_dir, log)
    return final_dir


def _answer_stream_queries(
    config: WorkloadConfig, base_set: BaseSet, family_dir: Path, log: Log
) -> None:
    """Run the follow-up stage of ``[groundtruth] stream_groundtruth = true`` (``stream_gt.py``)."""
    if not config.groundtruth.stream_groundtruth:
        return

    # Imported here: stream_gt.py imports this module (through extend.py).
    from generator.stream_gt import run_stream_groundtruth

    run_stream_groundtruth(config, base_set, family_dir, log)


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------


def _stream_name(exponent: float) -> str:
    return f"stream_zipf_{exponent:g}"


def _step_name(step: int, suffix: str) -> str:
    return f"step_{step:05d}{suffix}"


class StageTimer:
    """Wall-clock seconds per stage of the build (written to build_report.json)."""

    def __init__(self) -> None:
        self.seconds: Dict[str, float] = {}

    @contextlib.contextmanager
    def __call__(self, name: str) -> Iterator[None]:
        started = time.perf_counter()
        try:
            yield
        finally:
            self.seconds[name] = self.seconds.get(name, 0.0) + time.perf_counter() - started


@dataclass(frozen=True)
class PoolSpec:
    """One pool of the family, known before any vector exists."""

    name: str  # directory relative to the family: o80/g200, g1, external
    kind: str  # "n2", "none" or "external"
    group_size: Optional[int]
    num_groups: int
    size: int  # number of vectors the pool will hold
    overlap_name: Optional[str] = None  # "o80" (N2 pools only)
    target_overlap: Optional[float] = None  # 0.8 (N2 pools only)

    @property
    def key(self) -> str:
        """The name as ONE path component, for scratch files and stage markers."""
        return self.name.replace("/", "_")


def _pool_specs(config: WorkloadConfig, source: SeedSource) -> List[PoolSpec]:
    if source.mode == "external":
        sizes = source.external_group_sizes
        return [PoolSpec("external", "external", None, len(sizes), int(sizes.sum()))]

    num_seeds = len(source.seed_vectors)
    if config.groups.variants == "none":
        return [PoolSpec(pool_dir_name("none", 1), "none", 1, num_seeds, num_seeds)]

    # One pool for every (target overlap, group size) pair, overlap by overlap.
    specs: List[PoolSpec] = []
    for target in config.groups.target_overlaps:
        overlap_name = overlap_dir_name(target)
        for size in config.groups.group_sizes:
            specs.append(
                PoolSpec(
                    pool_dir_name("n2", size, overlap_name), "n2", size, num_seeds,
                    num_seeds * size, overlap_name, target,
                )
            )

    return specs


def _check_unique_stream_fits(config: WorkloadConfig, specs: List[PoolSpec]) -> None:
    """A duplicate-free stream needs at least as many distinct vectors as a set has queries."""
    if not config.stream.uniform_unique:
        return

    requests = config.stream.total_requests
    too_small = [spec for spec in specs if spec.size < requests]
    if too_small:
        details = ", ".join(f"{spec.name}: {spec.size} vectors" for spec in too_small)
        raise WorkloadError(
            f"the uniform_unique stream needs {requests} different vectors (a set has that "
            f"many queries) but {details}; lower total_requests, drop the small group sizes, "
            "or add groups / group_size"
        )


# ---------------------------------------------------------------------------
# pools
# ---------------------------------------------------------------------------


@dataclass
class PoolData:
    spec: PoolSpec
    vectors: np.ndarray  # (pool_size, d), group after group
    group_sizes: np.ndarray  # (num_groups,)
    statistics: dict
    streams: Dict[str, Stream]  # every stream of the pool's set, total_requests long


def _pool_streams(config: WorkloadConfig, group_sizes: np.ndarray) -> Dict[str, Stream]:
    """Draw every stream of a pool: one per Zipf exponent and, optionally, the unique one."""
    requests = config.stream.total_requests
    streams: Dict[str, Stream] = {}

    for exponent_index, exponent in enumerate(config.stream.zipf_exponents):
        rng = np.random.default_rng(np.random.SeedSequence([config.stream.seed, exponent_index]))
        streams[_stream_name(exponent)] = build_stream(group_sizes, requests, exponent, rng)

    if config.stream.uniform_unique:
        rng = np.random.default_rng(
            np.random.SeedSequence([config.stream.seed, UNIQUE_STREAM_SEED_KEY])
        )
        streams[UNIQUE_STREAM_NAME] = build_unique_stream(group_sizes, requests, rng)

    return streams


def _build_pools(
    config: WorkloadConfig,
    base_set: BaseSet,
    source: SeedSource,
    specs: List[PoolSpec],
    plan: ParallelPlan,
    scratch: Path,
    log: Log,
    resume: Optional[ResumeState],
    store: SharedStore,
    existing: Optional[ExistingFamily],
) -> List[PoolData]:
    pools: List[PoolData] = []
    shared: Optional[N2Shared] = None
    calibrations: Dict[str, OverlapCalibration] = {}

    if any(spec.kind == "n2" for spec in specs):
        # Neighbours and PCA bases depend on neither group size nor overlap: computed once for
        # all pools, or taken from the family that is being extended.
        shared = prepare_neighbours_and_bases(
            config, base_set, source.seed_vectors, plan, scratch, store, log, resume,
            reuse=existing.store if existing is not None else None,
        )

        # One noise scale per target overlap, in the order the overlaps first appear.
        for spec in specs:
            if spec.kind != "n2" or spec.overlap_name in calibrations:
                continue

            stored = existing.store.calibration(spec.overlap_name) if existing is not None else None
            calibration = calibrate_overlap(
                config, base_set, shared, plan, spec.overlap_name, spec.target_overlap, log,
                resume, stored,
            )
            calibrations[spec.overlap_name] = calibration
            if stored is None:
                # Kept in shared/cache.json so that a later run finds alpha without a search.
                settings = calibration_settings(config, spec.target_overlap)
                store.set_calibrations({spec.overlap_name: calibration.to_info(settings)})

    for spec in specs:
        if spec.kind == "external":
            vectors, group_sizes = source.external_vectors, source.external_group_sizes
            statistics = {"external_groups": int(len(group_sizes))}
        elif spec.kind == "none":
            # The given queries are the pool: no neighbour search, no calibration.
            vectors = source.seed_vectors
            group_sizes = np.ones(len(vectors), dtype=np.int64)
            statistics = {"variants": "none", "num_seeds": int(len(vectors))}
        else:
            stage = f"pool_{spec.key}"
            pool_path = scratch / f"pool_{spec.key}.npy"
            statistics_path = scratch / f"pool_{spec.key}_statistics.json"
            calibration = calibrations[spec.overlap_name]
            group_sizes = np.full(spec.num_groups, spec.group_size, dtype=np.int64)

            if resume is not None and resume.done(stage):
                log(f"[resume] pool {spec.name} and its statistics were finished earlier")
                vectors = np.array(np.load(pool_path, mmap_mode="r"))
                statistics = read_json(statistics_path)
            else:
                log(f"[pool {spec.name}] making {spec.size} variants ({plan.cpu_workers} CPU workers)")
                vectors = make_pool(
                    config, shared, spec.num_groups, base_set.dim, spec.group_size,
                    calibration.result.alpha, plan, scratch, spec.key,
                )
                statistics = {
                    "variants": "n2",
                    **pool_statistics(
                        config, base_set, shared, calibration, vectors, spec.group_size, plan
                    ),
                }

                if resume is not None:
                    write_json(statistics_path, statistics)
                    resume.mark(stage, files=[pool_path, statistics_path])

        streams = _pool_streams(config, group_sizes)
        pools.append(PoolData(spec, vectors, group_sizes, statistics, streams))

    return pools


# ---------------------------------------------------------------------------
# main build
# ---------------------------------------------------------------------------


def _estimate_host_bytes(
    config: WorkloadConfig,
    base_set: BaseSet,
    specs: List[PoolSpec],
    num_eval: int,
    num_seeds: int,
) -> int:
    """A generous estimate of the host memory the build holds at its peak (for preflight)."""
    item = base_set.dtype.itemsize
    streams = len(config.stream.zipf_exponents) + (1 if config.stream.uniform_unique else 0)

    # The pool is also copied once when it is loaded back from its scratch file.
    pool_bytes = 2 * sum(spec.size * base_set.dim * item for spec in specs)
    stream_bytes = len(specs) * streams * config.stream.total_requests * BYTES_PER_STREAM_REQUEST

    # One int32 id and one float32 distance per stored evaluation neighbour.
    list_bytes = num_eval * config.evaluation.eval_k * 8
    basis_bytes = num_seeds * config.groups.axes * base_set.dim * 8

    return pool_bytes + stream_bytes + list_bytes + basis_bytes


@dataclass
class _BuildContext:
    """Everything the set-writing code needs, in one place."""

    config: WorkloadConfig
    base_set: BaseSet
    source: SeedSource
    eval_queries: np.ndarray
    plan: ParallelPlan
    pools: List[PoolData]
    eval_lists: Optional[UniverseLists]  # None when an existing family supplies the answers
    work_dir: Path
    shared_dir: Path  # per-pool link sources, removed when the build is done
    store: SharedStore  # shared/ of this build (what a later run reuses)
    existing: Optional[ExistingFamily]  # the family that is being extended, if any
    log: Log
    resume: Optional[ResumeState] = None

    @property
    def link_store(self) -> SharedStore:
        """Where the files that every set links to come from.

        A new family writes them into its own shared/; an extension reads them from the
        family's shared/ (evaluation ground truth, queries).
        """
        return self.existing.store if self.existing is not None else self.store


def _input_description(source: SeedSource, eval_queries: np.ndarray) -> dict:
    """Digests of every query input, to be sure a continued build reads the same queries."""
    return {
        "original_queries": array_digest(source.original_queries),
        "seed_vectors": array_digest(source.seed_vectors),
        "external": array_digest(source.external_vectors, source.external_group_sizes),
        "eval_queries": array_digest(eval_queries),
    }


@dataclass
class _Plan:
    """Everything that is known before any vector file is read (see ``_plan_family``)."""

    source: SeedSource
    eval_queries: np.ndarray
    inputs: dict  # digests of every query input
    specs: List[PoolSpec]  # every pool of the configuration (not only the missing ones)


def _plan_family(config: WorkloadConfig, base_set: BaseSet) -> _Plan:
    """Validate everything that can fail without reading vector data."""
    source: SeedSource = load_seed_source(config, base_set)
    eval_queries = load_eval_queries(config, source, base_set)
    inputs = _input_description(source, eval_queries)
    specs = _pool_specs(config, source)

    _check_unique_stream_fits(config, specs)
    if base_set.num_base < config.evaluation.eval_k:
        raise WorkloadError(
            f"the base has {base_set.num_base} vectors, fewer than the {config.evaluation.eval_k} "
            "neighbours the ground truth stores"
        )

    return _Plan(source, eval_queries, inputs, specs)


def _build_family(
    config: WorkloadConfig,
    base_set: BaseSet,
    work_dir: Path,
    log: Log,
    resume: ResumeState,
    existing: Optional[ExistingFamily] = None,
    planned: Optional[_Plan] = None,
) -> None:
    """Build the pools of the family into ``work_dir``.

    With ``existing`` (a finished family being extended) only the pools it lacks are built;
    the evaluation ground truth, neighbours and bases come from its ``shared/`` directory and
    are not written again.
    """
    timer = StageTimer()
    gt = config.groundtruth
    finished_before = resume.completed()  # stages an earlier, interrupted run completed
    shared_dir, universe_dir = work_dir / SHARED_DIR, work_dir / UNIVERSE_DIR
    store = SharedStore(work_dir / PERSISTENT_SHARED_DIR)

    # ---- everything that can fail without reading vector data fails first --------------
    with timer("plan"):
        if planned is None:
            planned = _plan_family(config, base_set)

        try:
            resume.check_or_set("inputs", planned.inputs)
        except ResumeError as error:
            raise WorkloadError(
                f"{work_dir} holds an unfinished build made for other query files ({error}). "
                f"Delete {work_dir} to start over."
            ) from error

        source, eval_queries = planned.source, planned.eval_queries

        # A run that extends a family builds only the pools that family does not have.
        specs = planned.specs
        if existing is not None:
            specs = [spec for spec in specs if spec.name not in existing.pool_names]

    with timer("resources"):
        plan = resolve_plan(config.parallel, gt.device, gt.base_batch_rows, gt.query_chunk_rows, log)
        if plan.gpus:
            import cupy

            # The main process uses the first selected GPU for the searches it runs itself.
            cupy.cuda.Device(plan.gpus[0].ordinal).use()

        num_seeds = 0 if source.seed_vectors is None else len(source.seed_vectors)
        check_host_memory(
            _estimate_host_bytes(config, base_set, specs, len(eval_queries), num_seeds)
        )
        log(f"[parallel] {plan.describe()}")

        if not np.issubdtype(base_set.dtype, np.integer):
            # For float data the last bits of a distance can depend on the batch sizes, so a
            # continued build has to use the sizes of the first run.
            try:
                resume.check_or_set(
                    "batch_sizes",
                    {"base_batch_rows": plan.base_batch_rows, "query_chunk_rows": plan.query_chunk_rows},
                )
            except ResumeError as error:
                raise WorkloadError(
                    f"{error}; set [groundtruth] base_batch_rows and query_chunk_rows to the "
                    f"values of the first run, or delete {work_dir} to start over"
                ) from error

    # ---- pools and streams ---------------------------------------------------------------
    with timer("pools"):
        pools = _build_pools(
            config, base_set, source, specs, plan, universe_dir, log, resume, store, existing
        )

        for pool in pools:
            log(f"[pool {pool.spec.name}] {len(pool.vectors)} vectors in {len(pool.group_sizes)} groups")

    # ---- lists of the evaluation queries -------------------------------------------------
    # One scan of the base; with list length eval_k the lists are the evaluation answers.
    # The stream queries get their answers in a follow-up stage (stream_gt.py).
    with timer("universe_lists"):
        base_path = base_set.directory / f"base{base_set.suffix}"
        eval_lists: Optional[UniverseLists] = None

        if existing is None:
            eval_lists = scan_lists(
                eval_queries, config.evaluation.eval_k, base_path, base_set.metric, plan,
                universe_dir, "eval", resume=resume,
            )
        else:
            # The evaluation answers are already in the family that is being extended.
            log("[universe] the evaluation ground truth comes from the existing family")

    # ---- the sets ---------------------------------------------------------------------------
    with timer("sets"):
        context = _BuildContext(
            config, base_set, source, eval_queries, plan, pools, eval_lists, work_dir,
            shared_dir, store, existing, log, resume,
        )
        records = _build_sets(context)

    with timer("manifest"):
        index = _family_index(context, records)
        if existing is None:
            index["common"] = common_fingerprint(config, base_set, planned.inputs)
            write_json(work_dir / "family.json", index)
        else:
            # The index of the extended family is merged and written by extend.py, last.
            write_json(work_dir / "family_fragment.json", index)

    # The report is written last so that it also contains the time of the manifest stage.
    write_json(
        work_dir / "build_report.json",
        {
            "mode": "initial" if existing is None else "extension",
            "pools_built": [pool.spec.name for pool in pools],
            "stage_seconds": timer.seconds,
            "parallel": plan.describe(),
            # Stages an interrupted earlier run had finished; their time is not in stage_seconds.
            "resumed_from_stages": finished_before,
        },
    )


# ---------------------------------------------------------------------------
# writing the sets
# ---------------------------------------------------------------------------


@dataclass
class _SetRecord:
    pool: PoolData
    directory: Path
    manifest_sha256: str = ""


def _write_common_files(context: _BuildContext) -> None:
    """Files that are the same in several sets: the queries (new family only) and the pools."""
    suffix = context.base_set.suffix
    if context.existing is None:
        # Queries go to shared/common, which every set links to; an extended family has them.
        common = context.store.common_dir
        if context.source.mode != "external":
            write_array(common / f"seeds{suffix}", context.source.seed_vectors)

        write_array(common / f"eval_query{suffix}", context.eval_queries)

    for pool in context.pools:
        directory = context.shared_dir / f"pool_{pool.spec.key}" / "pool"
        write_array(directory / f"pool{suffix}", pool.vectors)
        write_ids(
            directory / "pool_group_id.ibin",
            np.repeat(np.arange(len(pool.group_sizes)), pool.group_sizes),
        )


def _build_sets(context: _BuildContext) -> List[_SetRecord]:
    """Write the set of every pool: queries per step, linked shared files, workload.json."""
    config, base_set, plan = context.config, context.base_set, context.plan
    suffix = base_set.suffix
    num_steps = config.stream.num_steps
    store, link_store = context.store, context.link_store

    # An extended family takes the evaluation answers of the existing family (the link
    # store); a new family writes them into its own shared/.
    computing_shared = context.existing is None
    resume = context.resume

    if resume is None or not resume.done("common"):
        _write_common_files(context)
        if resume is not None:
            resume.mark("common")

    writer = BoundedWriter(plan.cpu_workers)
    try:
        # The step-0 evaluation answers hold for the whole stream (fixed base) and are shared
        # by every set; the eval_k-long lists ARE the answers.
        if computing_shared and not (resume is not None and resume.done("eval_step0")):
            writer.submit(
                write_groundtruth,
                store.eval_step0_dir / "groundtruth" / "eval" / _step_name(0, ".bin"),
                np.array(context.eval_lists.ids),
                np.array(context.eval_lists.dists),
            )
            if resume is not None:
                writer.finish()  # the file must be complete before the marker is written
                writer = BoundedWriter(plan.cpu_workers)
                resume.mark("eval_step0")

        if resume is not None and resume.done("sets"):
            context.log("[resume] the sets were finished earlier, kept")
            return _finished_records(context)

        if resume is not None:
            # Whatever an interrupted attempt left of the sets is incomplete: start over.
            for pool in context.pools:
                shutil.rmtree(context.work_dir / pool.spec.name / SET_NAME, ignore_errors=True)

        set_dirs = {p.spec.name: context.work_dir / p.spec.name / SET_NAME for p in context.pools}
        boundaries = step_boundaries(config.stream.total_requests, num_steps)

        for step in range(1, num_steps + 1):
            first, last = boundaries[step - 1], boundaries[step]
            for pool in context.pools:
                set_dir = set_dirs[pool.spec.name]

                # The queries of this step, per stream (answers come later, from stream_gt.py).
                for name, stream in pool.streams.items():
                    writer.submit(
                        write_array, set_dir / name / _step_name(step, suffix),
                        pool.vectors[stream.pool_index[first:last]],
                    )
                    writer.submit(
                        write_ids, set_dir / name / _step_name(step, ".group_id.ibin"),
                        stream.group_ids[first:last],
                    )

            if step % 10 == 0 or step == num_steps:
                context.log(f"[sets] step {step}/{num_steps}: queries written")

        writer.finish()
        writer = BoundedWriter(plan.cpu_workers)

        records: List[_SetRecord] = []
        for pool in context.pools:
            set_dir = set_dirs[pool.spec.name]

            # Files shared with other sets are linked in; the rest was written above.
            link_tree(link_store.common_dir, set_dir)
            link_tree(context.shared_dir / f"pool_{pool.spec.key}", set_dir)
            link_tree(link_store.eval_step0_dir, set_dir)
            records.append(_finish_set(context, pool, set_dir))

        if resume is not None:
            os.sync()  # the sets are many small files: flush them all before the marker
            resume.mark("sets")
    finally:
        writer.finish()

    return records


def _finished_records(context: _BuildContext) -> List[_SetRecord]:
    """The records of the sets that an earlier run of this build finished."""
    records = []
    for pool in context.pools:
        set_dir = context.work_dir / pool.spec.name / SET_NAME
        manifest_path = set_dir / "workload.json"
        if not manifest_path.is_file():
            raise WorkloadError(
                f"{set_dir} is marked as finished but has no workload.json; "
                f"delete {context.work_dir} to start over"
            )

        records.append(_SetRecord(pool, set_dir, sha256_file(manifest_path)))

    return records


def _set_config(config: WorkloadConfig, spec: PoolSpec) -> dict:
    """The configuration recorded in the workload.json of one set.

    The pool-defining lists hold only this pool's group size and target overlap, so a set looks
    the same whether it was built with other pools or added later. ``existing`` and the stream
    stage settings are left out.
    """
    description = dataclasses.asdict(config)
    description.pop("existing", None)
    for key in STREAM_STAGE_SETTINGS:
        description["groundtruth"].pop(key, None)

    if spec.kind == "n2":
        description["groups"]["group_sizes"] = (spec.group_size,)
        description["groups"]["target_overlaps"] = (spec.target_overlap,)

    return description


def _finish_set(context: _BuildContext, pool: PoolData, set_dir: Path) -> _SetRecord:
    """Hash the files of one set and write its workload.json."""
    config, base_set, plan = context.config, context.base_set, context.plan

    stream_info = {}
    for name, stream in pool.streams.items():
        diagnostics = repeat_diagnostics(stream)
        stream_info[name] = {
            "kind": stream.kind,
            "exponent": stream.exponent,
            **dataclasses.asdict(diagnostics),
        }
        context.log(
            f"[stream {pool.spec.name}/{SET_NAME}] {name}: exact repeats "
            f"{diagnostics.exact_repeat_fraction:.3f}, "
            f"group revisits {diagnostics.group_revisit_fraction:.3f}"
        )

    environment = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
    }
    if plan.device == "gpu":
        import cupy

        environment["cupy"] = cupy.__version__

    source = context.source
    manifest = {
        "format_version": FORMAT_VERSION,
        "tool_version": __version__,
        "name": config.name,
        "set_name": SET_NAME,
        "pool": {
            "name": pool.spec.name,
            "kind": pool.spec.kind,
            "group_size": pool.spec.group_size,
            "overlap": pool.spec.overlap_name,
            "target_overlap": pool.spec.target_overlap,
            "vectors": int(len(pool.vectors)),
            "groups": int(len(pool.group_sizes)),
        },
        "base_set": {
            "directory": str(base_set.directory),
            "base_row_ids_sha256": base_set.base_row_ids_sha256,
            "num_base": base_set.num_base,
            "dtype": str(base_set.dtype),
            "dim": base_set.dim,
            "metric": base_set.metric,
        },
        "config": _set_config(config, pool.spec),
        "seed_source": {
            "mode": source.mode,
            "num_original_queries": int(len(source.original_queries)),
            "num_groups": int(len(pool.group_sizes)),
            "pool_vectors": int(len(pool.vectors)),
        },
        "groups": pool.statistics,
        "streams": stream_info,
        "groundtruth": {
            "method": "universe_lists",
            # stream_gt.py later records every answered stream below and sets
            # stream_groundtruth to true once all streams of this set are answered.
            "stream_groundtruth": False,
            "stream": {},
            "base_batch_rows": plan.base_batch_rows,
            "query_chunk_rows": plan.query_chunk_rows,
        },
        "environment": environment,
    }

    # Hash every other file so the output can be compared later (hard links hashed once).
    paths = sorted(path for path in set_dir.rglob("*") if path.is_file())
    hashes = hash_files(paths, plan.cpu_workers)
    manifest["files"] = {
        str(path.relative_to(set_dir)): {"bytes": hashes[path][0], "sha256": hashes[path][1]}
        for path in paths
    }

    manifest_path = set_dir / "workload.json"
    write_json(manifest_path, manifest)
    return _SetRecord(pool, set_dir, hash_files([manifest_path], 1)[manifest_path][1])


def _family_index(context: _BuildContext, records: List[_SetRecord]) -> dict:
    """The pools, overlaps and sets of this build, for programs that walk through the family.

    Written as ``family.json`` by a new family and as ``family_fragment.json`` by an
    extension (``extend.py`` merges it into the family's index).
    """
    config = context.config

    # One set per pool, in the order of the configuration.
    pool_order = {pool.spec.name: position for position, pool in enumerate(context.pools)}
    ordered = sorted(records, key=lambda record: pool_order[record.pool.spec.name])

    overlaps: Dict[str, dict] = {}
    for pool in context.pools:
        if pool.spec.overlap_name is not None and pool.spec.overlap_name not in overlaps:
            overlaps[pool.spec.overlap_name] = {
                "name": pool.spec.overlap_name,
                "target_overlap": pool.statistics["target_overlap"],
                "alpha": pool.statistics["alpha"],
                "achieved_overlap": pool.statistics["calibration_overlap"],
                "tolerance": config.groups.overlap_tolerance,
            }

    return {
        "format_version": FORMAT_VERSION,
        "name": config.name,
        "overlaps": list(overlaps.values()),
        "pools": [
            {
                "name": pool.spec.name,
                "kind": pool.spec.kind,
                "group_size": pool.spec.group_size,
                "overlap": pool.spec.overlap_name,
                "vectors": int(len(pool.vectors)),
                "groups": int(len(pool.group_sizes)),
            }
            for pool in context.pools
        ],
        "sets": [
            {
                "path": f"{record.pool.spec.name}/{SET_NAME}",
                "pool": record.pool.spec.name,
                "set_name": SET_NAME,
                "reads": config.stream.total_requests,
                "workload_json_sha256": record.manifest_sha256,
            }
            for record in ordered
        ],
    }
