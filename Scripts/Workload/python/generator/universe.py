"""Universe lists: exact top-k lists of many query vectors, one scan of the base each.

The *universe* is the base set (ids ``0 .. num_base - 1``): every workload set of a family
searches the same, unchanging base. For a group of queries the base is scanned ONCE and the
``list_length`` nearest base vectors of every query are kept, nearest first, ties by the
smaller id (``groundtruth.py``). With ``list_length`` equal to the ground-truth k, the list
of a query IS its answer.

The scan is split into contiguous query ranges, one per worker process (CPU workers, or
``workers_per_gpu`` per GPU), and can be resumed after an interruption (``scan_lists``).
"""

from __future__ import annotations

import contextlib
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from generator.binio import BinReader
from generator.groundtruth import KnnAccumulator, base_blocks, prefetch_blocks
from generator.parallel import (
    ParallelPlan,
    gpu_worker_environment,
    run_cpu_jobs,
    spawn_pool,
    split_ranges,
)
from generator.resume import ResumeState, array_digest, sync_path, touch_durable

# Queries scanned together against one pass over the base.
QUERY_GROUP_ROWS = 1 << 19


# ---------------------------------------------------------------------------
# scanning the base
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ScanJob:
    """Everything a worker needs to scan the base for a range of queries.

    Only paths and numbers, never arrays: the job is pickled to a spawned process and the
    big arrays are shared through memory-mapped ``.npy`` files.
    """

    base_path: str
    metric: str
    device: str  # "cpu" or "gpu"
    device_ordinal: Optional[int]  # cupy device number inside THIS worker (gpu only)
    queries_path: str
    ids_path: str
    dists_path: str
    start: int
    stop: int
    list_length: int
    base_batch_rows: int
    query_chunk_rows: int
    query_group_rows: int

    # Directory of "<first>_<last>.done" markers, one per finished query group; None = no
    # resume. A group with a marker is skipped, because its rows are already in the list files.
    done_dir: Optional[str] = None


def run_scan_job(job: ScanJob) -> int:
    """Fill rows ``[start, stop)`` of the list files; returns the number of queries done."""
    queries = np.load(job.queries_path, mmap_mode="r")
    list_ids = np.load(job.ids_path, mmap_mode="r+")
    list_dists = np.load(job.dists_path, mmap_mode="r+")

    if job.device == "gpu":
        import cupy

        scope = cupy.cuda.Device(job.device_ordinal)
    else:
        scope = contextlib.nullcontext()

    base = BinReader(job.base_path)
    try:
        with scope:
            for first in range(job.start, job.stop, job.query_group_rows):
                last = min(first + job.query_group_rows, job.stop)
                marker = Path(job.done_dir) / f"{first}_{last}.done" if job.done_dir else None
                if marker is not None and marker.exists():
                    continue  # finished by an earlier run of this build

                group = np.array(queries[first:last])

                accumulator = KnnAccumulator(
                    group, job.list_length, job.metric, job.device, job.query_chunk_rows
                )

                # One pass over the base per query group; the next block is read and
                # converted by a helper thread while the current one is being scanned.
                blocks = base_blocks(base, job.base_batch_rows)
                for ids, vectors in prefetch_blocks(blocks):
                    accumulator.add_block(ids, vectors)

                result = accumulator.finish()

                list_ids[first:last] = result.neighbour_ids
                list_dists[first:last] = result.neighbour_dists
                if marker is not None:
                    # The marker may only appear once the rows are safely on disk.
                    list_ids.flush()
                    list_dists.flush()
                    sync_path(job.ids_path)
                    sync_path(job.dists_path)
                    touch_durable(marker)
    finally:
        base.close()

    list_ids.flush()
    list_dists.flush()
    return job.stop - job.start


@dataclass(frozen=True)
class UniverseLists:
    """The finished lists of one group of queries (memory-mapped, read only)."""

    ids: np.ndarray  # (n, K) int32 global ids, nearest first
    dists: np.ndarray  # (n, K) float32 distances
    list_length: int


def _list_files_fit(ids_path: Path, dists_path: Path, count: int, list_length: int) -> bool:
    """Do the list files of an earlier attempt exist with the shape this scan needs?"""
    for path, dtype in ((ids_path, np.int32), (dists_path, np.float32)):
        if not path.is_file():
            return False

        try:
            rows = np.load(path, mmap_mode="r")
        except (OSError, ValueError):
            return False

        if rows.shape != (count, list_length) or rows.dtype != dtype:
            return False

    return True


def scan_lists(
    queries: np.ndarray,
    list_length: int,
    base_path: Path,
    metric: str,
    plan: ParallelPlan,
    scratch_dir: Path,
    name: str,
    query_group_rows: int = QUERY_GROUP_ROWS,
    resume: Optional[ResumeState] = None,
) -> UniverseLists:
    """Scan the base for ``queries`` and return their top-``list_length`` lists.

    One contiguous query range per worker process; a single worker runs in this process.

    With ``resume`` every finished query group leaves a marker, and a repeated call scans only
    the groups without one. A call with other queries, list length, metric or base size than
    the earlier one raises ``ResumeError``; list files of the wrong shape are recreated.
    """
    scratch_dir.mkdir(parents=True, exist_ok=True)
    count = len(queries)
    queries_path = scratch_dir / f"{name}_queries.npy"
    ids_path = scratch_dir / f"{name}_ids.npy"
    dists_path = scratch_dir / f"{name}_dists.npy"
    done_dir = scratch_dir / f"{name}_done" if resume is not None else None

    keep_rows = False
    if resume is not None:
        # An earlier attempt of the same build must have scanned exactly these queries.
        resume.check_or_set(
            f"scan_{name}",
            {
                "queries_sha256": array_digest(queries),
                "list_length": list_length,
                "metric": metric,
                "base_bytes": Path(base_path).stat().st_size,
            },
        )

        keep_rows = _list_files_fit(ids_path, dists_path, count, list_length)
        if not keep_rows:
            shutil.rmtree(done_dir, ignore_errors=True)  # markers without rows are worthless

        done_dir.mkdir(parents=True, exist_ok=True)

    np.save(queries_path, np.ascontiguousarray(queries))

    if not keep_rows:
        # The output files exist before the workers start; each worker fills its own rows.
        ids_file = np.lib.format.open_memmap(
            ids_path, mode="w+", dtype=np.int32, shape=(count, list_length)
        )
        dists_file = np.lib.format.open_memmap(
            dists_path, mode="w+", dtype=np.float32, shape=(count, list_length)
        )
        del ids_file, dists_file

    def make_job(start: int, stop: int, ordinal: Optional[int]) -> ScanJob:
        return ScanJob(
            base_path=str(base_path),
            metric=metric,
            device=plan.device,
            device_ordinal=ordinal,
            queries_path=str(queries_path),
            ids_path=str(ids_path),
            dists_path=str(dists_path),
            start=start,
            stop=stop,
            list_length=list_length,
            base_batch_rows=plan.base_batch_rows,
            query_chunk_rows=plan.query_chunk_rows,
            query_group_rows=query_group_rows,
            done_dir=str(done_dir) if done_dir is not None else None,
        )

    ranges = split_ranges(count, plan.scan_workers)
    if plan.device == "cpu":
        run_cpu_jobs(
            run_scan_job, [make_job(a, b, None) for a, b in ranges], plan.cpu_workers, plan.node_cpus
        )
    else:
        per_gpu = plan.workers_per_gpu
        if len(ranges) == 1:
            # One worker on one GPU: run in this process, which already owns a CUDA context.
            run_scan_job(make_job(ranges[0][0], ranges[0][1], plan.gpus[0].ordinal))
        else:
            _scan_on_gpu_workers(plan, ranges, per_gpu, make_job)

    return UniverseLists(
        ids=np.load(ids_path, mmap_mode="r"),
        dists=np.load(dists_path, mmap_mode="r"),
        list_length=list_length,
    )


def _scan_on_gpu_workers(plan: ParallelPlan, ranges, per_gpu: int, make_job) -> None:
    """Run the query ranges on spawned workers: ``per_gpu`` processes for each GPU.

    A worker sees exactly one GPU (``CUDA_VISIBLE_DEVICES``), so inside it the device number
    is always 0. The ranges are dealt out to the GPUs in order, and all pools run at once.
    """
    with contextlib.ExitStack() as stack:
        pending = []
        for gpu_position, gpu in enumerate(plan.gpus):
            first = gpu_position * per_gpu
            mine = ranges[first : first + per_gpu]
            if not mine:
                continue

            pool = stack.enter_context(
                spawn_pool(
                    len(mine),
                    environment=gpu_worker_environment(gpu.info),
                    cpus=plan.gpu_cpus[gpu_position],
                )
            )

            jobs = [make_job(a, b, 0) for a, b in mine]
            pending.append(pool.map_async(run_scan_job, jobs))

        for result in pending:
            result.get()  # raises the worker's exception, if any
