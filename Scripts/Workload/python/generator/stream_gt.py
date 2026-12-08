"""Follow-up stage: the exact answers of the stream queries of a finished family.

A workload build writes the queries of every stream but not their answers (one scan of the
whole base per distinct query vector: hours on a large data set). This stage computes them
for an existing family and can be repeated:

1. **Scope.** Only the sets of the pools named in ``[groundtruth] stream_pools`` (default
   ``all``); a (set, stream) pair that already has its answers is skipped. A pair answered
   for another ``stream_k`` stops the stage (nothing is deleted).
2. **Distinct vectors.** Every query vector of the pending pairs gets a 128-bit digest of its
   bytes; equal vectors share one list, whichever pool, set or stream they come from.
3. **Lists.** For every vector without a list the base is scanned once and its ``stream_k``
   nearest base vectors are kept (``universe.py``), in segments below
   ``<family>/shared/stream_lists/``. A finished segment is never recomputed, so an
   interrupted stage continues with the next one.
4. **Answers.** The base never changes, so the list of a query IS its answer. Per pending
   pair and step they are written to ``groundtruth/<stream>/step_NNNNN.bin`` in a ``.tmp_``
   folder, which is renamed and then recorded in the set's ``workload.json`` (the commit).

Answer ids are base ids (base row ``i`` is id ``i``); the digests only find a query's list.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import shutil
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Deque, Dict, List, Optional, Tuple

import numpy as np

from generator import __version__
from generator.base_set import BaseSet
from generator.binio import BinReader, write_groundtruth
from generator.config import WorkloadConfig
from generator.extend import ExtensionLock
from generator.layout import (
    PERSISTENT_SHARED_DIR,
    STREAM_LISTS_DIR,
    TMP_PREFIX,
    BoundedWriter,
    hash_files,
)
from generator.manifest import json_text, read_json, sha256_file, write_json
from generator.parallel import ParallelPlan, check_host_memory, resolve_plan
from generator.resume import sync_path, write_text_durable
from generator.universe import scan_lists
from generator.workload import WorkloadError

Log = Callable[[str], None]

# Query vectors per list segment: one base pass each, and the unit of progress that survives
# an interruption (a multiple of the usual query_chunk_rows, 1024).
SEGMENT_VECTORS = 1 << 18
SEGMENT_FORMAT = 1
DIGEST_BYTES = 16  # 128-bit digest of a query vector

# Length of the window over which the "recent" speed of the progress lines is measured.
RECENT_WINDOW_SECONDS = 300.0


class StreamGtError(WorkloadError):
    """The stream answers cannot be computed for this family and configuration."""


# ---------------------------------------------------------------------------
# digests of query vectors
# ---------------------------------------------------------------------------


def row_digests(rows: np.ndarray) -> bytes:
    """The 16-byte digests of all rows, concatenated (row ``i`` is ``result[16*i : 16*i+16]``).

    The digest covers the bytes of the row and its element type and length, so a vector of
    another dtype or dimension can never be mistaken for it.
    """
    rows = np.ascontiguousarray(rows)
    if rows.ndim != 2:
        raise ValueError("expected a 2-D array of query vectors")

    prefix = f"{rows.dtype.str}:{rows.shape[1]}:".encode()
    raw = rows.tobytes()
    stride = rows.shape[1] * rows.dtype.itemsize
    blake = hashlib.blake2b
    return b"".join(
        blake(prefix + raw[start : start + stride], digest_size=DIGEST_BYTES).digest()
        for start in range(0, len(raw), stride)
    )


def digests_as_array(joined: bytes) -> np.ndarray:
    """``(n, 2)`` uint64 view of concatenated digests (two halves of 8 bytes each)."""
    return np.frombuffer(joined, dtype="<u8").reshape(-1, 2)


class DigestIndex:
    """Position of a digest in a collection, found by a binary search over the sorted digests."""

    def __init__(self, digests: np.ndarray) -> None:
        digests = np.asarray(digests, dtype=np.uint64).reshape(-1, 2)

        # Sorted by the first half, then by the second; ``position`` maps back to the input.
        order = np.lexsort((digests[:, 1], digests[:, 0]))
        self._first = np.ascontiguousarray(digests[order, 0])
        self._second = np.ascontiguousarray(digests[order, 1])
        self._position = order.astype(np.int64)

    def __len__(self) -> int:
        return len(self._first)

    def lookup(self, digests: np.ndarray) -> np.ndarray:
        """Input position of every digest, or -1 where it is not in the collection."""
        digests = np.asarray(digests, dtype=np.uint64).reshape(-1, 2)
        result = np.full(len(digests), -1, dtype=np.int64)
        if len(self._first) == 0 or len(digests) == 0:
            return result

        low = np.searchsorted(self._first, digests[:, 0], side="left")
        high = np.searchsorted(self._first, digests[:, 0], side="right")
        run = high - low

        # Almost always exactly one entry has the same first half: compare the second half.
        single = np.flatnonzero(run == 1)
        match = self._second[low[single]] == digests[single, 1]
        result[single[match]] = self._position[low[single[match]]]

        # Two different vectors with the same first half are possible (2^-64 per pair):
        # look through that short run for the second half.
        for index in np.flatnonzero(run > 1):
            for candidate in range(low[index], high[index]):
                if self._second[candidate] == digests[index, 1]:
                    result[index] = self._position[candidate]
                    break

        return result


# ---------------------------------------------------------------------------
# the stored lists
# ---------------------------------------------------------------------------


def universe_description(base_set: BaseSet, list_length: int) -> dict:
    """What the lists of a store depend on: the base, the metric and the list length."""
    return {
        "num_base": base_set.num_base,
        "metric": base_set.metric,
        "dtype": str(base_set.dtype),
        "dim": base_set.dim,
        "base_row_ids_sha256": base_set.base_row_ids_sha256,
        "list_length": int(list_length),
    }


def _describe_universe_difference(stored: dict, current: dict) -> str:
    keys = sorted(set(stored) | set(current))
    return ", ".join(
        f"{key}: was {stored.get(key)}, now {current.get(key)}"
        for key in keys
        if stored.get(key) != current.get(key)
    )


@dataclass
class Segment:
    directory: Path
    count: int
    keys: np.ndarray  # (count, 2) uint64 digests, in memory
    ids: np.ndarray  # (count, L) int32, memory-mapped
    dists: np.ndarray  # (count, L) float32, memory-mapped


class ListStore:
    """The lists of the stream queries, in segments below one directory."""

    FILES = ("keys.npy", "ids.npy", "dists.npy")

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.segments: List[Segment] = []
        self._offsets = np.zeros(1, dtype=np.int64)  # first global row of every segment
        self._index: Optional[DigestIndex] = None

    # ---- opening ----------------------------------------------------------------------

    def open(self, universe: dict, workers: int, batch: Optional[dict] = None) -> None:
        """Load the finished segments; refuse any made for another universe or batch sizes.

        Unfinished ``.tmp_`` folders are removed. Every file is checked against the size and
        sha256 recorded when its segment was written.
        """
        self.segments = []
        if not self.directory.exists():
            self._refresh()
            return

        for leftover in sorted(self.directory.glob(TMP_PREFIX + "*")):
            shutil.rmtree(leftover, ignore_errors=True)

        names = sorted(path for path in self.directory.glob("segment_*") if path.is_dir())
        checks: List[Tuple[Path, Path, str]] = []
        for directory in names:
            meta = read_json(directory / "meta.json")
            if meta["universe"] != universe:
                raise StreamGtError(
                    f"{directory} holds lists made for another base or list length "
                    f"({_describe_universe_difference(meta['universe'], universe)}); the stream "
                    f"answers cannot be mixed. Delete {self.directory} to compute them again."
                )

            # Only float data records batch sizes; a segment without them is accepted.
            if batch is not None and meta.get("batch") not in (None, batch):
                raise StreamGtError(
                    f"{directory} was made with other batch sizes ({meta['batch']}, now {batch}); "
                    "for float data they change the last bits of the distances. Set "
                    "[groundtruth] base_batch_rows and query_chunk_rows to the first values."
                )

            for name in self.FILES:
                checks.append((directory, directory / name, meta["files"][name]))

        self._verify(checks, workers)

        for directory in names:
            meta = read_json(directory / "meta.json")
            self.segments.append(
                Segment(
                    directory,
                    int(meta["count"]),
                    np.load(directory / "keys.npy"),
                    np.load(directory / "ids.npy", mmap_mode="r"),
                    np.load(directory / "dists.npy", mmap_mode="r"),
                )
            )

        self._refresh()

    @staticmethod
    def _verify(checks: List[Tuple[Path, Path, str]], workers: int) -> None:
        def check(item) -> Optional[str]:
            directory, path, recorded = item
            if not path.is_file() or path.stat().st_size != recorded["bytes"]:
                return f"{path} is missing or has another size than recorded"

            if sha256_file(path) != recorded["sha256"]:
                return f"{path} does not match its recorded sha256"

            return None

        with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
            problems = [text for text in executor.map(check, checks) if text]

        if problems:
            raise StreamGtError(
                "damaged stream lists: " + "; ".join(problems[:3])
                + f" (and {len(problems) - 3} more)" * (len(problems) > 3)
                + ". Delete the segment folder to compute its lists again."
            )

    def _refresh(self) -> None:
        counts = [segment.count for segment in self.segments]
        self._offsets = np.concatenate([[0], np.cumsum(counts, dtype=np.int64)])
        keys = (
            np.concatenate([segment.keys for segment in self.segments])
            if self.segments
            else np.empty((0, 2), dtype=np.uint64)
        )
        self._index = DigestIndex(keys)

    # ---- reading ------------------------------------------------------------------------

    def __len__(self) -> int:
        return int(self._offsets[-1])

    def find(self, digests: np.ndarray) -> np.ndarray:
        """Global list row of every digest, or -1 where the store has no list for it."""
        return self._index.lookup(digests)

    def gather(self, rows: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """The lists ``(ids, dists)`` of the given global rows, in the given order."""
        length = self.segments[0].ids.shape[1]
        ids = np.empty((len(rows), length), dtype=np.int32)
        dists = np.empty((len(rows), length), dtype=np.float32)
        segment_of = np.searchsorted(self._offsets, rows, side="right") - 1
        for position in np.unique(segment_of):
            chosen = np.flatnonzero(segment_of == position)
            local = rows[chosen] - self._offsets[position]
            ids[chosen] = self.segments[position].ids[local]
            dists[chosen] = self.segments[position].dists[local]

        return ids, dists

    # ---- writing --------------------------------------------------------------------------

    def next_segment_name(self) -> str:
        return f"segment_{len(self.segments) + 1:06d}"

    def add_segment(
        self, keys: np.ndarray, scratch: Path, universe: dict, batch: Optional[dict]
    ) -> None:
        """Make the lists scanned into ``scratch`` (list_ids.npy, list_dists.npy) a segment.

        Files are renamed, the digests and a ``meta.json`` (sizes, sha256) added and flushed;
        only then does the folder get the name ``open`` recognises, so a crash leaves either
        no segment or a complete one.
        """
        np.save(scratch / "keys.npy", np.ascontiguousarray(keys, dtype=np.uint64))
        os.replace(scratch / "list_ids.npy", scratch / "ids.npy")
        os.replace(scratch / "list_dists.npy", scratch / "dists.npy")
        (scratch / "list_queries.npy").unlink(missing_ok=True)

        files = {}
        for name in self.FILES:
            path = scratch / name
            sync_path(path)
            files[name] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}

        meta = {
            "format": SEGMENT_FORMAT,
            "tool_version": __version__,
            "count": int(len(keys)),
            "universe": universe,
            "batch": batch,
            "files": files,
        }
        write_text_durable(scratch / "meta.json", json_text(meta))

        final = self.directory / self.next_segment_name()
        os.replace(scratch, final)
        sync_path(self.directory)

        self.segments.append(
            Segment(
                final, int(len(keys)), np.load(final / "keys.npy"),
                np.load(final / "ids.npy", mmap_mode="r"),
                np.load(final / "dists.npy", mmap_mode="r"),
            )
        )
        self._refresh()


# ---------------------------------------------------------------------------
# progress lines
# ---------------------------------------------------------------------------


def format_duration(seconds: float) -> str:
    """``3h 02m``, ``12m 05s`` or ``41s`` (hours and minutes only from one hour on)."""
    seconds = max(0, int(round(seconds)))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"

    if minutes:
        return f"{minutes}m {secs:02d}s"

    return f"{secs}s"


class Progress:
    """Prints a progress line at most every ``interval`` seconds, with speed and time left.

    The speed is measured on the last ``RECENT_WINDOW_SECONDS`` and on the whole run; the
    time left uses the recent speed.
    """

    def __init__(
        self, log: Log, interval: float, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self._log = log
        self._interval = interval
        self._clock = clock
        self._label = ""
        self._unit = ""
        self._total = 0
        self._done = 0
        self._start_done = 0
        self._started = 0.0
        self._last_printed = 0.0
        self._samples: Deque[Tuple[float, int]] = deque()
        self._lock = threading.Lock()

    def start(self, label: str, total: int, unit: str, already_done: int = 0) -> None:
        with self._lock:
            now = self._clock()
            self._label, self._unit, self._total = label, unit, total
            self._done = already_done
            self._start_done = already_done
            self._started = self._last_printed = now
            self._samples = deque([(now, already_done)])

    def update(self, done: int, note: str = "") -> None:
        """Record progress; prints when the interval has passed since the last line."""
        with self._lock:
            now = self._clock()
            self._done = done
            self._samples.append((now, done))
            while len(self._samples) > 2 and now - self._samples[1][0] > RECENT_WINDOW_SECONDS:
                self._samples.popleft()

            if now - self._last_printed >= self._interval:
                self._print(now, note)

    def report_if_due(self, note: str = "") -> None:
        """Print a line if the interval has passed (called by a timer while work is running)."""
        with self._lock:
            now = self._clock()
            if now - self._last_printed >= self._interval:
                self._print(now, note)

    def finish(self, note: str = "") -> None:
        with self._lock:
            self._print(self._clock(), note)

    def _print(self, now: float, note: str) -> None:
        self._last_printed = now
        elapsed = now - self._started
        first_time, first_done = self._samples[0]
        last_time, last_done = self._samples[-1]

        # Speeds are measured up to the LAST update, not up to now: the count moves only when a
        # segment finishes, and dividing by the time up to now would make the speed fall
        # between segments although nothing slowed down.
        recent_span = last_time - first_time
        advanced = last_done - first_done
        recent = advanced / recent_span if recent_span > 0 and advanced > 0 else 0.0
        overall_span = last_time - self._started
        overall = (last_done - self._start_done) / overall_span if overall_span > 0 else 0.0

        percent = 100.0 * self._done / self._total if self._total else 100.0
        left = (
            format_duration((self._total - self._done) / recent)
            if recent > 0 and self._done < self._total
            else ("0s" if self._done >= self._total else "unknown")
        )
        line = (
            f"[stream gt] {self._label} {self._done:,}/{self._total:,} ({percent:.1f}%) · "
            f"{recent:.1f} {self._unit}/s recent, {overall:.1f} overall · eta {left} · "
            f"elapsed {format_duration(elapsed)}"
        )
        self._log(line + (f" · {note}" if note else ""))


class Ticker:
    """Calls ``function`` every ``period`` seconds on a helper thread until it is closed."""

    def __init__(self, function: Callable[[], None], period: float = 1.0) -> None:
        self._function = function
        self._period = period
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="stream-gt-progress", daemon=True)

    def __enter__(self) -> "Ticker":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join(timeout=5.0)

    def _run(self) -> None:
        while not self._stop.wait(self._period):
            self._function()


# ---------------------------------------------------------------------------
# which (set, stream) pairs there are
# ---------------------------------------------------------------------------


@dataclass
class StreamPair:
    """The answers of one stream of one set."""

    pool: str  # o50/g200
    set_name: str  # u0
    stream: str  # stream_zipf_0.9
    set_dir: Path
    manifest: dict  # the parsed workload.json of the set (shared by the pairs of one set)
    num_steps: int
    requests: int

    @property
    def label(self) -> str:
        return f"{self.pool}/{self.set_name} {self.stream}"

    @property
    def final_dir(self) -> Path:
        return self.set_dir / "groundtruth" / self.stream

    @property
    def tmp_dir(self) -> Path:
        return self.set_dir / "groundtruth" / (TMP_PREFIX + self.stream)


def _matching_pools(patterns: Tuple[str, ...], pool_names: List[str]) -> List[str]:
    """The pools named by ``stream_pools`` (``all`` or names / globs), in family order."""
    if patterns == ("all",):
        return list(pool_names)

    chosen: List[str] = []
    for pattern in patterns:
        matches = [name for name in pool_names if fnmatch.fnmatchcase(name, pattern)]
        if not matches:
            raise StreamGtError(
                f"[groundtruth] stream_pools: {pattern!r} matches no pool of the family "
                f"(pools: {', '.join(pool_names)})"
            )

        chosen.extend(name for name in matches if name not in chosen)

    return [name for name in pool_names if name in chosen]


def stream_state(manifest: dict, stream: str, stream_k: int) -> str:
    """``complete``, ``missing`` or ``mismatch`` for one stream of one set.

    Older sets that computed the answers during the build have
    ``groundtruth.stream_groundtruth = true`` and no per-stream record: they are complete for
    the ``stream_k`` of their configuration.
    """
    groundtruth = manifest["groundtruth"]
    record = groundtruth.get("stream", {}).get(stream)
    if record is not None and record.get("complete"):
        return "complete" if record["stream_k"] == stream_k else "mismatch"

    if groundtruth.get("stream_groundtruth") and "stream" not in groundtruth:
        recorded_k = manifest["config"]["groundtruth"].get("stream_k")
        return "complete" if recorded_k == stream_k else "mismatch"

    return "missing"


def select_pairs(
    config: WorkloadConfig, family_dir: Path, index: dict, stream_k: int
) -> Tuple[List[StreamPair], List[StreamPair], List[str]]:
    """``(pending pairs, complete pairs, mismatch messages)`` for the pools in scope."""
    pool_names = [pool["name"] for pool in index["pools"]]
    in_scope = set(_matching_pools(config.groundtruth.stream_pools, pool_names))
    pending: List[StreamPair] = []
    complete: List[StreamPair] = []
    mismatches: List[str] = []

    for entry in index["sets"]:
        if entry["pool"] not in in_scope:
            continue

        set_dir = family_dir / entry["path"]
        manifest = read_json(set_dir / "workload.json")

        # Every request of a set is a query: the stream sizes come from its configuration.
        num_steps = int(manifest["config"]["stream"]["num_steps"])
        requests = int(manifest["config"]["stream"]["total_requests"])
        for stream in manifest["streams"]:
            pair = StreamPair(
                entry["pool"], entry["set_name"], stream, set_dir, manifest, num_steps, requests
            )
            state = stream_state(manifest, stream, stream_k)
            if state == "complete":
                complete.append(pair)
            elif state == "mismatch":
                mismatches.append(pair.label)
            else:
                pending.append(pair)

    return pending, complete, mismatches


# ---------------------------------------------------------------------------
# the stage
# ---------------------------------------------------------------------------


def _sync_family_hashes(family_dir: Path) -> int:
    """Make ``family.json`` carry the current sha256 of every set's workload.json."""
    index_path = family_dir / "family.json"
    index = read_json(index_path)

    changed = 0
    for entry in index["sets"]:
        current = sha256_file(family_dir / entry["path"] / "workload.json")
        if entry.get("workload_json_sha256") != current:
            entry["workload_json_sha256"] = current
            changed += 1

    if changed:
        write_json(index_path, index)

    return changed


def _step_queries(pair: StreamPair, step: int, suffix: str) -> np.ndarray:
    reader = BinReader(pair.set_dir / pair.stream / f"step_{step:05d}{suffix}")
    try:
        return reader.read_range(0, reader.num_rows)
    finally:
        reader.close()


def _collect_new_vectors(
    pending: List[StreamPair], store: ListStore, suffix: str, progress: Progress
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Distinct query vectors of the pending pairs that the store has no list for.

    Returns ``(vectors, digests (n, 2), reused)``: the vectors in the order of their first
    request, their digests, and how many distinct vectors the store already covered.
    """
    first_seen: Dict[bytes, int] = {}
    covered: set = set()
    parts: List[np.ndarray] = []
    digest_parts: List[bytes] = []

    total_files = sum(pair.num_steps for pair in pending)
    progress.start("reading query files", total_files, "files")
    done_files = 0
    for pair in pending:
        for step in range(1, pair.num_steps + 1):
            rows = _step_queries(pair, step, suffix)
            joined = row_digests(rows)
            in_store = store.find(digests_as_array(joined)) >= 0

            new_positions = []
            for position in range(len(rows)):
                key = joined[position * DIGEST_BYTES : (position + 1) * DIGEST_BYTES]
                if in_store[position]:
                    covered.add(key)
                elif key not in first_seen:
                    first_seen[key] = len(first_seen)
                    new_positions.append(position)

            if new_positions:
                parts.append(rows[new_positions])
                digest_parts.append(
                    b"".join(
                        joined[p * DIGEST_BYTES : (p + 1) * DIGEST_BYTES] for p in new_positions
                    )
                )

            done_files += 1
            progress.update(done_files)

    progress.finish()

    if not parts:
        empty = np.empty((0, 0))
        return empty, np.empty((0, 2), dtype=np.uint64), len(covered)

    vectors = np.concatenate(parts, axis=0)
    digests = digests_as_array(b"".join(digest_parts)).copy()
    return vectors, digests, len(covered)


def _fsync_files(paths: List[Path], workers: int) -> None:
    def sync(path: Path) -> None:
        sync_path(path)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        list(executor.map(sync, paths))


def _answer_pair(pair: StreamPair, store: ListStore, suffix: str, plan: ParallelPlan) -> None:
    """Write the answer files of one pair into its ``.tmp_`` folder.

    The lists hold the ``stream_k`` nearest base vectors of every query, so the answer of a
    step is the lists of its queries, in request order.
    """
    shutil.rmtree(pair.tmp_dir, ignore_errors=True)
    pair.tmp_dir.mkdir(parents=True)

    writer = BoundedWriter(plan.cpu_workers)
    try:
        for step in range(1, pair.num_steps + 1):
            queries = _step_queries(pair, step, suffix)

            # Find the list of every query by the digest of its bytes.
            rows = store.find(digests_as_array(row_digests(queries)))
            if (rows < 0).any():
                raise StreamGtError(f"{pair.label}: a query of step {step} has no list")

            ids, dists = store.gather(rows)
            writer.submit(
                write_groundtruth, pair.tmp_dir / f"step_{step:05d}.bin", ids, dists
            )
    finally:
        writer.finish()


def _commit_pair(pair: StreamPair, stream_k: int, plan: ParallelPlan) -> None:
    """Make the answers of a pair visible: rename the folder, then record it (the commit)."""
    files = sorted(pair.tmp_dir.glob("step_*.bin"))
    _fsync_files(files, plan.cpu_workers)
    sync_path(pair.tmp_dir)

    # A final folder without a record is the leftover of a stage that died between the rename
    # and the record: it is not trusted and is replaced.
    shutil.rmtree(pair.final_dir, ignore_errors=True)
    os.replace(pair.tmp_dir, pair.final_dir)
    sync_path(pair.final_dir.parent)

    final_files = sorted(pair.final_dir.glob("step_*.bin"))
    hashes = hash_files(final_files, plan.cpu_workers)

    manifest = pair.manifest
    groundtruth = manifest["groundtruth"]
    groundtruth.setdefault("stream", {})[pair.stream] = {
        "complete": True,
        "stream_k": stream_k,
        "requests": pair.requests,
        "steps": pair.num_steps,
    }
    for path in final_files:
        relative = str(path.relative_to(pair.set_dir))
        manifest["files"][relative] = {"bytes": hashes[path][0], "sha256": hashes[path][1]}

    # ``stream_groundtruth`` turns true once every stream of the set is answered.
    done = all(
        groundtruth["stream"].get(stream, {}).get("complete") for stream in manifest["streams"]
    )
    groundtruth["stream_groundtruth"] = bool(done)
    groundtruth["stream_k"] = stream_k

    # Writing workload.json is the commit point of the pair.
    write_json(pair.set_dir / "workload.json", manifest)


def run_stream_groundtruth(
    config: WorkloadConfig,
    base_set: BaseSet,
    family_dir: Path,
    log: Log,
    clock: Callable[[], float] = time.monotonic,
) -> None:
    """Compute the missing stream answers of a finished family (safe to repeat)."""
    started = clock()
    lock = ExtensionLock(family_dir.with_name(family_dir.name + ".extending.lock"))
    lock.acquire()
    try:
        _run_locked(config, base_set, family_dir, log, clock, started)
    finally:
        lock.release()


def release_device_memory() -> None:
    """Give back the GPU memory that this process caches (and nothing else).

    The build runs in the same process before this stage; the blocks its CUDA memory pool
    keeps would make the GPU look busy to ``resolve_plan``. Afterwards the process holds only
    its CUDA context.
    """
    cupy = sys.modules.get("cupy")
    if cupy is None:
        return

    cupy.get_default_memory_pool().free_all_blocks()
    cupy.get_default_pinned_memory_pool().free_all_blocks()


def _run_locked(config, base_set, family_dir, log, clock, started) -> None:
    gt = config.groundtruth
    index = read_json(family_dir / "family.json")

    # An earlier run may have stopped between the record of a set and the family index.
    _sync_family_hashes(family_dir)

    if base_set.num_base < gt.stream_k:
        raise StreamGtError(
            f"the base has {base_set.num_base} vectors, fewer than stream_k = {gt.stream_k}"
        )

    pending, complete, mismatches = select_pairs(config, family_dir, index, gt.stream_k)
    if mismatches:
        shown = ", ".join(mismatches[:3]) + (" ..." if len(mismatches) > 3 else "")
        raise StreamGtError(
            f"{len(mismatches)} answer sets exist for another stream_k than the configured "
            f"{gt.stream_k} ({shown}); delete their groundtruth/stream_* folders to compute "
            "them again, or set stream_k to the value they were made with"
        )

    log(
        f"[stream gt] scope: {len(pending) + len(complete)} (set, stream) pairs, "
        f"{len(complete)} already answered, {len(pending)} to do"
    )
    if not pending:
        _sync_family_hashes(family_dir)
        return

    release_device_memory()  # the build's cached blocks must not make the GPU look busy
    plan = resolve_plan(config.parallel, gt.device, gt.base_batch_rows, gt.query_chunk_rows, log)
    if plan.gpus:
        import cupy

        cupy.cuda.Device(plan.gpus[0].ordinal).use()

    # For float data the batch sizes change the last bits of the distances, so every segment
    # records them (``ListStore.open`` refuses other values).
    float_batch = (
        None
        if np.issubdtype(base_set.dtype, np.integer)
        else {"base_batch_rows": plan.base_batch_rows, "query_chunk_rows": plan.query_chunk_rows}
    )

    # A list holds exactly the stream_k answers of its query.
    list_length = gt.stream_k
    universe = universe_description(base_set, list_length)
    suffix = base_set.suffix
    base_path = base_set.directory / f"base{suffix}"

    store = ListStore(family_dir / PERSISTENT_SHARED_DIR / STREAM_LISTS_DIR)
    store.directory.mkdir(parents=True, exist_ok=True)
    store.open(universe, plan.cpu_workers, float_batch)

    progress = Progress(log, gt.progress_seconds, clock)
    vectors, digests, reused = _collect_new_vectors(pending, store, suffix, progress)
    num_new = len(digests)

    requests = sum(pair.requests for pair in pending)
    answer_bytes = requests * gt.stream_k * 8
    list_bytes = num_new * (list_length * 8 + DIGEST_BYTES)
    log(
        f"[stream gt] distinct query vectors without a list: {num_new:,} "
        f"({reused:,} already in the store); list length {list_length}, base "
        f"{base_set.num_base:,} vectors; disk needed: answers {answer_bytes / 2**30:.1f} GiB, "
        f"lists {list_bytes / 2**30:.1f} GiB"
    )

    free = shutil.disk_usage(family_dir).free
    if (answer_bytes + list_bytes) * 1.05 > free:
        raise StreamGtError(
            f"not enough disk space below {family_dir}: about "
            f"{(answer_bytes + list_bytes) / 2**30:.1f} GiB are needed, "
            f"{free / 2**30:.1f} GiB are free"
        )

    check_host_memory(int(vectors.nbytes + num_new * 160))

    # ---- lists ---------------------------------------------------------------------------
    if num_new:
        progress.start("lists", num_new, "vectors")
        with Ticker(lambda: progress.report_if_due("segment running")):
            for first in range(0, num_new, SEGMENT_VECTORS):
                last = min(first + SEGMENT_VECTORS, num_new)
                scratch = store.directory / (TMP_PREFIX + store.next_segment_name())
                shutil.rmtree(scratch, ignore_errors=True)
                scratch.mkdir()

                scan_lists(
                    vectors[first:last], list_length, base_path, base_set.metric, plan,
                    scratch, "list",
                )
                store.add_segment(digests[first:last], scratch, universe, float_batch)
                progress.update(last)

        progress.finish()

    del vectors

    # ---- answers -------------------------------------------------------------------------
    progress.start("answers", len(pending), "pairs")
    for position, pair in enumerate(pending, start=1):
        _answer_pair(pair, store, suffix, plan)
        _commit_pair(pair, gt.stream_k, plan)
        progress.update(position, pair.label)

    progress.finish()

    _sync_family_hashes(family_dir)

    seconds = clock() - started
    report = {
        "stage": "stream_groundtruth",
        "tool_version": __version__,
        "stream_k": gt.stream_k,
        "pairs_answered": len(pending),
        "pairs_skipped": len(complete),
        "vectors_scanned": num_new,
        "vectors_reused": reused,
        "seconds": seconds,
        "parallel": plan.describe(),
    }
    number = 1 + len(list(family_dir.glob("build_report_stream_groundtruth_*.json")))
    write_json(family_dir / f"build_report_stream_groundtruth_{number}.json", report)

    log(f"[stream gt] done in {format_duration(seconds)}: {len(pending)} pairs answered")
