"""Exact k-nearest-neighbour ground truth over the base vectors.

The base is streamed in blocks, so it never has to fit in memory. Distances are "smaller is
closer": squared L2, or the negated inner product.

Deterministic tie rule
----------------------
Equal distances are broken in favour of the SMALLER global id. Every candidate is encoded as
one ``uint64`` sort key

    key = (order_preserving_bits(distance) << 32) | global_id

Keys are unique (ids are unique), so a partial sort (``partition``) selects the same k winners
on the CPU and on the GPU, and sorting the keys orders them by (distance, id).

Filtered merge
--------------
Encoding and partitioning every distance of a block is the expensive part of a scan. Once a
query holds k candidates, an entry STRICTLY farther than its k-th best cannot win, so only the
other entries are encoded and merged (equal distances are kept: the smaller id may win the
tie). The winners are the same as with the dense merge, which still runs until every query of
a chunk holds k candidates and whenever the filter would keep too many entries.
"""

from __future__ import annotations

import queue
import threading
from typing import Any, Iterable, Iterator, Tuple

import numpy as np

from generator.binio import BinReader, GroundTruth

METRICS = ("l2", "ip")
DEVICES = ("cpu", "gpu")

# Global ids are stored in the low 32 bits of a key and written as int32 in GT files.
MAX_GLOBAL_ID = (1 << 31) - 1
_EMPTY_KEY = np.uint64(0xFFFFFFFFFFFFFFFF)

# The dense merge replaces the filtered merge when more than 1/8 of a block's entries survive
# the filter (then it costs about as much). Both paths give the same winners.
_DENSE_FALLBACK_DIVISOR = 8

# GPU kernel for the filtered merge after the matrix product: turns dot products into
# distances, compares them with the query's threshold and writes each survivor's key straight
# into that query's row of the candidate matrix. Every step is a separately rounded float32
# operation (``__f*_rn``, no fused multiply-add) in the order of ``pairwise_distance``, so the
# distances are bit-identical to the dense merge.
_COLLECT_KERNEL_SOURCE = r"""
extern "C" __global__ void collect_survivors(
    const float* __restrict__ dot,           // (num_queries, num_entries) q . b
    const float* __restrict__ query_sq,      // (num_queries) ||q||^2   (l2 only)
    const float* __restrict__ block_sq,      // (num_entries) ||b||^2   (l2 only)
    const float* __restrict__ threshold,     // (num_queries) k-th best distance
    const long long* __restrict__ global_ids,  // (num_entries)
    const int num_entries,
    const int use_l2,
    const int num_best,                      // k: columns [0, k) of a candidate row hold the best
    const int width,                         // survivor slots per query
    int* __restrict__ survivor_count,        // (num_queries) survivors found, may exceed width
    unsigned long long* __restrict__ candidates)  // (num_queries, num_best + width)
{
    const int row = blockIdx.y;
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column >= num_entries) {
        return;
    }
    const long long index = (long long)row * num_entries + column;

    float distance;
    if (use_l2) {
        // ||q||^2 + ||b||^2 - 2 q.b, clamped at 0; a NaN stays a NaN (like numpy.maximum).
        const float sum = __fadd_rn(query_sq[row], block_sq[column]);
        const float value = __fsub_rn(sum, __fmul_rn(2.0f, dot[index]));
        distance = (value != value) ? value : (value > 0.0f ? value : 0.0f);
    } else {
        distance = -dot[index];
    }

    // Survive unless strictly farther than the k-th best (so that a NaN survives and an equal
    // distance survives: the smaller id decides between equal distances).
    if (distance > threshold[row]) {
        return;
    }
    const int slot = atomicAdd(&survivor_count[row], 1);
    if (slot >= width) {
        return;  // the host sees survivor_count > width and uses the dense merge instead
    }

    // Same key as encode_sort_keys: order-preserving float bits (-0.0 becomes +0.0), then the id.
    const unsigned int bits = __float_as_uint(__fadd_rn(distance, 0.0f));
    const unsigned int ordered = (bits >> 31) ? ~bits : (bits | 0x80000000u);
    candidates[(long long)row * (num_best + width) + num_best + slot] =
        ((unsigned long long)ordered << 32) | (unsigned long long)global_ids[column];
}
"""
_collect_kernel_cache: dict = {}


def _collect_kernel():
    """The compiled ``collect_survivors`` kernel (compiled on first use, then cached)."""
    kernel = _collect_kernel_cache.get("kernel")
    if kernel is None:
        import cupy

        kernel = cupy.RawKernel(_COLLECT_KERNEL_SOURCE, "collect_survivors")
        _collect_kernel_cache["kernel"] = kernel

    return kernel


def array_module(device: str) -> Any:
    """Return numpy for ``cpu`` or cupy for ``gpu`` (raises if cupy is unavailable)."""
    if device == "cpu":
        return np

    if device == "gpu":
        try:
            import cupy
        except ImportError as error:
            raise RuntimeError("device 'gpu' needs the cupy package") from error

        return cupy

    raise ValueError(f"device must be one of {DEVICES}, got {device!r}")


# ---------------------------------------------------------------------------
# key encoding
# ---------------------------------------------------------------------------


def _order_preserving_bits(xp: Any, distances: Any) -> Any:
    """The float32 bit patterns of ``distances`` as uint32 values that sort like the floats."""

    # Adding +0.0 turns -0.0 into +0.0 so that the two zeros never compare differently.
    distances = xp.ascontiguousarray(distances, dtype=xp.float32) + xp.float32(0.0)
    bits = distances.view(xp.uint32)

    # IEEE-754 bit patterns sort correctly as unsigned integers only for non-negative
    # floats; flip every bit of negative values and the sign bit of the others.
    is_negative = (bits >> xp.uint32(31)) == 1
    return xp.where(is_negative, ~bits, bits | xp.uint32(0x80000000))


def encode_sort_keys(xp: Any, distances: Any, global_ids: Any) -> Any:
    """Pack float32 distances (q, n) and int64 ids (n,) into uint64 keys (q, n)."""
    ordered = _order_preserving_bits(xp, distances)
    return (ordered.astype(xp.uint64) << xp.uint64(32)) | global_ids.astype(xp.uint64)[None, :]


def encode_sort_keys_flat(xp: Any, distances: Any, global_ids: Any) -> Any:
    """Pack float32 distances (m,) and the int64 ids (m,) of the same entries into keys (m,)."""
    ordered = _order_preserving_bits(xp, distances)
    return (ordered.astype(xp.uint64) << xp.uint64(32)) | global_ids.astype(xp.uint64)


def decode_sort_keys(xp: Any, keys: Any) -> Tuple[Any, Any]:
    """Inverse of ``encode_sort_keys``: returns (ids int64, distances float32)."""
    ids = (keys & xp.uint64(0xFFFFFFFF)).astype(xp.int64)
    ordered = (keys >> xp.uint64(32)).astype(xp.uint32)
    was_non_negative = (ordered >> xp.uint32(31)) == 1
    bits = xp.where(was_non_negative, ordered & xp.uint32(0x7FFFFFFF), ~ordered)
    return ids, xp.ascontiguousarray(bits).view(xp.float32)


# ---------------------------------------------------------------------------
# distances and accumulation
# ---------------------------------------------------------------------------


def pairwise_distance(xp: Any, queries: Any, query_sq: Any, block: Any, metric: str) -> Any:
    """Distances (q, n) between float32 queries (q, d) and a float32 block (n, d)."""
    if metric == "l2":
        block_sq = (block * block).sum(axis=1)[None, :]

        # ||q - b||^2 = ||q||^2 + ||b||^2 - 2 q.b ; clamp tiny negative rounding noise.
        distances = query_sq + block_sq - 2.0 * (queries @ block.T)
        return xp.maximum(distances, 0.0)

    if metric == "ip":
        return -(queries @ block.T)

    raise ValueError(f"metric must be one of {METRICS}, got {metric!r}")


class KnnAccumulator:
    """Running exact top-k for a fixed set of queries while base blocks stream by."""

    def __init__(
        self,
        queries: np.ndarray,
        k: int,
        metric: str,
        device: str = "cpu",
        query_chunk_rows: int = 1024,
    ) -> None:
        if k < 1:
            raise ValueError("k must be positive")

        if metric not in METRICS:
            raise ValueError(f"metric must be one of {METRICS}, got {metric!r}")

        if query_chunk_rows < 1:
            raise ValueError("query_chunk_rows must be positive")

        if queries.ndim != 2:
            raise ValueError("queries must be a 2-D array")

        self.k = k
        self.metric = metric
        self.xp = array_module(device)
        self.num_queries = queries.shape[0]

        # On the GPU the filtered merge runs as one kernel (``_COLLECT_KERNEL_SOURCE``) when a
        # query chunk fits the kernel's grid (at most 65535 rows); otherwise, and on the CPU,
        # the portable filtered merge runs.
        self._device_kernel = device == "gpu" and query_chunk_rows <= 65535

        # Survivor slots per query in the kernel's candidate matrix; a query with more
        # survivors than that sends its block to the dense merge.
        self._survivor_width = max(64, 2 * k)

        xp = self.xp

        # Queries are cut into chunks so the (chunk x block) distance matrix stays small.
        self._bounds = [
            (start, min(start + query_chunk_rows, self.num_queries))
            for start in range(0, self.num_queries, query_chunk_rows)
        ]
        self._queries = [xp.asarray(queries[a:b], dtype=xp.float32) for a, b in self._bounds]
        self._query_sq = [(chunk * chunk).sum(axis=1)[:, None] for chunk in self._queries]

        # Best k keys per query so far; empty slots hold the largest possible key.
        self._best = [xp.full((b - a, k), _EMPTY_KEY, dtype=xp.uint64) for a, b in self._bounds]

        # Distance of the k-th best entry of every query (+inf while it has fewer than k), and
        # whether every query of the chunk already has k entries. Both always describe
        # ``_best`` of the same chunk; ``_merge_into_chunk`` refreshes them after each merge.
        self._threshold = [xp.full((b - a,), xp.inf, dtype=xp.float32) for a, b in self._bounds]
        self._chunk_is_full = [False] * len(self._bounds)

    def add_block(self, global_ids: np.ndarray, vectors: np.ndarray) -> None:
        """Offer one block of base vectors (unique global ids) to every query."""
        if global_ids.shape[0] != vectors.shape[0]:
            raise ValueError("global_ids and vectors must have the same number of rows")

        if global_ids.shape[0] == 0:
            return

        if global_ids.min() < 0 or global_ids.max() > MAX_GLOBAL_ID:
            raise ValueError("global ids must be in 0..2^31-1")

        xp = self.xp

        # One host -> device copy of the block; every query chunk below reuses it.
        block = xp.asarray(vectors, dtype=xp.float32)
        ids = xp.asarray(global_ids, dtype=xp.int64)

        # ||b||^2 does not depend on the query chunk: the kernel path computes it once here
        # (the same expression as in ``pairwise_distance``, hence the same bits).
        block_sq = (block * block).sum(axis=1) if self._device_kernel else None

        for chunk_index in range(len(self._queries)):
            self._merge_into_chunk(chunk_index, ids, block, block_sq)

    def _merge_into_chunk(
        self, chunk_index: int, ids: Any, block: Any, block_sq: Any = None
    ) -> None:
        """Merge one block into the running top-k of one query chunk.

        The best list is replaced only at the end, so on ``MemoryError`` (cupy's out-of-memory
        error is a subclass) nothing has changed yet: the block is then merged as two halves
        (a one-row block re-raises), with the same winners since a top-k merge is order-free.
        """
        xp = self.xp
        try:
            # The filtered merge needs every query of the chunk to hold k entries; before that
            # (and when the filter would keep too much) the dense merge runs.
            outcome = None
            distances = None
            if self._chunk_is_full[chunk_index] and self._device_kernel:
                # The kernel path never builds the distance matrix, only the dot products.
                outcome = self._merge_collected(chunk_index, ids, block, block_sq)

            if outcome is None:
                distances = pairwise_distance(
                    xp, self._queries[chunk_index], self._query_sq[chunk_index], block,
                    self.metric,
                )
                if self._chunk_is_full[chunk_index] and not self._device_kernel:
                    outcome = self._merge_filtered(chunk_index, distances, ids)

            if outcome is not None:
                merged = outcome
            else:
                merged = self._merge_dense(chunk_index, distances, ids)

            threshold, is_full = self._kth_best_distance(merged)
        except MemoryError:
            if block.shape[0] < 2:
                raise

            self._release_device_memory()
            half = block.shape[0] // 2

            # The halves recompute ||b||^2, so the retry does not depend on the failed attempt.
            self._merge_into_chunk(chunk_index, ids[:half], block[:half])
            self._merge_into_chunk(chunk_index, ids[half:], block[half:])
            return

        # Commit: the best list, its threshold and the full flag change together, and only
        # after the whole merge succeeded.
        self._best[chunk_index] = merged
        self._threshold[chunk_index] = threshold
        self._chunk_is_full[chunk_index] = is_full

    def _merge_collected(self, chunk_index: int, ids: Any, block: Any, block_sq: Any):
        """GPU: filter and encode in one kernel; returns the merged keys or ``None``.

        ``None`` (the caller then runs the dense merge on the same block) means that some
        query had more survivors than its slots (typical for the first blocks after a chunk
        filled up, or for data with many ties) or that the filter kept too many entries.
        """
        xp = self.xp
        k, width = self.k, self._survivor_width
        queries = self._queries[chunk_index]
        num_queries, num_entries = queries.shape[0], block.shape[0]

        # ||b||^2 of this block, unless the caller passed it (retry halves do not).
        if block_sq is None or block_sq.shape[0] != num_entries:
            block_sq = (block * block).sum(axis=1)

        # The same matrix product as in pairwise_distance; the rest happens in the kernel.
        dot = queries @ block.T  # (num_queries, num_entries) float32

        # Candidate matrix: columns [0, k) hold the current winners, the rest the survivors.
        candidates = xp.full((num_queries, k + width), _EMPTY_KEY, dtype=xp.uint64)
        candidates[:, :k] = self._best[chunk_index]
        survivor_count = xp.zeros(num_queries, dtype=xp.int32)

        # One thread per (query, entry): grid x covers the entries, grid y the queries.
        threads = 256
        grid = ((num_entries + threads - 1) // threads, num_queries)
        _collect_kernel()(
            grid, (threads,),
            (
                dot, self._query_sq[chunk_index].reshape(-1), block_sq,
                self._threshold[chunk_index], ids,
                np.int32(num_entries), np.int32(1 if self.metric == "l2" else 0),
                np.int32(k), np.int32(width), survivor_count, candidates,
            ),
        )

        # Two small device-to-host reads: the most survivors of any query, and their total.
        most = int(survivor_count.max())
        if most > width:
            return None

        total = int(survivor_count.sum())
        if total * _DENSE_FALLBACK_DIVISOR > num_queries * num_entries:
            return None

        if total == 0:
            return self._best[chunk_index]

        merged = xp.partition(candidates, k - 1, axis=1)[:, :k]
        return merged

    def _merge_dense(self, chunk_index: int, distances: Any, ids: Any) -> Any:
        """Encode and partition every distance of the block, then merge with the best list."""
        xp = self.xp
        keys = encode_sort_keys(xp, distances, ids)

        # Keep only the k best keys of this block before merging with the running best.
        if keys.shape[1] > self.k:
            keys = xp.partition(keys, self.k - 1, axis=1)[:, : self.k]

        merged = xp.concatenate([self._best[chunk_index], keys], axis=1)
        if merged.shape[1] > self.k:
            merged = xp.partition(merged, self.k - 1, axis=1)[:, : self.k]

        return merged

    def _merge_filtered(self, chunk_index: int, distances: Any, ids: Any):
        """Merge only the entries that can still reach the top-k of their query.

        Returns the merged keys, or ``None`` when so many entries survive that the dense
        merge is cheaper. An entry survives unless it is strictly
        farther than the query's current k-th best (``_threshold``).
        """
        xp = self.xp
        k = self.k
        num_queries, num_entries = distances.shape
        best = self._best[chunk_index]

        # "not (d > t)" rather than "d <= t": a NaN distance then survives, as it does in the
        # dense merge (where it becomes a key that sorts after every number).
        keep = ~(distances > self._threshold[chunk_index][:, None])
        counts = keep.sum(axis=1)  # survivors per query
        total = int(counts.sum())
        if total * _DENSE_FALLBACK_DIVISOR > num_queries * num_entries:
            return None

        if total == 0:
            return best  # no entry of this block can improve any query

        # nonzero walks the matrix row by row, so the survivors of one query are adjacent.
        rows, cols = xp.nonzero(keep)
        keys = encode_sort_keys_flat(xp, distances[rows, cols], ids[cols])

        # Candidate matrix: per query its k current winners, then its survivors (padded with
        # the largest key); survivor r goes to column k + (r - first survivor of its row).
        first_of_row = xp.cumsum(counts) - counts
        slot = xp.arange(total) - first_of_row[rows]
        width = int(counts.max())
        candidates = xp.full((num_queries, k + width), _EMPTY_KEY, dtype=xp.uint64)
        candidates[:, :k] = best
        candidates[rows, k + slot] = keys

        merged = xp.partition(candidates, k - 1, axis=1)[:, :k]
        return merged

    def _kth_best_distance(self, best: Any) -> Tuple[Any, bool]:
        """Per query the distance of its k-th best entry, and whether every query has k."""
        xp = self.xp

        # Of the k kept keys the largest belongs to the k-th best entry.
        kth_key = best.max(axis=1)
        is_empty = kth_key == _EMPTY_KEY
        _, kth_distance = decode_sort_keys(xp, kth_key)
        threshold = xp.where(is_empty, xp.float32(xp.inf), kth_distance).astype(xp.float32)
        return threshold, not bool(is_empty.any())

    def _release_device_memory(self) -> None:
        """Give cached device memory back so that a smaller retry can succeed."""
        if hasattr(self.xp, "get_default_memory_pool"):
            self.xp.get_default_memory_pool().free_all_blocks()

    def finish(self) -> GroundTruth:
        """Sort each query's winners by (distance, id) and return host arrays."""
        xp = self.xp
        id_parts, dist_parts = [], []
        for best in self._best:
            if bool((best == _EMPTY_KEY).any()):
                raise ValueError("fewer than k vectors were offered to the accumulator")

            ids, distances = decode_sort_keys(xp, xp.sort(best, axis=1))
            id_parts.append(_to_host(ids).astype(np.int32))
            dist_parts.append(_to_host(distances).astype(np.float32))

        if not id_parts:
            return GroundTruth(
                neighbour_ids=np.empty((0, self.k), dtype=np.int32),
                neighbour_dists=np.empty((0, self.k), dtype=np.float32),
            )

        return GroundTruth(
            neighbour_ids=np.concatenate(id_parts, axis=0),
            neighbour_dists=np.concatenate(dist_parts, axis=0),
        )


def _to_host(array: Any) -> np.ndarray:
    # cupy arrays expose .get() for the device -> host copy; numpy arrays do not.
    return array.get() if hasattr(array, "get") else array


def prefetch_blocks(
    blocks: Iterable[Tuple[np.ndarray, np.ndarray]], depth: int = 2
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """Yield the same ``(ids, vectors)`` blocks, preparing the next ones in a helper thread.

    Reading and float32 conversion run in the background while the consumer scans the current
    block. At most ``depth`` blocks wait (bounded memory). Producer exceptions are raised in
    the consumer; closing the generator early stops the producer.
    """
    ready: "queue.Queue" = queue.Queue(maxsize=depth)
    stop = threading.Event()
    finished = object()

    def put(item) -> bool:
        # Wait for space, but give up as soon as the consumer has gone away.
        while not stop.is_set():
            try:
                ready.put(item, timeout=0.05)
                return True
            except queue.Full:
                continue

        return False

    def produce() -> None:
        try:
            for ids, vectors in blocks:
                converted = np.ascontiguousarray(vectors, dtype=np.float32)
                if not put((ids, converted)):
                    return

            put(finished)
        except BaseException as error:  # handed to the consumer, which re-raises it
            put(error)

    thread = threading.Thread(target=produce, name="block-prefetch", daemon=True)
    thread.start()
    try:
        while True:
            item = ready.get()
            if item is finished:
                return

            if isinstance(item, BaseException):
                raise item

            yield item
    finally:
        stop.set()
        thread.join(timeout=5.0)


def exact_knn(
    blocks: Iterable[Tuple[np.ndarray, np.ndarray]],
    queries: np.ndarray,
    k: int,
    metric: str,
    device: str = "cpu",
    query_chunk_rows: int = 1024,
) -> GroundTruth:
    """Exact top-k of ``queries`` over all vectors in ``blocks``.

    ``blocks`` yields ``(global_ids, vectors)`` pairs; ids must be unique over the whole
    stream. The result ids are global ids, ordered nearest first, ties by smaller id.
    """
    accumulator = KnnAccumulator(queries, k, metric, device, query_chunk_rows)
    for global_ids, vectors in blocks:
        accumulator.add_block(global_ids, vectors)

    return accumulator.finish()


# ---------------------------------------------------------------------------
# block iteration
# ---------------------------------------------------------------------------


def base_blocks(
    base_reader: BinReader, block_rows: int
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """Yield the base vectors as ``(global_ids, vectors)`` blocks of ``block_rows`` rows.

    Global ids: base row ``i`` has id ``i``.
    """
    num_base = base_reader.num_rows
    for start in range(0, num_base, block_rows):
        block_count = min(block_rows, num_base - start)
        ids = np.arange(start, start + block_count, dtype=np.int64)
        yield ids, base_reader.read_range(start, block_count)
