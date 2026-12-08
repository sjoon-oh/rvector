"""Row partition of a raw vector file into base / query row sets (never overlapping).

* ``base_row_ids``   rows of the index, ascending (the raw file is read sequentially). The id
                      of a base vector is its position in this array.
* ``query_row_ids``  rows reserved as queries (``base_rows`` seed source only), ascending.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

BASE_SELECTIONS = ("random", "prefix")


@dataclass(frozen=True)
class RowPartition:
    base_row_ids: np.ndarray  # int64, ascending
    query_row_ids: np.ndarray  # int64, ascending (may be empty)


def _draw_distinct_rows(
    rng: np.random.Generator, first_row: int, population_size: int, count: int
) -> np.ndarray:
    """Draw ``count`` distinct rows from ``[first_row, first_row + population_size)``.

    Random order (a full permutation when the whole population is requested). For large
    draws numpy materialises the whole population (8 bytes per row).
    """
    if count == population_size:
        rows = rng.permutation(population_size)
    else:
        rows = rng.choice(population_size, size=count, replace=False)

    return first_row + rows.astype(np.int64)


def partition_rows(
    total_rows: int,
    num_base: int,
    num_query_rows: int,
    seed: int,
    base_selection: str = "random",
) -> RowPartition:
    """Split ``total_rows`` raw rows into base / query sets.

    ``base_selection="prefix"`` takes the first ``num_base`` rows as the base; the query rows
    are then drawn from the rows after it.
    """
    if base_selection not in BASE_SELECTIONS:
        raise ValueError(f"base_selection must be one of {BASE_SELECTIONS}, got {base_selection!r}")

    if num_base <= 0:
        raise ValueError("num_base must be positive")

    if num_query_rows < 0:
        raise ValueError("num_query_rows must not be negative")

    # Both sets must fit into the file.
    needed_rows = num_base + num_query_rows
    if needed_rows > total_rows:
        raise ValueError(
            f"need {num_base} base + {num_query_rows} query rows = {needed_rows}, "
            f"but the file has only {total_rows} rows"
        )

    rng = np.random.default_rng(seed)

    if base_selection == "prefix":
        # Base is the file prefix; the query rows come from the rows behind it.
        base_row_ids = np.arange(num_base, dtype=np.int64)
        query_row_ids = _draw_distinct_rows(rng, num_base, total_rows - num_base, num_query_rows)
    else:
        # One joint draw guarantees that the two sets are disjoint by construction.
        drawn = _draw_distinct_rows(rng, 0, total_rows, needed_rows)
        base_row_ids = drawn[:num_base]
        query_row_ids = drawn[num_base:]

    return RowPartition(
        base_row_ids=np.sort(base_row_ids),
        query_row_ids=np.sort(query_row_ids),
    )
