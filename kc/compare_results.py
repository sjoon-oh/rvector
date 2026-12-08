#!/usr/bin/env python3
"""Compares the result ids of two runs stored as FBSTRM01 files.

Usage: compare_results.py <reference stream_results.bin> <other stream_results.bin>
                          [--steps a:b]

Both the RVector driver (--stream-results-out) and kcload write FBSTRM01
(tools/toucann_bench/include/fugue_bench/stream_results.hpp):
  char[8] "FBSTRM01", uint32 k, first_step, last_step, reserved,
  uint32 rows[last_step - first_step + 1], uint32 ids[total_rows * k] (UINT32_MAX = empty),
  uint8 recorded[total_rows]
Rows of the same step and position hold the same query in both files (same step files).

Prints, over the steps both files hold (or --steps): rows compared, rows whose k ids are equal
in the same order, rows whose id sets are equal, and the mean overlap |A & B| / k.
"""

import struct
import sys

EMPTY = 0xFFFFFFFF


def read_fbstrm(path: str) -> dict:
    """{'k', 'first', 'last', 'steps': {step: [tuple of k ids per row]}} of one file."""
    with open(path, "rb") as handle:
        data = handle.read()
    if data[:8] != b"FBSTRM01":
        raise ValueError(f"{path}: not an FBSTRM01 file")
    k, first, last, _reserved = struct.unpack_from("<4I", data, 8)
    offset = 24
    step_count = last - first + 1
    rows = struct.unpack_from(f"<{step_count}I", data, offset)
    offset += 4 * step_count

    total = sum(rows)
    ids = struct.unpack_from(f"<{total * k}I", data, offset)
    offset += 4 * total * k
    recorded = data[offset:offset + total]

    steps = {}
    row_base = 0
    for index, count in enumerate(rows):
        step_rows = []
        for row in range(count):
            global_row = row_base + row
            if recorded and recorded[global_row] == 0:
                step_rows.append(None)
                continue
            start = global_row * k
            step_rows.append(tuple(ids[start:start + k]))
        steps[first + index] = step_rows
        row_base += count
    return {"k": k, "first": first, "last": last, "steps": steps}


def main() -> int:
    arguments = sys.argv[1:]
    step_range = None
    if "--steps" in arguments:
        position = arguments.index("--steps")
        first, last = (int(part) for part in arguments[position + 1].split(":"))
        step_range = (first, last)
        del arguments[position:position + 2]
    if len(arguments) != 2:
        print(__doc__, file=sys.stderr)
        return 2

    reference = read_fbstrm(arguments[0])
    other = read_fbstrm(arguments[1])
    k = min(reference["k"], other["k"])
    steps = sorted(set(reference["steps"]) & set(other["steps"]))
    if step_range:
        steps = [step for step in steps if step_range[0] <= step <= step_range[1]]

    compared = same_order = same_set = 0
    overlap_sum = 0.0
    for step in steps:
        rows_a = reference["steps"][step]
        rows_b = other["steps"][step]
        for row_a, row_b in zip(rows_a, rows_b):
            if row_a is None or row_b is None:
                continue
            ids_a = [value for value in row_a[:k] if value != EMPTY]
            ids_b = [value for value in row_b[:k] if value != EMPTY]
            compared += 1
            same_order += ids_a == ids_b
            same_set += set(ids_a) == set(ids_b)
            overlap_sum += len(set(ids_a) & set(ids_b)) / k

    if compared == 0:
        print("no common rows")
        return 1
    print(f"steps={steps[0]}..{steps[-1]} rows={compared} k={k} "
          f"same_order={same_order / compared:.6f} same_set={same_set / compared:.6f} "
          f"mean_overlap={overlap_sum / compared:.6f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
