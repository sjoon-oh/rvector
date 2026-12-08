#!/usr/bin/env python3
"""One-line summary of a run_matrix.sh cell.

Usage: cell_summary.py <cell output dir> <cell> <label>

Reads (whatever the cell produced):
  driver/summary.json         cells A, B (SkewSearchWorkload): window QPS, recall@10, AIO and
                              kc bytes
  kcload/summary.json         cell E (kcload): QPS and recall@10 as measured by the load client
  server/server-summary.json  cell E (KcSearchServer): kc and AIO bytes while serving
  gpu-memory.csv              nvidia-smi samples "timestamp, MiB" every 500 ms: the peak
  kcstore.log                 the store's own totals at exit ("[kcstore] served calls=...")
Prints one line of key=value pairs; a value that is missing prints as "-".
"""

import json
import re
import sys
from pathlib import Path


def load_json(path: Path) -> dict:
    """The JSON object in `path`, or {} when the file is missing or unreadable."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def first_key(data: dict, names: list):
    """Value of the first of `names` present in `data` (None when none is)."""
    for name in names:
        if name in data:
            return data[name]
    return None


def gpu_peak_mib(path: Path):
    """Largest memory.used sample of the nvidia-smi log (None without samples)."""
    peak = None
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for line in lines:
        fields = [field.strip() for field in line.split(",")]
        if len(fields) < 2 or not fields[-1].isdigit():
            continue
        value = int(fields[-1])
        peak = value if peak is None or value > peak else peak
    return peak


def kcstore_totals(path: Path) -> dict:
    """The store's exit line: calls, ranges and the bytes it served inside gRPC replies
    ("[kcstore] served calls=... ranges=... inline_bytes=... ..."). {} when the line is absent."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {}
    # Only the leading fields are matched; the fields after inline_bytes are not needed here.
    pattern = r"\[kcstore\] served calls=(\d+) ranges=(\d+) inline_bytes=(\d+)"
    matches = re.findall(pattern, text)
    if not matches:
        return {}
    calls, ranges, inline = (int(value) for value in matches[-1])
    return {"calls": calls, "ranges": ranges, "bytes": inline}


def fmt(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def main() -> int:
    if len(sys.argv) != 4:
        print(__doc__, file=sys.stderr)
        return 2
    out, cell, label = Path(sys.argv[1]), sys.argv[2], sys.argv[3]

    driver = load_json(out / "driver" / "summary.json")
    kcload = load_json(out / "kcload" / "summary.json")
    server = load_json(out / "server" / "server-summary.json")
    status = {}
    try:
        for line in (out / "run-status.env").read_text(encoding="utf-8").splitlines():
            key, _, value = line.partition("=")
            status[key] = value
    except OSError:
        pass

    store = kcstore_totals(out / "kcstore.log")

    # In-process cells: the driver's window. Serve cells: the load client's numbers, the
    # server's counters.
    if driver:
        qps = driver.get("window_search_qps")
        recall = driver.get("window_recall_10")
        counters = driver
    else:
        qps = first_key(kcload, ["window_qps", "qps", "measured_qps"])
        recall = first_key(kcload, ["window_recall_10", "recall_10", "recall_at_10", "recall10",
                                    "recall"])
        counters = server

    fields = {
        "CELL": cell,
        "label": label,
        "data_mode": counters.get("kc_data_mode", "file"),
        "qps": qps,
        "recall10": recall,
        "gpu_peak_mib": gpu_peak_mib(out / "gpu-memory.csv"),
        "kc_bytes": counters.get("kc_bytes"),
        "kc_calls": counters.get("kc_calls"),
        # Whole process (prefill included), comparable with the store's own totals below; the
        # server's counters already cover its whole serving period.
        "kc_total_bytes": counters.get("kc_total_bytes", counters.get("kc_bytes")),
        "kc_failed_batches": counters.get("kc_failed_batches"),
        "aio_bytes": counters.get("aio_request_bytes"),
        "memory_posting_rows": counters.get("memory_posting_rows"),
        "kcstore_calls": store.get("calls"),
        "kcstore_bytes": store.get("bytes"),
        "exit": status.get("exit_status"),
        "guard_ok": status.get("guard_ok"),
    }
    print(" ".join(f"{key}={fmt(value)}" for key, value in fields.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
