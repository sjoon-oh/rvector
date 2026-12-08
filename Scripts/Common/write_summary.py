#!/usr/bin/env python3
"""Write summary.md and counters-window-delta.tsv into one run log directory.

The run log directory is the one Common/run_logged.sh creates (Scripts/Logs/<label>-<time>/):
settings.env, environment.txt, command.txt, run-status.env and the driver outputs in driver/.

counters-window-delta.tsv
    Every key=value of the two counter dumps of the measured window
    (driver/diagnostics-window-start-gpu.txt and -end-gpu.txt), one row per "section.key":
    start value, end value and, for integers, end - start. The counters are cumulative, so the
    difference is what the measured window did.
summary.md
    Inputs, environment, driver binary, command line, exit status and duration, the results of
    driver/summary.json, and the counter summary of the window: hit rate (fast hits over all
    lookups, as Common/summarize_runs.py computes it), SSD logical reads, the time counters
    (*_ns keys) and the must-be-zero counters of Common/summarize_runs.py.

Usage: write_summary.py <run log directory>
"""

import hashlib
import json
import os
import pathlib
import shlex
import sys
import time

# The helper lists of summarize_runs.py (same directory); -I leaves the script directory out of
# sys.path, so it is added here.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import summarize_runs  # noqa: E402

# Results of driver/summary.json shown in summary.md, in this order (all keys stay in the file).
RESULT_KEYS = [
    "window_search_qps", "window_queries", "window_s", "window_recall_10", "window_tie_recall_10",
    "window_recall_k", "search_call_ms_p50", "search_call_ms_p99", "run_wall_s",
    "prefill_stage_queries", "prefill_stage_s", "prefill_settle_s", "cache_quiet_s",
    "cache_snapshot_load", "cache_snapshot_save", "cache_snapshot_file",
    "recall_distance_mismatched",
]


def read_env(path):
    """name -> value of a file of shell-quoted name=value lines (repeated names: a list)."""
    values = {}
    if not path.exists():
        return values
    for line in path.read_text().splitlines():
        name, separator, quoted = line.partition("=")
        if not separator:
            continue
        words = shlex.split(quoted) if quoted else [""]
        value = words[0] if words else ""
        if name in values:
            previous = values[name]
            values[name] = (previous if isinstance(previous, list) else [previous]) + [value]
        else:
            values[name] = value
    return values


def read_dump(path):
    """(section, key) -> raw value of one counter dump, in file order (first value wins)."""
    values = {}
    if not path.exists():
        return values
    for line in path.read_text(errors="replace").splitlines():
        words = line.split()
        if not words or not words[0].endswith(":"):
            continue
        section = words[0][:-1]
        for word in words[1:]:
            key, separator, value = word.partition("=")
            if separator:
                values.setdefault((section, key), value)
    return values


def as_int(text):
    try:
        return int(text)
    except (TypeError, ValueError):
        return None


def write_delta_table(log_dir, start, end):
    """counters-window-delta.tsv: one row per section.key of the two dumps."""
    keys = list(start) + [key for key in end if key not in start]
    with open(log_dir / "counters-window-delta.tsv", "w") as out:
        out.write("key\tstart\tend\tdelta\n")
        for section, key in keys:
            first = start.get((section, key), "")
            last = end.get((section, key), "")
            a, b = as_int(first), as_int(last)
            delta = str(b - a) if a is not None and b is not None else "-"
            out.write(f"{section}.{key}\t{first}\t{last}\t{delta}\n")
    return len(keys)


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main(arguments):
    log_dir = pathlib.Path(arguments[0])
    driver = log_dir / "driver"
    settings = read_env(log_dir / "settings.env")
    status = read_env(log_dir / "run-status.env")
    lines = [f"# Run {log_dir.name}", ""]

    # --- Outcome -------------------------------------------------------------------------------
    started, ended = as_int(status.get("started")), as_int(status.get("ended"))
    lines += ["## Outcome", "",
              f"- exit status: {status.get('exit_status', 'unknown')}"]
    if started is not None and ended is not None:
        lines.append(f"- started: {time.strftime('%F %T', time.localtime(started))}, "
                     f"ended: {time.strftime('%F %T', time.localtime(ended))}, "
                     f"duration: {ended - started} s")
    lines.append("")

    # --- Results of the driver -----------------------------------------------------------------
    summary_path = driver / "summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        lines += ["## Results (driver/summary.json)", "", "| key | value |", "|---|---|"]
        lines += [f"| {key} | {summary[key]} |" for key in RESULT_KEYS if key in summary]
        lines += ["", "All keys: `driver/summary.json`.", ""]
    else:
        lines += ["## Results", "", "No driver/summary.json (the run ended before it).", ""]

    # --- Counters of the measured window -------------------------------------------------------
    start_path = driver / "diagnostics-window-start-gpu.txt"
    end_path = driver / "diagnostics-window-end-gpu.txt"
    if start_path.exists() and end_path.exists():
        rows = write_delta_table(log_dir, read_dump(start_path), read_dump(end_path))
        # First value per key over all sections, with the renames of summarize_runs.py.
        first = summarize_runs.counters(start_path)
        last = summarize_runs.counters(end_path)

        def delta(key):
            return last.get(key, 0) - first.get(key, 0)

        hits = delta("fast_hits") + delta("repair_hits")
        lookups = hits + delta("demand_misses")
        queries = summary.get("window_queries", 0) if summary_path.exists() else 0
        lines += ["## Counters of the measured window (end - start)", "",
                  f"- lookups {lookups}, fast hits {hits}, demand misses {delta('demand_misses')}, "
                  f"hit rate {hits / lookups:.4f}" if lookups else "- no lookups counted"]
        read_bytes = delta("logical_read_bytes")
        read_operations = delta("logical_read_operations")
        per_query = f" ({read_bytes / queries / 1024:.1f} KiB per query)" if queries else ""
        lines.append(f"- SSD logical reads: {read_operations} operations, {read_bytes} bytes"
                     f"{per_query}")

        # Time counters: every *_ns key (stage times, latency sums) that grew in the window.
        stages = sorted(((key, delta(key)) for key in last if key.endswith("_ns")),
                        key=lambda item: -item[1])
        stages = [(key, value) for key, value in stages if value > 0]
        if stages:
            lines += ["", "| time counter (*_ns) | ms | us per query |", "|---|---|---|"]
            for key, value in stages:
                per = f"{value / 1000 / queries:.1f}" if queries else "-"
                lines.append(f"| {key} | {value / 1e6:.1f} | {per} |")

        # Must-be-zero counters (whole-run values at the window end).
        violations = [key for key in summarize_runs.INVARIANT_KEYS if last.get(key, 0) != 0]
        lines += ["", "- must-be-zero counters not zero: "
                  + (", ".join(violations) if violations else "none"),
                  f"- all {rows} counters: `counters-window-delta.tsv`; the dumps themselves: "
                  "`driver/diagnostics-*.txt`, final values: `driver/drain-trace.txt`", ""]
    else:
        lines += ["## Counters", "", "No window counter dumps in driver/.", ""]

    # --- Inputs, driver binary and command -----------------------------------------------------
    lines += ["## Inputs (settings.env)", "", "| name | value |", "|---|---|"]
    for name, value in settings.items():
        shown = " ".join(value) if isinstance(value, list) else value
        lines.append(f"| {name} | `{shown}` |")
    lines.append("")
    binary = settings.get("BINARY")
    if isinstance(binary, str) and os.path.isfile(binary):
        info = os.stat(binary)
        lines += ["## Driver binary", "", f"- path: `{binary}`",
                  f"- sha256: `{sha256_of(binary)}`",
                  f"- size {info.st_size} bytes, modified "
                  f"{time.strftime('%F %T', time.localtime(info.st_mtime))}", ""]
    command_path = log_dir / "command.txt"
    if command_path.exists():
        words = command_path.read_text().splitlines()
        lines += ["## Driver command", "", "```", " ".join(shlex.quote(word) for word in words),
                  "```", ""]

    # --- Environment and files -----------------------------------------------------------------
    environment = log_dir / "environment.txt"
    if environment.exists():
        lines += ["## Environment", "", "```", environment.read_text().rstrip(), "```", ""]
    files = sorted(str(path.relative_to(log_dir)) for path in log_dir.rglob("*") if path.is_file())
    lines += ["## Files", ""] + [f"- `{name}`" for name in files] + [""]

    (log_dir / "summary.md").write_text("\n".join(lines))
    print(f"wrote {log_dir / 'summary.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
