#!/usr/bin/env python3
"""Summarize search-only runs of Common/run_benchmark.sh (one line per run).

Usage: summarize_runs.py <result dir> [<result dir> ...]
  Each result dir holds one sub-directory per run with the driver outputs (summary.json,
  diagnostics-window-{start,end}-gpu.txt, library.log), either directly or in a driver/
  sub-directory (the run log directories of Scripts/Logs), e.g. summarize_runs.py Scripts/Logs.

Prints one line per run: window QPS, recall@10, hit rate (hits over all lookups in the window),
and the correctness counters the design requires to be zero. Hit rate = window end minus window
start of fast_hits + repair_hits, divided by the same delta plus demand_misses. Current runs
have no repair: their diagnostics do not print repair_hits or repair_failed, and a missing key
counts as zero.
The line ends with invariant_violations=<n>: how many of the must-be-zero counters below are not
zero at the window end (whole-run values), followed by their names when n > 0.
"""
import json
import pathlib
import re
import sys

COUNTER = re.compile(r"\b([A-Za-z_0-9]+)=([0-9]+)\b")

# Run-validity check: failure and overflow counters that must stay zero in a valid run. The list is
# the set of must-be-zero counters that were zero in the search-only reference runs (z0.3 and
# z0.9), so a non-zero value points at a failed component or an overflow, not at normal traffic.
INVARIANT_KEYS = [
    "failed",
    "candidateHandoffFailed",
    "repair_failed",  # printed by older runs only
    "batch_route_failures",
    "cpu_pipeline_failed",
    "residency_extent_conflicts",
    "demand_push_candidate_invalid",
    "metadataDeltaFallbacks",
    "residentPostingTableConflicts",
    "pqGpuSelectOverflow",
    "pqMissOverflow",
    "lookupEmpty",
    "lookupDescriptorMiss",
    "residencyBackendFailed",
    "metadataUploadFailed",
    "storage_failed_alloc_calls",
    "storage_lost_blocks",
]
# Counters that look like failures but are not in the check, because valid runs drive them:
#   - a posting arena placement failure aborts the publication and is answered by evicting
#     rows: transaction_aborts, segmentUploadFailed, demand_push_failed,
#     demand_push_candidate_failed;
#   - cold_read_gpu_mismatch_whole, record_coverage_rejected, demand_preparation_failed,
#     audit_reports_dropped, auditReportInvalidInput, quarantine_rows, pqGpuSelectUnknownHeads,
#     demand_push_batch_rejected and residencyInvalidInput: kept out of the check until
#     search-only runs show them at zero. (The audit report keys and
#     quarantine_rows are printed by older runs only.)

# Former diagnostic key names (posting segment, slot, PQ row selection and Control terms),
# former name -> current name. Diagnostics written before a rename use the former names;
# counters() reads them under the current names so runs from both sides of the rename can be
# compared. Only this script maps them; the library prints the current names only.
FORMER_KEYS = {
    "resident_payload_bytes": "resident_segment_bytes",
    "gpu_arena_bytes": "gpu_posting_arena_bytes",
    "demand_push_packed_bytes": "demand_push_segment_bytes",
    "payloadUploadAttempts": "segmentUploadAttempts",
    "payloadUploadCompleted": "segmentUploadCompleted",
    "payloadUploadFailed": "segmentUploadFailed",
    "payloadBytesCompleted": "segmentBytesCompleted",
    "payloadReusedChunks": "reusedSegments",
    "payloadReusedBytes": "reusedSegmentBytes",
    "arenaReleasedLeases": "postingArenaReleasedLeases",
    "arenaReleasedAlignedBytes": "postingArenaReleasedAlignedBytes",
    "arenaAllocatedLeases": "postingArenaAllocatedLeases",
    "arenaAllocatedAlignedBytes": "postingArenaAllocatedAlignedBytes",
    "arenaNoContiguousRange": "postingArenaNoContiguousRange",
    "arenaLeaseSlotsExhausted": "postingArenaLeasesExhausted",
    "arenaLargestFreeAtFailureBytes": "postingArenaLargestFreeAtFailureBytes",
    "learningPayloadBytes": "learningSegmentBytes",
    "learningPayloadPeak": "learningSegmentPeak",
    "livePayloadBytes": "liveSegmentBytes",
    "pendingPayloadBytes": "pendingSegmentBytes",
    # Slot terms.
    "postingArenaLeaseSlotsExhausted": "postingArenaLeasesExhausted",
    "activeGpuGroups": "activeGpuSlots",
    "residentPostingTableSlots": "residentPostingTableBuckets",
    # Slot terms (refill_free_cache_row_waits itself is printed by older runs only).
    "refill_free_slot_waits": "refill_free_cache_row_waits",
    "refillFreeSlotWaits": "refillFreeCacheRowWaits",
    # PQ row selection terms (cold share, row budget). The removed keys
    # cold_read_unlisted_postings and pq_device_state_postings have no current name.
    "cold_read_effective_rows": "cold_read_row_budget",
    "cold_read_rows_bins": "cold_read_row_budget_bins",
    "cold_read_uncovered_bins": "cold_read_cold_share_bins",
    # Control names (the audit feedback is an audit report, a publication of the Control worker
    # is a GPU transaction). Some removed Control keys have no current name. The audit report
    # keys and stale_report_rows are printed by older runs only.
    "feedback_duplicate": "audit_report_duplicates",
    "route_feedback_consumed": "audit_reports_consumed",
    "feedback_dropped": "audit_reports_dropped",
    "stale_feedback": "stale_report_rows",
    "stale_content_feedback": "stale_content_report_rows",
    "unionUnsafeFeedback": "unionUnsafeReports",
    "feedbackInvalidInput": "auditReportInvalidInput",
    "publication_aborts": "transaction_aborts",
    "publication_kind_0_starts": "transaction_kind_0_starts",
    "publication_kind_0_commits": "transaction_kind_0_commits",
    "publication_kind_2_starts": "transaction_kind_2_starts",
    "publication_kind_2_commits": "transaction_kind_2_commits",
    "publication_kind_3_starts": "transaction_kind_3_starts",
    "publication_kind_3_commits": "transaction_kind_3_commits",
}


def counters(path):
    """First value of every integer key=value pair of a diagnostics file (current key names)."""
    values = {}
    if path.exists():
        for key, value in COUNTER.findall(path.read_text(encoding="utf-8", errors="replace")):
            # A former key (diagnostics written before a rename) is stored under its current name.
            values.setdefault(FORMER_KEYS.get(key, key), int(value))
    return values


def driver_dir(run):
    """The directory that holds the driver outputs of a run, or None when there is none."""
    for candidate in (run, run / "driver"):
        if (candidate / "summary.json").exists():
            return candidate
    return None


def summarize(run, data=None):
    # `data` is the directory with the driver outputs (the run itself or its driver/ directory).
    data = data if data is not None else run
    summary = json.loads((data / "summary.json").read_text())
    start = counters(data / "diagnostics-window-start-gpu.txt")
    end = counters(data / "diagnostics-window-end-gpu.txt")

    def delta(key):
        return end.get(key, 0) - start.get(key, 0)

    hits = delta("fast_hits") + delta("repair_hits")
    lookups = hits + delta("demand_misses")
    # Must-be-zero counters that are not zero at the window end (a key the run does not print,
    # e.g. a component that is off, is not checked).
    violations = [key for key in INVARIANT_KEYS if end.get(key, 0) != 0]
    return {
        "run": run.name,
        "qps": summary.get("window_search_qps"),
        "recall10": summary.get("window_recall_10"),
        "hit": hits / lookups if lookups else float("nan"),
        "lookup_capacity_miss": end.get("lookupCapacityMiss"),
        "device_route_fallback": end.get("device_route_fallback"),
        "invariant_violations": violations,
    }


def main():
    for directory in sys.argv[1:]:
        for run in sorted(pathlib.Path(directory).iterdir()):
            data = driver_dir(run) if run.is_dir() else None
            if data is None:
                continue
            row = summarize(run, data)
            # Names of the violated invariants follow the count only when there are any.
            violations = row["invariant_violations"]
            violated = f" invariant_keys={','.join(violations)}" if violations else ""
            print(
                f"{row['run']:48s} qps={row['qps']:9.1f} recall10={row['recall10']:.5f} hit={row['hit']:.4f} "
                f"capacity_miss={row['lookup_capacity_miss']} "
                f"route_fallback={row['device_route_fallback']} "
                f"invariant_violations={len(violations)}{violated}"
            )


if __name__ == "__main__":
    main()
