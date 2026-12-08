#!/usr/bin/env python3
"""Manifest of a search index working copy: write it once, then check it around every run.

The measurement driver opens the FILEIO posting file read-write (the upstream FileIO opens it with
O_RDWR), so it cannot run on the read-only original index. Common/run_benchmark.sh therefore
keeps one working copy per index and reuses it for every run instead of copying 134 GB each time.
A search-only run must not change the contents of that copy. This helper records the copy's files
once and compares the copy with that record before and after every run, so a run that changes the
index is caught at once.

What is recorded per file (relative path, size in bytes, fingerprint):
  * files up to HASH_LIMIT_BYTES: the sha256 of the contents. A measured run rewrites some small
    index files (ssdmapping, ssdmapping_postings_blockpool) with identical bytes when the index
    closes, which changes their modification time but not their contents; a content hash accepts
    such a rewrite and still catches any real change.
  * larger files (the 128 GiB posting file): the modification time in nanoseconds, because hashing
    them around every run would cost minutes. The posting file is not rewritten by a search run.

Usage:
    index_work_copy.py write <copy dir> <manifest file>
    index_work_copy.py check <copy dir> <manifest file>

Exit status: 0 = written / copy unchanged, 1 = the copy differs from the manifest (the differences
are printed), 2 = usage error or a missing directory / manifest.
"""

import hashlib
import os
import sys
from pathlib import Path

HEADER = "# relative path\tsize bytes\tfingerprint (sha256:<hex> or mtime_ns:<ns>)"

# Files up to this size are fingerprinted by content; larger ones by modification time.
HASH_LIMIT_BYTES = 8 << 30

# Read size for hashing (16 MiB keeps the number of read calls small for the GB-sized files).
HASH_CHUNK_BYTES = 16 << 20


def fingerprint(file_path: Path, size: int, mtime_ns: int) -> str:
    """Content hash for small files, modification time for the large posting file."""
    if size > HASH_LIMIT_BYTES:
        return f"mtime_ns:{mtime_ns}"
    digest = hashlib.sha256()
    with open(file_path, "rb") as handle:
        for chunk in iter(lambda: handle.read(HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def snapshot(copy_dir: Path) -> list:
    """Sorted (relative path, size, fingerprint) of every regular file below the copy."""
    entries = []
    for current, _dirs, names in os.walk(copy_dir):
        for name in names:
            file_path = Path(current) / name
            info = file_path.lstat()
            entries.append((
                str(file_path.relative_to(copy_dir)),
                info.st_size,
                fingerprint(file_path, info.st_size, info.st_mtime_ns),
            ))
    return sorted(entries)


def format_entries(entries: list) -> str:
    """Manifest text: a header line, then one tab-separated line per file."""
    lines = [HEADER] + [f"{name}\t{size}\t{mark}" for name, size, mark in entries]
    return "\n".join(lines) + "\n"


def read_manifest(manifest: Path) -> list:
    """Entries of a manifest written by format_entries (the header line is skipped)."""
    entries = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        name, size, mark = line.split("\t")
        entries.append((name, int(size), mark))
    return entries


def describe_differences(expected: list, actual: list, shown: int = 10) -> list:
    """Human-readable differences: missing, added and changed files (at most `shown` lines)."""
    expected_by_name = {name: (size, mark) for name, size, mark in expected}
    actual_by_name = {name: (size, mark) for name, size, mark in actual}
    messages = []

    for name in sorted(expected_by_name.keys() - actual_by_name.keys()):
        messages.append(f"missing  {name}")
    for name in sorted(actual_by_name.keys() - expected_by_name.keys()):
        messages.append(f"added    {name}")
    for name in sorted(expected_by_name.keys() & actual_by_name.keys()):
        if expected_by_name[name] != actual_by_name[name]:
            old_size, old_mark = expected_by_name[name]
            new_size, new_mark = actual_by_name[name]
            messages.append(
                f"changed  {name}: size {old_size} -> {new_size}, {old_mark} -> {new_mark}"
            )

    if len(messages) > shown:
        messages = messages[:shown] + [f"... and {len(messages) - shown} more"]
    return messages


def main() -> int:
    if len(sys.argv) != 4 or sys.argv[1] not in ("write", "check"):
        print(__doc__, file=sys.stderr)
        return 2
    action, copy_dir, manifest = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    if not copy_dir.is_dir():
        print(f"index working copy {copy_dir} does not exist", file=sys.stderr)
        return 2

    if action == "write":
        # Written through a temporary name so that a half-written manifest never exists.
        temporary = manifest.with_name(manifest.name + ".tmp")
        temporary.write_text(format_entries(snapshot(copy_dir)), encoding="utf-8")
        temporary.replace(manifest)
        return 0

    # check: the current files must equal the recorded ones exactly.
    if not manifest.is_file():
        print(f"manifest {manifest} of the working copy {copy_dir} is missing", file=sys.stderr)
        return 2
    differences = describe_differences(read_manifest(manifest), snapshot(copy_dir))
    if differences:
        print(f"index working copy {copy_dir} differs from {manifest}:", file=sys.stderr)
        for message in differences:
            print(f"  {message}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
