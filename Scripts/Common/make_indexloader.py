#!/usr/bin/env python3
"""Write the indexloader.ini that the measurement driver (SkewSearchWorkload) needs next to a
built index.

`ssdserving` builds a SPANN index but does not write an indexloader.ini, and the
benchmark driver refuses an index directory without one. This script derives the file from
the build ini that produced the index plus the head index's own saved config.

Why the head parameters are copied into [BuildHead]:
  SPANN forwards every [BuildHead] key (except isExecute) to the in-memory head BKT index.
  The head index defaults to DistCalcMethod=Cosine, while the keys under [Base] only reach
  the SPANN options. Without DistCalcMethod=L2 in [BuildHead] the head search returns
  negative "-dot" scores and the driver stops with "Malformed valid L2 result".

Usage:
  Scripts/Common/make_indexloader.py <build_ini> [--index-dir DIR] [--output FILE] [--force]
"""

import argparse
import sys
from pathlib import Path


def read_sections(ini_path):
    """Parse an ini file into an ordered list of (section_name, [raw_lines]).

    Lines before the first section header are kept under the empty section name.
    Only full lines starting with ';' are comments in the SPTAG ini format.
    """
    sections = [("", [])]
    for line in ini_path.read_text().splitlines():
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            sections.append((stripped[1:-1], []))
        else:
            sections[-1][1].append(line)
    return sections


def key_of(line):
    """Return the key of a 'key=value' line, or None for comments and blank lines."""
    stripped = line.strip()
    if not stripped or stripped.startswith(";") or "=" not in stripped:
        return None
    return stripped.split("=", 1)[0].strip()


def head_parameters(head_ini_path):
    """Return the (key, value) pairs of the head index's own saved config.

    The head config has an [Index] header (algorithm and value type) followed by the
    algorithm parameters without a section header. Both are returned as plain pairs and the
    caller decides which ones to forward.
    """
    pairs = []
    for line in head_ini_path.read_text().splitlines():
        key = key_of(line)
        if key is not None:
            pairs.append((key, line.split("=", 1)[1].strip()))
    return pairs


def value_type_of(build_ini):
    """Return the vector element type (UInt8, Int8, ...) named by [Base] ValueType of the build ini."""
    for name, lines in read_sections(build_ini):
        if name != "Base":
            continue
        for line in lines:
            if key_of(line) == "ValueType":
                return line.split("=", 1)[1].strip()
    sys.exit("ValueType is not set in [Base] of the build ini")


def build_loader_text(build_ini, head_ini):
    """Assemble the loader ini text.

    Layout: [Index] header (the value type comes from the build ini), then the sections of the
    build ini, where [BuildHead] is extended with the head index parameters that the build ini
    does not set itself.
    """
    out = ["[Index]", "IndexAlgoType=SPANN", f"ValueType={value_type_of(build_ini)}", ""]

    # Parameters that describe the head file layout or its type, not search behaviour.
    skipped_head_keys = {"IndexAlgoType", "ValueType"}

    for name, lines in read_sections(build_ini):
        if name == "":
            # Header comments of the build ini are not needed in the loader file.
            continue
        out.append(f"[{name}]")
        out.extend(lines)

        if name == "BuildHead":
            # Keys already present in the build ini win over the saved head values.
            present = {key_of(line) for line in lines}
            for key, value in head_parameters(head_ini):
                if key in skipped_head_keys or key in present:
                    continue
                out.append(f"{key}={value}")

    return "\n".join(out) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("build_ini", type=Path, help="ssdserving build ini of the index")
    parser.add_argument("--index-dir", type=Path, default=None,
                        help="index directory (default: IndexDirectory of the build ini)")
    parser.add_argument("--output", type=Path, default=None,
                        help="file to write (default: <index-dir>/indexloader.ini)")
    parser.add_argument("--force", action="store_true", help="overwrite an existing file")
    args = parser.parse_args()

    # Resolve the index directory: the command line wins over the build ini.
    index_dir = args.index_dir
    if index_dir is None:
        for name, lines in read_sections(args.build_ini):
            if name != "Base":
                continue
            for line in lines:
                if key_of(line) == "IndexDirectory":
                    index_dir = Path(line.split("=", 1)[1].strip())
    if index_dir is None:
        sys.exit("IndexDirectory is not set in the build ini; pass --index-dir")

    # The head index folder is named by HeadIndexFolder (head_index by default).
    head_folder = "head_index"
    for name, lines in read_sections(args.build_ini):
        for line in lines:
            if name == "Base" and key_of(line) == "HeadIndexFolder":
                head_folder = line.split("=", 1)[1].strip()
    head_ini = index_dir / head_folder / "indexloader.ini"
    if not head_ini.is_file():
        sys.exit(f"head index config not found: {head_ini}")

    # The default target is the file the driver looks for inside the index directory.
    target = args.output if args.output is not None else index_dir / "indexloader.ini"
    if target.exists() and not args.force:
        print(f"{target} already exists (use --force to overwrite)")
        return

    target.write_text(build_loader_text(args.build_ini, head_ini))
    print(f"wrote {target}")


if __name__ == "__main__":
    main()
