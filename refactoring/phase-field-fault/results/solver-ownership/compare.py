"""Compare the physical records of two runs on matching MPI layouts."""

import argparse
import csv
import filecmp
from itertools import zip_longest
from pathlib import Path


def compare(parent, candidate):
    files = {p.relative_to(parent) for p in parent.rglob("*.csv")}
    other = {p.relative_to(candidate) for p in candidate.rglob("*.csv")}
    if not files or files != other:
        raise ValueError(f"Empty or different CSV inventories: {sorted(files ^ other)}")
    if (parent / "check-status").exists():
        if (parent / "check-status").read_bytes() != (candidate / "check-status").read_bytes():
            raise ValueError("Different check outcomes")

    timed = 0
    for name in sorted(files):
        first, second = parent / name, candidate / name
        if filecmp.cmp(first, second, shallow=False):
            continue
        with first.open(newline="") as before, second.open(newline="") as after:
            a, b = csv.reader(before), csv.reader(after)
            columns = next(a)
            if columns != next(b):
                raise ValueError(f"{name}: different columns")
            timing = {"seconds", "serial_seconds"} if name.name == "operator.csv" else set()
            if name.name.endswith("-run.csv"):
                timing = {"wall_s"}
            if not timing.intersection(columns):
                raise ValueError(f"{name}: physical export differs byte for byte")
            for row_number, (left, right) in enumerate(zip_longest(a, b), start=2):
                if left is None or right is None or len(left) != len(columns) or len(right) != len(columns):
                    raise ValueError(f"{name}:{row_number}: different record shape")
                for column, x, y in zip(columns, left, right):
                    if column not in timing and x != y:
                        raise ValueError(f"{name}:{row_number}: {column} {x!r} vs {y!r}")
            timed += 1
    print(f"{len(files)} CSV files, {len(files) - timed} byte-identical, "
          f"{timed} differ only in elapsed time")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    compare(args.parent, args.candidate)
