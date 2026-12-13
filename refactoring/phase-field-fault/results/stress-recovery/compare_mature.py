"""Check the moving, homogeneous and historical mature controls on the same MPI layout."""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd()/"refactoring/phase-field-fault/results/newton-iteration"))
from verify import decisions


def inventory(folder):
    return {path.relative_to(folder) for path in folder.rglob("*.csv")}


def compare(before, after):
    files = inventory(before)
    assert files and files == inventory(after)
    differences = defaultdict(float)
    identical = 0
    for name in sorted(files):
        a, b = before/name, after/name
        if a.read_bytes() == b.read_bytes():
            identical += 1
            continue
        # Only the last layered moving-fault frame differed after reusing
        # the section matrices. Keep all other observations byte exact.
        if not (name.parts[0].startswith("labels-") and name.name.startswith(("material-2-", "section-2-"))):
            raise ValueError(name)
        with a.open() as first, b.open() as second:
            left, right = csv.DictReader(first), csv.DictReader(second)
            assert left.fieldnames == right.fieldnames
            for row, (reference, candidate) in enumerate(zip(left, right, strict=True)):
                for key, original in reference.items():
                    if original != candidate[key]:
                        if key in ("cell", "q", "i", "x", "y", "phi", "station"):
                            raise ValueError(f"{name} row {row} {key}: identity or phase changed")
                        diff = abs(float(candidate[key])-float(original))
                        if not diff <= 256*np.finfo(float).eps*max(1., abs(float(original))):
                            raise ValueError(f"{name} row {row} {key}: {original} vs {candidate[key]}")
                        differences[key] = max(differences[key],diff)
    for log in before.rglob("log"):
        assert decisions(log) == decisions(after/log.relative_to(before)), log
    print(f"{identical}/{len(files)} identical, maximum changes by field", dict(differences))


if __name__ == "__main__":
    compare(*map(Path, sys.argv[1:]))
