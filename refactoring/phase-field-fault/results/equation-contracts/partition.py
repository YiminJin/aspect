"""Separate the returned direction from the stage map applied to that direction."""
import csv
from pathlib import Path
import re
import sys

import numpy as np

from check import write
from records import Pilot, peak
from transport import differences, publication, sums, verify_leg


def rows(case, name):
    files = sorted(case.glob(f"{name}-*.txt"))
    data = np.vstack([np.loadtxt(f) for f in files])
    # Each shared value is repeated for each adjacent cell. This preserves
    # the physical location of the maximum without comparing global DoF IDs.
    key = data[:, 0]*31+data[:, 1]
    order = np.argsort(key)
    np.testing.assert_array_equal(key[order], np.arange(31*2048))
    return data[order]


def difference(layout, name, a, b, keys):
    diff = abs(a-b)
    i = np.argmax(diff)
    return dict(layout=layout, field=name, maximum=diff[i], cell=int(keys[i, 0]), shape=int(keys[i, 1]),
                serial=a[i], parallel=b[i])


def compare(root, common, gates):
    layout = "common" if common else "independent"
    cases = [Pilot(root/"common" if common else root, n) for n in (1, 2)]
    result, loads = [], []
    for p in cases:
        log = (p.case/"log").read_text()
        assert log.count("Growing Newton work: directions=1 prescribed_solves=1 positive_directions=0 backtracks=0") == 1
        assert len(re.findall("Growing FGMRES iterations", log)) == 1
        publication(p)
        for leg in (1, 2):
            verify_leg(p, leg)
        parts, total = sums(p)
        for rank in range(p.ranks):
            assert any(r["rank"] == rank and abs(r["local"]) > 0 for r in parts)
        loads.append(total)

    one, two = cases
    for name, data in (("load", np.s_[:4]), ("mobility", np.s_[4:])):
        idx = np.array(list(np.ndindex(4, 1) if name == "load" else np.ndindex(4, 4)))
        result.append(difference(layout, name, loads[0][0, data], loads[1][0, data], idx))
    for stage, fields in (("solved", ("start", "residual", "returned")),
                          ("action", ("start", "tangent", "applied")),
                          ("recovered", ("retained", "reassembled"))):
        a, b = [rows(p.case, stage) for p in cases]
        np.testing.assert_array_equal(a[:, :3], b[:, :3])
        if stage == "solved":
            solved = a, b
        elif stage == "action":
            for r, data in enumerate((a, b)):
                np.testing.assert_array_equal(data[:, 5], solved[0 if common else r][:, 5])
        if common:
            for p, data in zip(cases, (a, b)):
                original = rows(root/f"legs{p.ranks}", stage)
                if stage == "solved" or p.ranks == 1:
                    np.testing.assert_array_equal(data, original)
        for k, field in enumerate(fields, 3):
            if stage == "action" and k == 3:
                continue
            if field == "start" or (common and field in ("applied", "retained")):
                np.testing.assert_array_equal(a[:, k], b[:, k])
            for block, suffix in enumerate(("hu", "p_over_G", "phi")):
                mask = a[:, 2] == block
                result.append(difference(layout, field+"_"+suffix, a[mask, k], b[mask, k], a[mask, :2]))
    # These are native fields in the untransported trial, projected DG
    # parent and published endpoint. The stage checker also joins all
    # traction, age, field and nodal exports at their original tolerances.
    tensors = [dict(layout=layout, **r) for r in differences(one, two) if r["leg"] == 2]
    measures = root/"common/measures/2" if common else root/"prod/sharp/measures/moving-r2"
    with (measures/"rank-comparison.csv").open() as stream:
        failed = [(r["records"], r["column"], int(r["violations"]))
                  for r in csv.DictReader(stream) if int(r["violations"])]
    assert failed == ([] if common else [("points-0001-r*.csv", "tauzz", 6), ("points-0001-r*.csv", "tauxy", 30)])
    for p in cases:
        log = p.case/"check.log" if common else root/f"prod/sharp/moving-r{p.ranks}/check.log"
        metrics = (root/f"common/measures/{p.ranks}/legs{p.ranks}-metrics.csv" if common else
                   root/f"prod/sharp/measures/moving-r{p.ranks}/moving-r{p.ranks}-metrics.csv")
        with metrics.open() as stream:
            rows_checked = list(csv.DictReader(stream))
        physical = [r["quantity"] for r in rows_checked if not int(r["passed"])]
        assert physical == ["rigid stage maximum Pa", "recovered maximum Pa",
                            "rigid knot slip term Pa m", "rigid knot Maxwell term Pa m"]
        rank_failures = [f"{file} {key} rank comparison" for file, key, _ in failed] if p.ranks == 2 else []
        assert log.read_text().strip() == "Failed checks: "+", ".join(physical+rank_failures)
        for r in rows_checked:
            if any(word in r["quantity"] for word in ("maximum Pa", "support RMS", "knot")):
                gates.append(dict(layout=layout, ranks=p.ranks, **r))
    print(layout, "rank violations", failed, "rigid q gap", peak(one.trial["rate"]-two.trial["rate"]))
    return result, tensors


if __name__ == "__main__":
    root, out = map(Path, sys.argv[1:])
    gates = []
    direct, first = compare(root, False, gates)
    shared, second = compare(root, True, gates)
    write(out/"gates.csv", gates)
    write(out/"stages.csv", direct+shared)
    write(out/"stresses.csv", first+second)
