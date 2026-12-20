"""Measure the screen on its own trajectory and the effect of carrying corrections."""
import numpy as np

from adaptive_ramp import mismatch, safety
from audit_archive import certified
from fe_stream import read, root
from loading_evidence import store
from local_defects import decomposition
from matched_loading import Interval


def screening(path):
    with np.load(path.folder/f"samples{path.knot:03}.npz") as p:
        x = p["x"]
    for r in path.solves:
        if not r.get("score"):
            continue
        point = path.endpoints[float(r["end"])]
        start = float(r["start"])
        before = int(r["parent"])
        assert before == (path.steps[(path.endpoints[start]-1)//2] if start in path.endpoints else 0)
        trial = x[2*int(r["index"])-1]
        stored = path.x[point]
        delta = mismatch(trial, stored)
        alarm = int(r["g"])+int(r["e"]) > 0
        reason, score = r["reason"], float(r["score"])
        failed = score > safety and reason != "shadow"
        # These halves were computed solely for measurement. A lookback pair
        # paid by the controller remains charged even if it passes.
        halves = [path.solves[int(r[f])-1] for f in ("left", "right")]
        yield dict(run=path.name, knot=path.knot, index=r["index"], time=r["end"], reason=reason,
                   score=score, base=int(r["depth"] == "0"), flagged=int(alarm),
                   halves_changed=int(any(int(p["g"])+int(p["e"]) for p in halves)),
                   failed=int(failed), below_one=int(failed and score <= 1),
                   effect=delta["mixed"], effect_force=delta["force"], effect_rate=delta["speed"],
                   effect_key=delta["mixed_key"], miss=int(reason == "shadow" and score > safety))


def instruments(candidates, refs):
    store("screening", (r for name in candidates for k in range(82, 87)
                        for r in screening(Interval(name, k))))
    store("local", (r for name in candidates for k in range(82, 87)
                    for ref in refs for r in decomposition(name, k, ref)))
    checks, costs = [], []
    for group in ("loading_probes", "defect"):
        for path in sorted((root/group).glob("*/cost*.csv")):
            name = path.parent.name
            k = int(path.stem[4:])
            info = dict(kind=group, knot=k)
            cost, = read(path)
            costs.append(dict(run=name, **info, **cost))
            stage = path.with_name(f"stages{k:03}.csv.gz")
            summary = certified(name, stage)
            assert int(cost["attempts"])*2 == summary["stages"]
            checks.append(dict(**info, **summary))
    store("observations", checks)
    store("observation_cost", costs)
    for tag in ("quiet", "window", "continued"):
        for subject in ("matched", "peaks", "work"):
            label = tag+"_"+subject
            store(label, read(root/f"{label}.csv.gz"))


if __name__ == "__main__":
    instruments(("iAll", "iScreen"), ("iFine", "iShift"))
