"""Collapse only after auditing every solve. Retain times, trial ancestry and local maxima."""
from itertools import combinations
import sys

import numpy as np

from adaptive_ramp import base, established, here, knots, mismatch, safety, write
from fe_stream import read, root
from audit_archive import certified
from signals import block, fields

data = here/"data"


def store(name, records):
    data.mkdir(exist_ok=True)
    write(data/f"{name}.csv.gz", list(records))


def compact():
    histories = {}
    review = []
    for n in (1, 2, 8, 32):
        with np.load(root/f"tail{n}.npz") as path:
            histories[str(n)] = path["x"][0]
            file = root/f"review/trace{n}.npz"
            if file.exists():
                with np.load(file) as other:
                    assert np.array_equal(path["t"], other["t"])
                    flags = np.unpackbits(path["signs"] ^ other["signs"], axis=2)
                    moving = np.unpackbits(path["signs"][:, 0], axis=1)
                    assert not flags[:, [0, 2]].any() and (flags[:, 1] <= moving).all()
                    differences = abs(path["x"]-other["x"]).max(axis=(0, 2))
                    review.append(dict(pieces=n, flipped=flags.sum(), **dict(zip(fields, differences))))
    if review:
        store("review", review)
    costs = read(root/"control_cost.csv")
    attempts = []
    for name in ("isolated", "delayed"):
        folder = root/name
        trials = read(folder/"trials001.csv.gz")
        cost, = read(folder/"cost001.csv")
        costs.append(dict(run=name, **cost))
        for r in trials:
            attempts.append(dict(run=name, **r))
        accepted = max(int(r["index"]) for r in trials if int(r["accepted"]))
        histories[name] = np.load(folder/"samples001.npz")["x"][2*accepted-1]
    for name in ("compactAligned", "compactShift"):
        histories[name] = np.load(root/f"{name}.npz")["x"][-1]
        costs.extend(read(root/f"{name}_cost.csv"))
    store("control_work", costs)
    store("control_trials", attempts)
    store("control_pairs", (dict(run=a, other=b, **mismatch(histories[a], histories[b]))
                            for a, b in combinations(histories, 2)))
    for file in ("groups.csv", "tail.csv.gz", "retry.csv"):
        store(file.split(".")[0], read(root/file))
    checks = [*sorted(root.glob("*_checks.csv.gz")), root/"isolated/stages001.csv.gz",
              root/"delayed/stages001.csv.gz"]
    store("control_audit", (certified(p.stem if p.parent == root else p.parent.name, p) for p in checks))


def prefixes():
    comparisons, flags, receipts, costs = [], [], [], []
    previous = {}
    for k in range(1, 82):
        parents = []
        for name in ("iStart", "iOffset"):
            path = base/name/f"log{k:03}.csv.gz"
            receipts.append(dict(knot=k, **certified(name, path)))
            a = block(name, k, True)
            parents.append(a)
            assert a.t[-1] == knots[k]
            moves = a.signs[:, 0]
            changes = np.unpackbits(moves ^ np.vstack([previous.get(name, moves[0]), moves[:-1]]), axis=1)
            flags.append(dict(run=name, knot=k, stages=len(changes), count=changes.sum(),
                              flagged=np.any(changes, axis=1).sum(), rows=np.any(changes, axis=0).sum()))
            previous[name] = moves[-1]
            if k == 81:
                costs.append(dict(run=name, **{key:a.rows[-1][key] for key in
                             ("attempts", "factors", "evaluations", "audit", "elapsed", "KiB", "io",
                              "assembly", "factor", "backsolve")}))
        a, b = parents
        comparisons.append(dict(knot=k, time=knots[k], changed=np.unpackbits(a.signs[-1, 0]^b.signs[-1, 0]).sum(),
                                **mismatch(a.x[-1], b.x[-1])))
    store("incoming", comparisons)
    store("prefix_counts", flags)
    store("prefix_audit", receipts)
    store("prefix_cost", costs)


def confirm(trials, x, masks, previous, start, end):
    """Recalculate the paired maxima from all keys and check the chain of retained parents."""
    assert len(x) == len(masks) == 2*len(trials)
    accepted = 0
    for index, r in enumerate(trials, 1):
        parent = int(r["parent"])
        assert int(r["index"]) == index and 0 <= parent < index
        assert float(r["start"]) == (float(trials[parent-1]["end"]) if parent else start)
        assert float(r["start"]) < float(r["end"])
        for i, key in enumerate(("g", "e"), 2*index-2):
            old = (masks[2*parent-1, 0] if parent else previous) if key == "g" else masks[i-1, 0]
            assert int(r[key]) == np.unpackbits(old ^ masks[i, 0]).sum()
        if int(r["accepted"]):
            assert parent == accepted
            accepted = index
        if r.get("score"):
            left, right = int(r["left"]), int(r["right"])
            p, q = trials[left-1], trials[right-1]
            assert int(p["parent"]) == parent and int(q["parent"]) == left
            assert float(p["end"]) == (float(r["start"])+float(r["end"]))/2
            assert q["end"] == r["end"]
            delta = abs(x[2*index-1]-x[2*right-1])
            scale = np.maximum(abs(x[2*index-1, -1]), abs(x[2*right-1, -1]))
            for label, eps in (("mixed", 1.e-4), ("tight", 1.e-5)):
                ratios = delta[-1]/(1.e-8+eps*scale)
                assert float(r[label]) == ratios.max() and int(r[label+"_key"]) == established[ratios.argmax()]
            assert float(r["force"]) == delta[-2].max() and float(r["speed"]) == delta[-1].max()
            assert float(r["score"]) == max(float(r["mixed"]), delta[-2].max()/822.)
            if r["reason"] == "shadow":
                assert int(r["accepted"])
            elif float(r["score"]) > safety:
                assert not any(int(h["accepted"]) for h in (r, p, q))
            elif r["reason"] == "predecessor":
                assert int(r["accepted"])
            else:
                assert int(p["accepted"]) and int(q["accepted"])
    assert accepted and float(trials[accepted-1]["end"]) == end
    return masks[2*accepted-1, 0]


def histories(names):
    trials, costs, audits, stages = [], [], [], []
    for name in names:
        folder = base/name
        for path in sorted(folder.glob("cost*.csv")):
            k = int(path.stem[4:])
            first = folder/f"start{k:03}.npz"
            if first.exists():
                with np.load(first) as p:
                    previous = np.packbits(p["ed"] > p["md"])
            receipts = folder/f"stages{k:03}.csv.gz"
            audits.append(dict(knot=k, **certified(name, receipts)))
            cost, = read(path)
            records = read(folder/f"trials{k:03}.csv.gz")
            assert len(records) == int(cost["solves"])
            with np.load(folder/f"samples{k:03}.npz") as z:
                previous = confirm(records, z["x"], z["masks"], previous, knots[k-1], knots[k])
            costs.append(dict(run=name, knot=k, **cost))
            trials.extend(dict(run=name, knot=k, **r) for r in records)
            for i, r in enumerate(read(receipts)):
                stages.append(dict(run=name, knot=k, index=i//2+1, **{f:r[f] for f in
                               ("time", "dt", "stage", "ratio", "minimum", "max_rate", "dominant",
                                "external", "friction", "radiation", "obstacle", "numerical", "raw")}))
    store("trials", trials)
    store("cost", costs)
    store("audit", audits)
    store("stages", stages)


if __name__ == "__main__":
    if sys.argv[1] == "controls":
        compact()
    elif sys.argv[1] == "prefix":
        prefixes()
    else:
        histories(sys.argv[1:])
