"""Read immutable ramp states. All interpolated-clock requests use new coupled FE solves."""
import sys
from types import SimpleNamespace

import numpy as np

from adaptive_ramp import ActivationPlane, Integrator, base, knots, restored, write
from fe_stream import read, root, wide, work
from signals import ceiling, ledger, mismatch, numbers


class Interval:
    """One original interval. Trial indices are local, one-based, with zero for the parent."""

    def __init__(self, name, knot):
        self.name = name
        self.knot = knot
        self.folder = base/name
        label = f"{knot:03}"
        self.solves = read(self.folder/f"trials{label}.csv.gz")
        receipts = numbers(self.folder/f"stages{label}.csv.gz")
        self.steps = [int(r["index"]) for r in self.solves if int(r["accepted"])]
        stages = np.array([i for j in self.steps for i in (2*j-2, 2*j-1)])
        self.rows = [receipts[i] for i in stages]
        with np.load(self.folder/f"samples{label}.npz") as z:
            self.x = z["x"][stages]
            self.motion = z["masks"][stages, 0]
        self.t = np.array([r["time"] for r in self.rows])
        self.work = ledger(self.rows, np.zeros(len(work), wide))
        self.endpoints = dict(zip(self.t[1::2], range(1, len(self.t), 2)))
        assert self.t[-1] == knots[knot] and np.all(np.diff(self.t) > 0)
        for before, j in zip([0, *self.steps], self.steps):
            assert int(self.solves[j-1]["parent"]) == before

    def state(self, j):
        if j == 0:
            first = self.folder/f"start{self.knot:03}.npz"
            return first if first.exists() else self.folder/f"k{self.knot-1:03}.npz"
        return self.folder/f"state{self.knot:03}_{self.steps[j-1]}.npz"

    def sample(self, i):
        return SimpleNamespace(x=self.x[i], time=self.t[i], mask=self.motion[i],
                               work=self.work[i], probe=0)


def probes(plane, name, candidates, knot):
    """Share one reference observation across requests, without advancing the reference."""
    history = Interval(name, knot)
    requests = {t for run in candidates for t in Interval(run, knot).t}
    times = sorted(requests-history.endpoints.keys())
    folder = root/"loading_probes"/name
    folder.mkdir(parents=True, exist_ok=True)
    label = f"{knot:03}"
    if (folder/f"cost{label}.csv").exists():
        assert times == [float(r["end"]) for r in read(folder/f"trials{label}.csv.gz")]
        return
    test = Integrator(plane)
    prior = None
    for t in times:
        # Re-solve a near-coincident endpoint from the preceding distinct step.
        # A 1-ulp interval may have no internal clock at all.
        j = np.searchsorted(history.t[1::2], t-4*np.spacing(t))
        if j != prior:
            parent = test.initial(restored(history.state(j), plane))
            assert parent.time == (history.t[2*j-1] if j else knots[knot-1])
            prior = j
        point = test.solve(parent, t, "probe")
        point.row["before"] = j
    assert times
    test.store(folder, label)
    write(folder/f"cost{label}.csv", [test.meter.cost()])
    print(name, knot, len(requests), len(times), test.meter.cost()["elapsed"], flush=True)


def observations(ref):
    samples = {t:ref.sample(i) for t, i in ref.endpoints.items()}
    folder = root/"loading_probes"/ref.name
    label = f"{ref.knot:03}"
    trials = read(folder/f"trials{label}.csv.gz")
    rows = numbers(folder/f"stages{label}.csv.gz")
    with np.load(folder/f"samples{label}.npz") as z:
        signals, masks = z["x"], z["masks"]
    for i, r in enumerate(trials):
        k = 2*i+1
        t = float(r["end"])
        j = int(r["before"])
        assert rows[k]["time"] == t and t not in samples
        total = np.array([rows[k][field] for field in work], wide)
        if j:
            total += ref.work[2*j-1]
        samples[t] = SimpleNamespace(time=t, x=signals[k], mask=masks[k, 0], work=total, probe=1)
    return samples


def compare(name, other, a, b, **info):
    assert a.time == b.time
    c1, c2 = (ceiling(np.max(abs(y.x[-1]))) for y in (a, b))
    return dict(run=name, other=other, time=a.time, left_probe=a.probe, probe=b.probe,
                changed=np.unpackbits(a.mask ^ b.mask).sum(), ceiling_change=abs(c1/c2-1),
                **info, **mismatch(a.x, b.x), **dict(zip(work, a.work-b.work)))


def totals(a):
    return dict(run=a.name, knot=a.knot, steps=len(a.steps), end=a.t[-1],
                **dict(zip(work, a.work[-1])), **{k:a.rows[-1][k] for k in
                ("signed", "distance", "local", "spring", "fracture", "bulk", "max_rate")})


def scores(candidates, refs, first, last, tag):
    samples, peaks, summaries = [], [], []
    for k in range(first, last+1):
        a, b = [Interval(run, k) for run in refs]
        u, v = observations(a), observations(b)
        summaries.extend([totals(a), totals(b)])
        requested = set()
        for name in candidates:
            path = Interval(name, k)
            summaries.append(totals(path))
            for i, t in enumerate(path.t):
                step = path.steps[i//2]
                requested.add(t)
                for p, obs in ((a, u), (b, v)):
                    samples.append(compare(name, p.name, path.sample(i), obs[t], knot=k,
                                           stage=i%2, index=step))
            for p in (a, b):
                peaks.append(dict(run=name, other=p.name, knot=k,
                                  **mismatch(abs(path.x).max(axis=0), abs(p.x).max(axis=0))))
        for t in sorted(requested):
            samples.append(compare(a.name, b.name, u[t], v[t], knot=k))
    for suffix, values in (("matched", samples), ("peaks", peaks), ("work", summaries)):
        write(root/f"{tag}_{suffix}.csv.gz", values)
    for run in [*candidates, refs[0]]:
        group = [r for r in samples if r["run"] == run]
        worst = max(group, key=lambda r:r["mixed"])
        print(run, len(group), worst["time"], worst["mixed_key"],
              *(max(r[f] for r in group) for f in ("mixed", "force", "speed", "tight")))


if __name__ == "__main__":
    action, name, first, last, *cases = sys.argv[1:]
    if action == "probes":
        plane = ActivationPlane()
        for k in range(int(first), int(last)+1):
            probes(plane, name, cases, k)
    elif action == "scores":
        scores(cases[2:], cases[:2], int(first), int(last), name)
    else:
        raise ValueError(action)
