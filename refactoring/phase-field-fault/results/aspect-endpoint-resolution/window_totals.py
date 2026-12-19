"""Validate the actual local partitions and compare integrals from common parents."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

from integrate import configuration, loading, minimum, prior, recover, table, wide
from windows import offset, last_us
from window_fields import Observations, read_work


def snapshot(folder, step):
    return folder/(f"step{step:04d}.npz" if step else "start.npz")


def initial_queue(path):
    with np.load(path/"start.npz") as initial:
        times = initial["queue"]
    stored = path/"partition.txt"
    assert stored.exists()
    if not stored.stat().st_size:
        # The original wrapper passed a mutable list to advance(). The
        # start record contains the full pristine queue, before any pop.
        stored.rename(path/"empty-export.txt")
        np.savetxt(stored, times, fmt="%.17g")
    assert np.array_equal(times, np.loadtxt(stored, ndmin=1))
    return times


def verify_start(path, ref, file, requested):
    parent, pending, queue = loading.restore(configuration("A"), ref/file)
    with np.load(path/"start.npz") as data:
        for key, values in vars(parent).items():
            assert np.array_equal(values, data["e"+key])
        assert np.array_equal(pending, data["next_release"])
    assert set(t for t in queue if t <= requested[-1]).issubset(requested)
    return parent, pending


def review(root):
    windows = root/"windows"
    ref = root/"ref/A"
    full = read_work(ref, False)
    baseline = table(ref/"audit.csv")[1::2]
    obs = Observations()
    spec = configuration("A")
    costs, partitions, events, totals = [], [], [], []
    for path in sorted(windows.glob("w*-*-*")):
        prefix, family, level = path.name.split("-")
        event, n = int(prefix[1:]), int(level)
        parent = event-offset[family]
        common = event-2
        requested = initial_queue(path)
        first, release = verify_start(path, ref, snapshot(ref, parent).name, requested)
        origin = loading.read(snapshot(ref, common))[1]
        stop = last_us[event]*1.e-6
        base = full[parent][:3]-full[common][:3]
        previous = first.time
        defect = sum(wide(baseline[k]["defect"]) for k in range(common, parent))
        absolute = sum(abs(wide(baseline[k]["defect"])) for k in range(common, parent))
        meta = dict(event=event, family=family, n=n)
        rows = table(path/"audit.csv")
        accepted = rows[1::2]
        entries = table(path/"events.csv") if (path/"events.csv").exists() else []
        retries = table(path/"retries.csv") if (path/"retries.csv").exists() else []
        assert len(rows) == 2*len(list(path.glob("step*.npz")))
        assert len(accepted) == len(requested)+len(set(r["step"] for r in entries))+len(retries)
        for r in rows:
            assert all(wide(r[k]) < limit for k, limit in prior.bounds.items())
            assert wide(r["min_C"]) > 0 and wide(r["wall"]) == 0
        total = read_work(path, False)
        cursor = 0
        for j, r in enumerate(accepted, 1):
            t = float(r["time"])
            assert previous < t <= requested[cursor]
            assert abs(t-previous-float(r["dt"])) < 1.e-18
            entered = [q for q in entries if int(q["step"]) == j]
            if entered:
                assert not release.any()
                assert 0 <= min(wide(q["low"]) for q in entered) < 2.e-9
                assert min(wide(q["high"]) for q in entered) < 0
                assert all(0 < (float(q["hi"])-t)/(float(q["proposed"])-previous) < 2.e-6 for q in entered)
                # Rebuild both witnesses before taking the tie intersection.
                low = loading.read(snapshot(path, j))[1]
                high = loading.read(path/f"high{j:04d}.npz")[1]
                values = [minimum(obs.o, state, recover(obs.solver, state)["phase"]) for state in (low, high)]
                a, b = values
                tied = np.flatnonzero((a <= a.min()+1.e-12) & (b <= b.min()+1.e-12))
                assert np.array_equal(tied, [int(q["row"]) for q in entered])
                for i, row in zip(tied, entered):
                    events.append(dict(**meta, **row, recovered_low=a[i], recovered_high=b[i],
                                       relative=(high.time-low.time)/(requested[cursor]-previous)))
            # Check one-time use and no grant-time history change independently
            # of the recorded control flags for the window.
            if entered or release.any():
                old = loading.read(snapshot(path, j-1))[1]
                mid, end = loading.read(snapshot(path, j))
                new = np.isin(obs.o.x.cell, np.flatnonzero(release))
                for s in (mid, end):
                    assert np.array_equal((s.theta > 0) & (old.theta == 0), new)
                    assert np.all(s.birth[new] == old.time)
            reached = t == requested[cursor]
            partitions.append(dict(**meta, step=j, end=t, dt=r["dt"], proposed=requested[cursor],
                                   grant=int(bool(entered)), added=int(release.sum()),
                                   cut=int(not reached and not entered)))
            cursor += int(reached)
            release = np.isin(np.arange(obs.o.nx), [int(q["column"]) for q in entered])
            previous = t
            defect += wide(r["defect"])
            absolute += abs(wide(r["defect"]))
            if t in spec.targets() and t >= (38. if event == 351 else 43.875)*1.e-6:
                end = loading.read(snapshot(path, j))[1]
                elapsed = end.time-origin.time
                changes = np.r_[base+total[j][:3], total[j][3:]-full[common][3:]]
                assert abs(defect-(changes[0]-changes[1:].sum())) < 1.e-9
                delta = dict(zip(prior.external+prior.storage, changes))
                for key, address in obs.focus.items():
                    sample = lambda values: obs.sample(values, address)
                    slip = sample(end.slip-origin.slip)
                    distance = sample(end.travel-origin.travel)
                    # An age difference is defined only for continuing clocks.
                    age = sample(end.theta-origin.theta) if sample(origin.theta) > 0 else ""
                    totals.append(dict(**meta, point=key, start=origin.time, end=t, seconds=elapsed,
                                       slip=slip, travel=distance, rate=slip/elapsed,
                                       absolute_rate=distance/elapsed, age=age, **delta,
                                       signed=defect, absolute=absolute))
        assert cursor == len(requested) and not release.any() and stop in requested
        cost = table(path/"cost.csv")[-1]
        costs.append(dict(**meta, parent=parent, start=first.time, targets=len(requested),
                          grants=len(set(r["step"] for r in entries)),
                          sha256=sha256(snapshot(ref, parent).read_bytes()).hexdigest(),
                          **{k: cost[k] for k in cost if k != "entries"}))
        print(path.name, len(requested), len(accepted), len(retries), flush=True)
    for key, rows in (("partitions", partitions), ("events", events), ("totals", totals), ("cost", costs)):
        prior.save(root/"checks"/("independent-"+key+".csv"), rows)


if __name__ == "__main__":
    review(Path(sys.argv[1]))
