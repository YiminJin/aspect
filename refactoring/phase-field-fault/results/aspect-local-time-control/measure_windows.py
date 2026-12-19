"""Independent acceptance record and same-parent temporal comparisons, SI."""
import argparse
from collections import defaultdict

import numpy as np

from cases import independent, root, source, prior, table, loading, partition, fine, ends_us
from integrate import minimum, recover, wide, columns
from window_fields import Observations
from chart import peak
from sections19 import station

methods = {
    "A397": ("1", "2", "4", "8", "16", "decision", "control", "loose", "relaxed"),
    "A349": ("1", "4", "8", "decision", "loose"),
    "D1370": ("1", "2", "decision", "loose"),
    "D1558": ("1", "2", "decision", "loose"),
    "D1306": ("1", "2", "decision", "loose"),
}
records = defaultdict(list)


def folder(case, method):
    if case == "A349" and method in ("4", "8"):
        return source/"windows"/("w351-upstream-"+method)
    if case == "A397" and method in ("2", "4", "8", "16"):
        return source/"windows"/("w399-upstream-"+method)
    return root/"windows"/(case+"-"+method)


def snapshot(path, index):
    return loading.read(path/(f"step{index:04d}.npz" if index else "start.npz"))


def costs(path, meta, count, events, probes):
    timed = table(path/"cost.csv")[-1]
    assert int(timed["step"]) == count and not int(timed["retries"])
    adaptive = (path/"trials.csv").exists()
    pairs = count+events+probes
    values = dict(accepted=count, accepted_pairs=pairs, pairs=pairs, rejected=0, decisions=0, depth=0,
                  corrections=int(timed["corrections"]), wall=float(timed["wall"]), cpu=float(timed["cpu"]),
                  probes=int(timed["probes"]), discarded_wall=0, discarded_pairs=0, discarded_corrections=0)
    if adaptive:
        trials = table(path/"trials.csv")
        tests = table(path/"tests.csv")
        for name, data in (("trials", trials), ("tests", tests)):
            records[name].extend(dict(**meta, **row) for row in data)
        keep = [r for r in trials if int(r["selected"])]
        discard = [r for r in trials if not int(r["selected"])]
        assert sum(int(r["pairs"]) for r in keep) == pairs
        assert sum(int(r["corrections"]) for r in trials) == values["corrections"]
        assert sum(int(r["probes"]) for r in trials) == values["probes"]
        decisions = len({r["decision"] for r in trials})
        values.update(pairs=sum(int(r["pairs"]) for r in trials),
                      discarded_pairs=sum(int(r["pairs"]) for r in discard),
                      discarded_wall=sum(float(r["wall"]) for r in discard),
                      discarded_corrections=sum(int(r["corrections"]) for r in discard),
                      rejected=decisions-len(keep), decisions=decisions,
                      depth=max(int(r["depth"]) for r in trials))
    else:
        assert values["probes"] == probes
    records["cost"].append(dict(**meta, archived=int(source in path.parents), **values))


def ensure_start(path, spec, parent, pending, nominal, method, case):
    start, granted, queue = loading.restore(spec, path/"start.npz")
    assert np.array_equal(granted, pending)
    assert all(np.array_equal(value, getattr(start, key)) for key, value in vars(parent).items())
    assert set(nominal) <= set(queue) and queue[-1] == nominal[-1]
    if method.isdecimal() or method in ("fine", "shift"):
        n = fine[case] if not method.isdecimal() else int(method)
        family = "shifted" if method == "shift" else "whole"
        assert queue == list(partition(parent.time, nominal, family, n, nominal[-1]))
    else:
        assert np.array_equal(queue, np.loadtxt(path/"partition.txt"))
    return queue


def check_event(obs, path, j, start, requested, group, meta):
    o = obs.o
    mid, low = snapshot(path, j)
    high = loading.read(path/f"high{j:04d}.npz")[1]
    mid_margin = minimum(o, mid, recover(obs.solver, mid)["phase"]).min()
    assert mid_margin >= 0
    a, b = [minimum(o, s, recover(obs.solver, s)["phase"]) for s in (low, high)]
    ties = np.flatnonzero((a <= a.min()+1.e-12) & (b <= b.min()+1.e-12))
    assert np.array_equal(ties, [int(r["row"]) for r in group])
    assert 0 < (high.time-low.time)/(requested-start) < 2.e-6
    assert max(float(r["hi"]) for r in group) == high.time
    assert all(float(r["lo"]) == low.time for r in group)
    for i, row in zip(ties, group):
        records["events"].append(dict(**meta, **row, mid_min=mid_margin, recovered_low=a[i], recovered_high=b[i],
                                      relative=(high.time-low.time)/(requested-start)))


def observe(obs, case, method):
    spec, parent, pending, nominal = independent(case)
    path = folder(case, method)
    meta = dict(case=case, method=method)
    queue = ensure_start(path, spec, parent, pending, nominal, method, case)
    old = parent
    o = obs.o
    rows = table(path/"audit.csv")
    events = table(path/"events.csv") if (path/"events.csv").exists() else []
    grouped = defaultdict(list)
    for r in events:
        grouped[int(r["step"])].append(r)
    assert len(rows)//2 == len(queue)+len(grouped) == len(list(path.glob("step*.npz")))
    for key, limit in prior.bounds.items():
        worst = max(rows, key=lambda r: wide(r[key]))
        assert wide(worst[key]) < limit
        records["bounds"].append(dict(**meta, quantity=key, maximum=worst[key], limit=limit, time=worst["time"]))
    assert min(wide(r["min_C"]) for r in rows) > 0 and min(wide(r["wall_margin"]) for r in rows) > 0
    assert all(wide(r["wall"]) == 0 and wide(r["ratio_age"]) <= .43 for r in rows)
    probes = sum(int(g[0]["probes"]) for g in grouped.values())
    costs(path, meta, len(rows)//2, len(grouped), probes)

    stations = {(side, x): station(o, side, x) for side in (-1, 1) for x in (2.25, 2.50, 2.75)}
    initial = recover(obs.solver, parent)
    work = dict.fromkeys((*prior.external, "defect", "absolute"), wide(0))
    indices = {}
    cursor = 0
    for j, r in enumerate(rows[1::2], 1):
        t = float(r["time"])
        assert int(r["step"]) == j and old.time < t <= queue[cursor]
        mid, end = snapshot(path, j)
        assert end.time == t and mid.time == float(rows[2*j-2]["time"])
        assert min(mid.d-old.d) >= 0 and min(end.d-mid.d) >= 0 and max(end.d) < 1
        added = pending[o.x.cell]
        for state in (mid, end):
            assert np.array_equal(state.theta > 0, (old.theta > 0) | added)
            assert np.array_equal(columns(state.d, o)[o.x.cell], state.theta > 0)
            assert np.all(state.birth[added] == old.time)
            assert np.array_equal(state.birth[old.theta > 0], old.birth[old.theta > 0])
        grant = grouped.get(j, [])
        assert bool(grant) == (t < queue[cursor])
        if grant:
            assert not pending.any()
            check_event(obs, path, j, old.time, queue[cursor], grant, meta)
        pending = np.isin(np.arange(o.nx), [int(q["column"]) for q in grant])
        records["partition"].append(dict(**meta, step=j, start=old.time, end=t, requested=queue[cursor],
                                         dt=t-old.time, grant=int(bool(grant)), added=sum(added)))
        cursor += int(not grant)
        for key in work:
            work[key] += abs(wide(r["defect"])) if key == "absolute" else wide(r[key])
        if t in nominal:
            se = obs.endpoint(mid, end, old)
            info = obs.overall(se, dict(**meta, step=j, time=t))
            energy = {key: wide(r[key])-initial[key] for key in prior.storage}
            assert abs(work["defect"]+sum(energy.values())+work["friction"]+work["radiation"]) < 1.e-9
            inventory = {}
            for i in (231, 64, 72, 239):
                live = end.theta[i] > 0
                inventory.update({f"du{i}": end.slip[i]-parent.slip[i], f"travel{i}": end.travel[i]-parent.travel[i],
                                  f"age{i}": end.theta[i] if live else "", f"f{i}": end.f[i] if live else "",
                                  f"V{i}": end.V[i] if live else ""})
            records["history"].append(dict(**info, **energy, **work, **inventory))
            indices[t] = j
            for (side, x), address in stations.items():
                length = info[("left" if side == -1 else "right")+"_s020"]
                for rule in ("fixed", "out"):
                    def value(field):
                        return obs.sample(field, side*x) if rule == "fixed" else field[address]
                    slip, travel = value(end.slip), value(end.travel)
                    passed = length >= x and slip >= 1.e-8 and travel >= 1.e-6
                    records["markers"].append(dict(**meta, time=t, side=side, marker=x, rule=rule,
                                                   slip=slip, travel=travel, passed=int(passed)))
        old = end
    assert cursor == len(queue) and not pending.any() and list(indices) == nominal
    return indices


def read_state(obs, case, method, j):
    path = folder(case, method)
    return obs.endpoint(*snapshot(path, j), snapshot(path, j-1)[1])


def compare(obs, case, indices):
    _, parent, _, nominal = independent(case)
    o = obs.o
    # The off-column entries of the surface operator are precisely the
    # penalty and both consistency fluxes from neighboring strike cells.
    rows = obs.row_column
    neighbor = o.surface.tocoo(copy=True)
    neighbor.data[rows[neighbor.row] == rows[neighbor.col]] = 0
    neighbor = neighbor.tocsr()
    front = ~columns(parent.d, o)[rows] & o.allowed
    for time in nominal:
        ref = read_state(obs, case, "fine", indices["fine"][time])
        for name, index in indices.items():
            if name == "fine":
                continue
            state = read_state(obs, case, name, index[time])
            live = (ref.end.theta > 0) & (state.end.theta > 0)
            sites = live[o.station]
            eligible = front & ~columns(state.d, o)[rows] & ~columns(ref.d, o)[rows]
            assert eligible.any()
            diff = state.end.d-ref.end.d
            faces = (neighbor@diff)/o.mass
            residual = state.row-ref.row
            assert peak((residual+state.mech-ref.mech-faces)[eligible]) < 1.e-12
            mismatch = sum((ref.end.theta > 0) != (state.end.theta > 0))
            changed = state.end_mask != ref.end_mask
            summary = dict(case=case, method=name, time=time, membership=mismatch,
                           masks=sum(changed), mid_masks=sum(state.mid_mask != ref.mid_mask),
                           mask_phase=peak(np.where(changed, diff, 0)),
                           mask_motion=max(peak(np.where(changed, s.end.d-s.mid.d, 0)) for s in (state, ref)))
            for key, dx, keep in (
                    ("phase", diff, o.allowed), ("face", faces, front), ("row", residual, front),
                    ("virgin", residual, eligible), ("spring", state.tau-ref.tau, sites),
                    ("f", state.end.f-ref.end.f, live), ("V", state.end.V-ref.end.V, live),
                    ("slip", state.end.slip-ref.end.slip, live), ("travel", state.end.travel-ref.end.travel, live),
                    ("age", state.end.theta-ref.end.theta, live)):
                k = int(np.argmax(np.where(keep, abs(dx), -1)))
                summary[key] = dx[k]
                summary[key+"_index"] = o.station[k] if key == "spring" else k
            focus = 231 if case in ("A349", "D1370") else 64
            other = live.copy()
            other[[focus, 303-focus]] = False
            for key in ("slip", "f"):
                dx = getattr(state.end, key)-getattr(ref.end, key)
                k = int(np.argmax(np.where(other, abs(dx), -1)))
                summary["other_"+key] = dx[k]
                summary["other_"+key+"_index"] = k
            records["changes"].append(summary)

    # Follow the largest controlled phase difference across the neighboring
    # nominal endpoints. The row and clock come from the completed comparison.
    largest = max((r for r in records["changes"] if r["method"] == "loose"),
                  key=lambda r: abs(r["phase"]))
    i = largest["phase_index"]
    center = nominal.index(largest["time"])
    for time in nominal[max(0, center-1):center+2]:
        for name, index in indices.items():
            s = read_state(obs, case, name, index[time])
            records["phase"].append(dict(case=case, method=name, time=time, row=i,
                                         center=int(time == largest["time"]), phase=s.d[i],
                                         increment=s.d[i]-s.mid.d[i], reaction=s.row[i],
                                         lower=int(s.end_mask[i])))


def collect(case):
    obs = Observations()
    indices = {}
    for method in (*methods[case], "fine", "shift"):
        indices[method] = observe(obs, case, method)
        print(case, method, "checked", flush=True)
    compare(obs, case, indices)
    out = root/"summary"/case
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in records.items():
        prior.save(out/(name+".csv"), rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=ends_us)
    collect(parser.parse_args().case)
