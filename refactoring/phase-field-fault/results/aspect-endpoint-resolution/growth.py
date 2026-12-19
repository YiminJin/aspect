"""Independent connected two-trace observations and temporal versus spatial changes."""
from pathlib import Path
import argparse

import numpy as np

from integrate import configuration, full_plane, loading, prior, recover, table, wide
from chart import ell, peak
from sections19 import station, panels, axial
from passage import marks, sides, selected, passages
from report import balances
from window_fields import read_work, Observations, nominal_indices, snapshot


def scan(root, run, independent):
    spec = configuration(run)
    solver = full_plane(spec)
    o = solver.o
    path = root/("ref" if independent else "")/run
    work = read_work(path, not independent)
    cuts = {side: list(panels(o, side)) for side in sides}
    traces, observations, history = [], [], []
    signed, absolute = wide(0), wide(0)
    for j in range(max(work)+1):
        if independent:
            file = path/("start.npz" if j == 0 else f"step{j:04d}.npz")
            mid, end = loading.read(file)
            with np.load(file) as metadata:
                pending = np.flatnonzero(metadata["next_release"])
        else:
            pair = prior.read(path/f"step{j:04d}.bin", o)
            mid, end, pending = pair.mid.state, pair.end.state, pair.pending
            assert min(pair.end.C) > 0 and min(pair.mid.C) > 0
        active = end.theta > 0
        meta = dict(run=run, step=j, us=float(end.time)*1.e6)
        if j:
            delta = work[j]-energy
            energy = work[j]
            defect = delta[0]-delta[1:].sum()
        else:
            start = recover(solver, end)
            energy = np.r_[0, 0, 0, [start[k] for k in prior.storage]]
            defect = wide(0)
        signed += defect
        absolute += abs(defect)

        def sample(x, values):
            return np.interp(x, o.x.x/ell, np.asarray(values, float))

        center = end.d.reshape(o.shape)
        nx, ny = o.nx//2, o.ny//2
        vertex = [center[ny-y, nx-x, 2*y, 2*x] for x in (0, 1) for y in (0, 1)]
        history.append(dict(**meta, **dict(zip(prior.external+prior.storage, energy)),
                            signed=signed, absolute=absolute, defect=defect, mid_V=peak(mid.V),
                            end_V=peak(end.V), stations=active.sum(), center_phase=min(vertex),
                            center_jump=np.ptp(vertex), center_um=sample(0, end.slip)*1.e6,
                            center_age=sample(0, end.theta), center_V=sample(0, end.V),
                            center_Pa=sample(0, end.f)))
        for side in sides:
            front = axial(o, end.d, side, cuts[side])
            traces.append(dict(**meta, side=side, **front, core_um=end.slip[station(o, side, 0.)]*1.e6))
            for x in marks:
                address = station(o, side, x)
                assert side*o.x.x[address-side]/ell < x <= side*o.x.x[address]/ell
                for mode in (0, 1):
                    ids = [address-side, address] if mode else [address]
                    slip, travel, rate, age, f = [sample(side*x, v) if mode else v[address]
                                                  for v in (end.slip, end.travel, end.V, end.theta, end.f)]
                    slip *= 1.e6
                    travel *= 1.e6
                    trace = front["s020"] >= x
                    observations.append(dict(**meta, side=side, x=x, interpolated=mode, station=address,
                                             xi=o.x.x[address]/ell, grant=np.isin(o.x.cell[ids], pending).any(),
                                             capacity=active[ids].any(), full=active[ids].all(),
                                             trace002=front["s002"] >= x, trace020=trace, signed=slip >= .01,
                                             travel=travel >= 1., joint=trace and slip >= .01 and travel >= 1.,
                                             slip_um=slip, travel_um=travel, rate=rate, age=age, resistance=f))
    events = list(passages(observations))
    for row in events:
        if row["event"] != "joint":
            continue
        series = [p for p in observations if all(p[k] == row[k] for k in ("side", "x", "interpolated"))]
        failed = max(i for i, p in enumerate(series) if not p["joint"])
        assert row["lower"] == series[failed]["us"]
        assert row["upper"] == (series[failed+1]["us"] if failed+1 < len(series) else "")
    growth = []
    for side in sides:
        t0, t1 = [selected(traces, t, side) for t in (28, 40)]
        for level in ("002", "020"):
            along = t1["s"+level]-t0["s"+level]
            across = t1["r"+level]-t0["r"+level]
            growth.append(dict(run=run, side=side, level=level, along=along, across=across, excess=along-across))
    out = root/"observations"/(run+("-ref" if independent else ""))
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("history", history), ("traces", traces), ("passage", events),
                       ("growth", growth), ("observations", observations),
                       ("energy", [dict(run=run, **row) for row in balances(history)])):
        prior.save(out/(name+".csv"), rows)
    print(out, max(work), "terminal clock", history[-1]["us"], flush=True)


def cross_schedule(root, archive):
    """All stations at matched physical endpoints of the nominal A windows."""
    paths = dict(A=root/"A", B=archive/"B", D=root/"D")
    obs = Observations()
    index = {k: nominal_indices(v, True) for k, v in paths.items()}
    comparisons, local, overall, quotient = [], [], [], []
    for event, values in ((351, np.arange(37.875, 39.26, .125)), (399, (43.75, 43.875, 44.))):
        grant = prior.read(root/"A"/f"step{event:04d}.bin", obs.o)
        new = np.isin(obs.o.x.cell, grant.pending)
        for us in values:
            t = us*1.e-6
            states = {}
            for k, path in paths.items():
                j = index[k][t]
                state = snapshot(obs, path, j, True)
                states[k] = state
                meta = dict(event=event, run=k, time=t, step=j)
                local.extend(obs.local(state, meta))
                overall.append(obs.overall(state, meta))
            for p, q in (("A", "B"), ("B", "D"), ("A", "D")):
                meta = dict(event=event, time=t, first=p, second=q)
                comparisons.extend(obs.differences(states[p], states[q], new, meta))
                quotient.extend(obs.quotient(states[p], states[q], meta))
    for key, rows in (("changes", comparisons), ("local", local), ("fields", overall),
                      ("quotient", quotient)):
        prior.save(root/"checks"/("schedule-"+key+".csv"), rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("run", choices=["A", "D"])
    parser.add_argument("--independent", action="store_true")
    parser.add_argument("--cross", type=Path)
    args = parser.parse_args()
    if args.cross:
        cross_schedule(args.root, args.cross)
    else:
        scan(args.root, args.run, args.independent)
