"""What changes the release decision near 43.75 µs? All clocks are SI."""
from pathlib import Path
import sys

import numpy as np

from integrate import prior, loading, columns, recover, table
from window_fields import Observations, native, nominal_indices
from sections19 import axial
from chart import peak, G, magnitude, ell
from slab import density as fracture_density

start = 43.625*1.e-6
target = 43.75*1.e-6


def load(obs, path, is_native, j):
    if is_native:
        return native(path, obs.o, j)
    return loading.read(path/(f"step{j:04d}.npz" if j else "start.npz"))


def proposals(obs, path, native_run, grant):
    """Re-evaluate the discarded unpermitted proposal from its own parent."""
    solver, o = obs.solver, obs.o
    old = load(obs, path, native_run, grant-1)[1]
    if native_run:
        result = prior.read(path/f"rejected{grant:04d}.bin", o)
        end = result.end.state
        assert result.retry > 0
        proposed = float(end.time)
    else:
        proposed = float(next(r["proposed"] for r in table(path/"events.csv") if int(r["step"]) == grant))
    # Only actual rejected durations, never an extrapolation past an entry.
    probe = solver.trial(old, proposed, solver.spec.shear(proposed))
    if native_run:
        assert peak(probe[1].d-end.d) < 1.e-7 and peak(probe[1].f-end.f) < 1.
    else:
        end = probe[1]
    assert np.array_equal(end.theta > 0, old.theta > 0)
    return old, end


def reaction(obs, meta, kind, state, rows):
    o = obs.o
    fields = recover(obs.solver, state)
    d = o.N@state.d
    density = magnitude*(1+3*d)/(1-d)**3*fields["tau"]**2/(2*G)
    load = (o.N.T@(o.w*density))/o.mass
    surface = fields["surface"]/o.mass
    scale = 2*fracture_density*ell**2/o.mass
    penalty, consistency = np.zeros_like(surface), np.zeros_like(surface)
    for jump, mean, weights, coefficient in o.faces:
        penalty += scale*(jump.T@(weights*coefficient*(jump@state.d)))
        consistency -= scale*(jump.T@(weights*(mean@state.d))+mean.T@(weights*(jump@state.d)))
    virgin = ~columns(state.d, o)[obs.row_column] & o.allowed
    assert virgin[rows].all()
    minimum = np.min((fields["phase"]/o.mass)[virgin])
    for i in rows:
        row = fields["phase"][i]/o.mass[i]
        assert abs(surface[i]-load[i]-row) < 1.e-12
        assert row <= minimum+1.e-12
        # The entire column is virgin. Its own volume contribution to
        # the derivative is the AT1 mass. Neighbor coupling is via DG faces.
        assert not d[o.x.cell[o.station] == obs.row_column[i]].any()
        assert abs(1+penalty[i]+consistency[i]-surface[i]) < 1.e-12
        action = o.surface[i:i+1, :].toarray().ravel()/o.mass[i]*state.d
        assert abs(1+sum(action)-surface[i]) < 1.e-12
        k = int(np.argmax(abs(action)))
        yield dict(**meta, kind=kind, time=state.time, row=i, column=obs.row_column[i],
                   mass=o.mass[i], surface=surface[i], faces=surface[i]-1, penalty=penalty[i],
                   consistency=consistency[i], neighbor=k, phase=state.d[k], effect=action[k], mechanical=load[i],
                   residual=row, minimum=minimum)


def branch(obs, path, native_run, label):
    o = obs.o
    indices = nominal_indices(path, native_run)
    if label == "original":
        grant = 399
    elif native_run:
        intervals = table(path.parent/"audit"/label/"intervals.csv")
        grant, = (int(r["step"]) for r in intervals if int(r["grant"]))
    else:
        grant, = {int(r["step"]) for r in table(path/"events.csv")}
    if native_run:
        low = prior.read(path/f"step{grant:04d}.bin", o)
        tied, pending = low.ties, low.pending
    else:
        with np.load(path/f"step{grant:04d}.npz") as data:
            pending = np.flatnonzero(data["next_release"])
        tied = np.array([int(r["row"]) for r in table(path/"events.csv") if int(r["step"]) == grant])
    assert np.array_equal(pending, [7, 28]) and len(tied) == 4
    new = np.isin(o.x.cell, pending)
    release = load(obs, path, native_run, grant)[1].time
    previous, high = proposals(obs, path, native_run, grant)
    meta = dict(solver="ASPECT" if native_run else "independent", branch=label)
    materials, margins = [], list(reaction(obs, meta, "rejected", high, tied))
    assert max(r["minimum"] for r in margins) < 0
    origin = (load(obs, path, native_run, 397)[1] if label == "original" else
              (prior.read(path/"restored.bin", o).end.state if native_run else load(obs, path, False, 0)[1]))
    assert origin.time == start
    for us in (43.75, 43.875, 44.):
        t = us*1.e-6
        j = indices[t]
        mid, end = load(obs, path, native_run, j)
        assert end.time == t and (end.theta[new] > 0).all() == (release < t)
        if t == target and t < release:
            margins.extend(reaction(obs, meta, "accepted", end, tied))
        fields = recover(obs.solver, end)
        col = np.isin(obs.row_column, pending)
        front = [axial(o, end.d, side, obs.trace[side]) for side in (-1, 1)]
        materials.append(dict(**meta, time=t, step=j, release=release, proposed=high.time,
                              proposal_start=previous.time, added=sum(end.theta[new] > 0),
                              stations=sum(end.theta > 0), new_phase=peak(end.d[col]),
                              max_C=peak(o.integral(fields["F"])[new])/G,
                              max_new_slip=peak(end.slip[new]), max_new_travel=peak(end.travel[new]),
                              max_new_f=peak(end.f[new]), max_new_V=peak(end.V[new]),
                              f64=end.f[64], v64=end.V[64], u64=end.slip[64], age64=end.theta[64],
                              s020_left=front[0]["s020"], s020_right=front[1]["s020"],
                              s002_left=front[0]["s002"], s002_right=front[1]["s002"],
                              fixed_um=obs.sample(end.slip, 2.5)*1.e6))
    return materials, margins


def compare(root):
    obs = Observations()
    decisions, reactions = [], []
    for native_run, source in ((False, root/"windows"), (True, root)):
        original = (root if native_run else root/"ref")/"A"
        for name in ["original"]+sorted(path.name for path in source.glob("w399-*-*")
                                        if path.name.split("-")[1] in ("upstream", "incoming", "uniform")):
            path = original if name == "original" else source/name
            if native_run and name != "original" and not (root/"audit"/name/"intervals.csv").exists():
                continue
            rows, margins = branch(obs, path, native_run, name)
            decisions.extend(rows)
            reactions.extend(margins)
            print(rows[0]["solver"], name, "low", float(rows[0]["release"])*1.e6,
                  "new stations", rows[0]["added"], flush=True)
    prior.save(root/"checks/decisions.csv", decisions)
    prior.save(root/"checks/reactions.csv", reactions)


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
