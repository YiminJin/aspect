"""Fresh histories per mesh, panel rule and clock. One process per mesh."""
from model import Square, here, ref, inverse, peak, c, F
import csv
from pathlib import Path
import resource
import sys
import time
import numpy as np

D = ref.D
probes = np.arange(-74, 75)*.005
selected = (np.abs(np.arange(-74, 75))[:, None] == [0, 5, 10, 20, 40, 60, 73]).any(axis=1)


def serial():
    with (here.parent/"stationary-cut-integration/data/attempts.csv").open() as f:
        return np.array([float(a["end"]) for a in csv.DictReader(f)
                         if a["case"] == "serial" and int(a["veto"]) == 0])


def initial_probe():
    zeros = np.zeros_like(probes)
    return ref.State(0., zeros, ref.r.incoming(probes+.5), zeros, zeros, zeros, None)


def run(m, times, key, data):
    start = time.monotonic()
    p, probe = m.initial(), initial_probe()
    ds = m.ds
    positive, negative, friction = np.zeros((3, len(ds)))
    residual = 0.
    instant = sampled = (0., 0., 0.)
    trace = []
    previous_work = 0.
    previous_slip = np.zeros_like(ds)
    for t in times:
        trial = m.advance(p, t)
        passive = m.passive(probe, p, trial)
        residual = max(residual, trial.residual, passive.residual)
        dt = t-p.t
        delta = dt*trial.v
        positive += delta.clip(min=0)
        negative += delta.clip(max=0)
        friction += delta*trial.f
        p, probe = trial.end, passive.end
        v = inverse(p.traction, p.theta)[0]
        if peak(v) > instant[0]:
            instant = peak(v), t/D, m.s[np.argmax(abs(v))]
        if peak(trial.v) > sampled[0]:
            sampled = peak(trial.v), (t-dt/2)/D, m.s[np.argmax(abs(trial.v))]
        trace.append([t, p.work, peak(p.slip), p.theta.min(), peak(v), peak(trial.v),
                      *probe.slip[selected], *probe.theta[selected], *inverse(probe.traction, probe.theta)[0][selected]])
        if t in ref.knots:
            data["phases"].append(dict(**key, end_D=t/D, work=p.work-previous_work,
                                       slip_um=peak(p.slip-previous_slip), min_age_s=p.theta.min(),
                                       speed_um_s=peak(v)))
            previous_work, previous_slip = p.work, p.slip
    assert t == 13*D and residual < 1.e-11
    assert abs(ds@friction-p.work) < 1.e-11
    for s, slip, age, work in zip(probes, probe.slip, probe.theta, probe.work):
        data["probes"].append(dict(**key, s=s, slip_um=slip, age_s=age, density_J_m2=work))
    row = dict(**key, cuts=len(ds), samples=len(m.dr), steps=len(times), work=p.work,
               max_slip_um=peak(p.slip), min_age_s=p.theta.min(), forward_um_m=ds@positive,
               reverse_um_m=ds@negative, left_J_m=ds[m.s < 0]@friction[m.s < 0],
               right_J_m=ds[m.s > 0]@friction[m.s > 0], left_um_m=ds[m.s < 0]@p.slip[m.s < 0],
               right_um_m=ds[m.s > 0]@p.slip[m.s > 0], peak_um_s=instant[0], peak_D=instant[1],
               peak_s=instant[2], midpoint_um_s=sampled[0], midpoint_D=sampled[1],
               midpoint_s=sampled[2], residual_um=residual, solve_s=time.monotonic()-start)
    data["runs"].append(row)
    print(key, p.work, peak(p.slip), instant, row["solve_s"], flush=True)
    return np.array(trace)


def elastic(m, key, data):
    # First ramp segment, at 4D, suppress slip for the elastic diagnostic.
    # K already excludes F gamma^2. Adding the line reaction once gives
    # the response with zero section slip and permits local redistribution.
    force = m.elastic*ref.beta(4*D)
    displacement = m.factor.solve(ref.beta(4*D)*m.l-m.column@force)
    driving = m.Bp@displacement
    assert peak(m.B@displacement-c*force) < 1.e-9
    for s, value in zip(probes, driving):
        data["loading"].append(dict(**key, s=s, driving_um=value, reaction_MPa=value/c))
    # Engineering shear strains on common transverse bins. For exact bin means
    # split at bin boundaries as well as every crossed cell face.
    tangent, normal = m.band.frame
    grid = np.arange(1, m.band.n)/m.band.n
    r_edges = np.linspace(-.0625, .0625, 13)
    gauss, weights = ref.gauss(4)
    for s, value in zip(probes, driving):
        center = m.band.origin+s*tangent
        faces = np.concatenate([(grid-center[d])/normal[d] for d in (0, 1)])
        cuts = np.unique(np.r_[r_edges, faces[(faces > r_edges[0]) & (faces < r_edges[-1])]])
        spans = np.diff(cuts)
        r = (cuts[:-1, None]+spans[:, None]*gauss).ravel()
        xy = center+r[:, None]*normal
        cell = np.floor(xy*m.band.n).astype(int)@[1, m.band.n]
        x = np.zeros(len(m.free))
        x[m.free] = displacement
        shear = (ref.gamma(m.band, cell, xy)*x[m.ids[cell]]).sum(axis=1)
        bins = np.searchsorted(r_edges, r, side="right")-1
        mean = np.bincount(bins.clip(0, 11), shear*np.outer(spans, weights).ravel(), minlength=12)/np.diff(r_edges)
        assert abs(mean.mean()*.125*F-value) < 1.e-10
        data["normal"].append(dict(**key, s=s, **{f"gamma{i}": g for i, g in enumerate(mean)}))


def check16(m):
    original = ref.System(8)
    for name in ("L", "S", "l"):
        assert peak(getattr(m, name)-getattr(original, name)) < 1.e-13
    p, q = m.initial(), original.initial()
    for t in serial():
        p = m.advance(p, t).end
        q = original.trial(q, t).end
        assert peak(p.slip-q.slip) < 1.e-9 and peak(p.theta-q.theta) < 1.e-9
        assert peak(p.traction-q.traction) < 1.e-8 and abs(p.work-q.work) < 1.e-9


def study(out, n, order, clocks):
    start = time.monotonic()
    m = Square(n, order, probes)
    setup = time.monotonic()-start
    if n == 16 and order == 8:
        check16(m)
    key = dict(n=n, order=order)
    data = {name: [] for name in ("runs", "probes", "loading", "normal", "phases")}
    elastic(m, key, data)
    for clock in clocks:
        times = serial() if clock == "serial" else np.arange(1, 13*int(clock)+1)*D/int(clock)
        trace = run(m, times, dict(**key, clock=clock), data)
        np.save(out/f"{clock}.npy", trace)
        for name, rows in data.items():
            ref.table(out/f"{name}.csv", rows)
    ref.table(out/"cost.csv", [dict(**key, setup_s=setup, total_s=time.monotonic()-start,
                                    MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)])


if __name__ == "__main__":
    folder, n, order = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    out = folder/f"{n}q{order}"
    out.mkdir()
    study(out, n, order, sys.argv[4:])
