"""Reconstruct the uncondensed physical rows and both work balances from snapshots."""
import csv
from pathlib import Path
import sys
import numpy as np
from scipy.ndimage import label

from slab import Slab, columns, ell, G, magnitude, peak, save, surface_rows, wide
from coupled import State, Dc, a, b, eta
from observations import positions, targets
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import read

times = (0., 1., 2., 4., 6., 7., 7.5, 8., 9., 10., 12., 14., 16.)
nodes, weights = np.polynomial.legendre.leggauss(8)


def table(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def reconstruct(o, state):
    """Start from the independent primary fields, not the station elimination."""
    Z = state.shear/G+o.B@state.u
    d = o.N@state.d
    H = magnitude*d*(1+d)/(1-d)**2
    F = H/(1+H)
    A = F*(Z.reshape(-1, o.ns)-state.f/G).ravel()
    t = G*(Z-A)
    tau = (t.reshape(-1, o.ns)-state.f).ravel()
    surface = surface_rows(o, state.d)
    phase = surface-o.N.T@(o.w*magnitude*(1+3*d)/(1-d)**3*tau**2/(2*G))
    strain = state.u[:o.nu]
    area = np.sum(o.w, dtype=wide)
    bulk = 2*G*(strain@(o.K0@strain)+area*(state.shear/G)**2+o.w@(A*A-2*Z*A))
    spring = 2*o.w@(H*tau*tau)/G
    fracture = 2*state.d@(surface+o.surface0)
    return dict(H=H, F=F, A=A, t=t, tau=tau, Z=Z, phase=phase, surface=surface,
                bulk=bulk, spring=spring, fracture=fracture)


def check_stage(o, pressure, old, previous, state, parent, before, now, mean, h):
    on = np.repeat(columns(state.d, o), 8)
    assert np.array_equal(on, np.isfinite(state.birth))
    assert np.array_equal(state.birth[old.theta > 0], old.birth[old.theta > 0])
    assert (state.birth[on & (old.theta == 0)] == old.time).all()
    for x in (state.theta, state.travel, state.slip, state.f, state.V):
        assert not x[~on].any()
    for x in (now["F"], now["A"], state.local):
        assert not x.reshape(-1, o.ns)[:, ~on].any()
    assert min(state.theta[on]) > 0 and (state.f*state.V >= 0).all()
    initial = np.where(old.theta == 0, 1., old.theta)
    # Independent integrating factor and Gauss integral for the unit source.
    travel_ratio = np.abs(mean[on])*h/Dc
    elapsed = h/2*(weights@np.exp(-np.outer(nodes+1, travel_ratio)/2))
    age_error = peak(state.theta[on]-initial[on]*np.exp(-travel_ratio)-elapsed)
    speed = state.V[on]
    arg = speed/(2.e-6)*np.exp(.75/a)*state.theta[on]**(b/a)
    friction = peak(state.f[on]-eta*speed-pressure*a*np.arcsinh(arg))
    du = h*mean
    travel = peak(state.travel-old.travel-abs(du))
    slip = peak(state.slip-old.slip-du)
    delta = now["A"]-parent["A"]
    local = peak(state.local-previous.local-abs(now["A"]-before["A"]))
    C = o.integral(now["F"])/G
    g = o.integral(now["F"]*now["Z"]-parent["A"])
    defect = np.maximum(abs(g-C*state.f-du), abs(o.integral(delta)-du))
    compatibility = max(peak(defect), peak(o.integral(now["A"])-state.slip))
    motion = o.integral(abs(delta))
    # The relative station error is meaningful only above cancellation in the
    # two O(C*T) terms. Also record actual errors when slip exceeds 10 pm.
    relative = peak((defect/np.where(du != 0, abs(du), 1.))[abs(du) > 1.e-11])
    balance = o.K@state.u-o.B.T@(o.w*now["A"])
    violation = o.violation(state.d, previous.d, now["phase"])
    projection = peak(np.minimum(state.d-previous.d, now["phase"]/o.scale)[o.allowed])
    cells = state.d.reshape(o.ny, o.nx, 9).max(axis=2) > 0
    components = label(cells)[1]
    weak = peak(o.integral(now["H"]))*pressure*b/(G*Dc)
    wall_margin = min(now["phase"][~o.allowed])/o.scale
    assert wall_margin > 0
    assert max(friction, 0.) < 1.e-4 and age_error < 1.e-13
    assert max(travel, slip, local) < 1.e-15 and compatibility < 1.e-15
    assert peak(balance) < 1.e-13
    assert violation < o.tol and projection < 5.e-10, (state.time, violation, o.tol, projection)
    assert weak < 1
    return dict(momentum=peak(balance[:o.nu]), divergence=peak(balance[o.nu:]),
                row=violation, ratio=violation/o.tol, projection=projection,
                phase_work=4*abs((state.d-previous.d)@now["phase"]),
                inventory=compatibility, relative=relative, friction_Pa=friction,
                age_error=age_error, travel_error=travel, local_error=local, weak=weak,
                counterflow=peak(motion-abs(o.integral(delta))), islands=components-1,
                wall_phase=peak(state.d.reshape(o.shape)[-1])+peak(state.d.reshape(o.shape)[:, -1]),
                remote_margin=np.min(now["phase"].reshape(o.shape)[:, -2])/o.scale,
                wall_margin=wall_margin, mass_min=min(C[on]), inactive=np.sum(~on))


def argument(N, state):
    return (state.f-eta*state.V)/(N*a)


def work(o, old, mid, end, start, final):
    du = (end.time-old.time)*mid.V
    wall = 2*(end.shear-old.shear)/G*(o.w@(start["t"]+final["t"]))
    radiation = 2*eta*(o.ds@(mid.V*du))
    friction = 2*(o.ds@(mid.f*du))-radiation
    stored = sum(final[key]-start[key] for key in ("bulk", "spring", "fracture"))
    defect = wall-stored-friction-radiation
    polarized = 2*o.ds@((.5*(old.f+end.f)-mid.f)*du)
    polarized += 2*o.w@(start["tau"]*final["tau"]*(final["H"]-start["H"]))/G
    polarized -= final["fracture"]-start["fracture"]
    assert min(friction, radiation) >= 0
    assert abs(defect-polarized) < 1.e-9, (end.time, defect, polarized)
    return dict(wall=wall, friction=friction, radiation=radiation, defect=defect), abs(defect-polarized)


def samples(o, state, fields, sums, initial):
    row = positions(o, state.d)
    row.update(shear=state.shear/1.e6, peak=max(state.d), travel=peak(state.travel),
               redistribution=peak(o.integral(state.local)), active=np.sum(state.theta > 0),
               bulk=fields["bulk"], spring=fields["spring"],
               fracture=fields["fracture"]-initial, **sums)
    local = o.integral(state.local)
    for j, offset in enumerate((0., o.edge+.25, o.edge+.5, o.edge+1., o.edge)):
        # Leftmost station at the symmetry axis, nearest on or to the
        # right of each target elsewhere (never interpolate across a birth).
        k = np.searchsorted(o.s/ell, offset)
        row.update({f"{name}{j}": val for name, val in (
            ("x", o.s[k]/ell), ("U", state.slip[k]), ("L", state.travel[k]),
            ("age", state.theta[k]), ("V", state.V[k]),
            ("local", local[k]))})
    # Additional absolute positions for comparing different support faces.
    # Interpolate only between two live stations. No feedback to the solve.
    for x in (1.5, 1.75):
        k = np.searchsorted(o.s/ell, x)
        pair = slice(k-1, k+1)
        for name, values in (("U", state.slip), ("age", state.theta), ("local", local)):
            measured = ""
            if min(state.theta[pair]) > 0:
                weight = (x*ell-o.s[k-1])/(o.s[k]-o.s[k-1])
                measured = values[k-1]+weight*(values[k]-values[k-1])
            row[f"{name}_at_{x}"] = measured
    return row


def compact(data):
    return [{key: float(val) if isinstance(val, np.floating) else val
             for key, val in row.items()} for row in data]


def audit(folder, o, N):
    old = State.initial(o)
    start = reconstruct(o, old)
    initial = start["fracture"]
    sums = dict(wall=0., friction=0., radiation=0., defect=0.)
    events = table(folder/"crossings.csv") if (folder/"crossings.csv").exists() else []
    check, observations, rates, profiles = [], [], [], []
    birth_steps = [int(row["step"])+1 for row in events]
    released = None
    markers = {}
    stations = [np.searchsorted(o.s/ell, x) for x in (0., *(o.edge+t for t in targets))]

    def observe(state, fields, t):
        observations.append(dict(us=t, **samples(o, state, fields, sums, initial)))
        if t in (0., 8., 16.):
            profiles.append(dict(us=t, **{f"b{i}": val for i, val in
                                          enumerate(state.d.reshape(o.shape)[0, :, 0].ravel())}))

    observe(old, start, 0.)
    for j, file in enumerate(sorted(folder.glob("step*.npz")), 1):
        mid, end = read(file)
        middle, final = reconstruct(o, mid), reconstruct(o, end)
        dt = end.time-old.time
        delta, identity = work(o, old, mid, end, start, final)
        for key in sums:
            sums[key] += delta[key]
        assert np.array_equal(mid.birth, end.birth)
        excursion = abs(argument(N, mid)-argument(N, old))+abs(argument(N, end)-argument(N, mid))
        for k, name in zip(stations, ("core", "first", "quarter", "half", "one")):
            if old.slip[k] < 1.e-8 <= end.slip[k] and name not in markers:
                markers[name] = dict(label=name, x=o.s[k]/ell, left=old.time, right=end.time,
                                     U0=old.slip[k], U1=end.slip[k], age=end.theta[k],
                                     travel=end.travel[k], excursion=excursion[k])
        for state, before, now, previous, elapsed in ((mid, start, middle, old, .5*dt),
                                                       (end, middle, final, mid, dt)):
            record = check_stage(o, N, old, previous, state, start, before, now, mid.V, elapsed)
            check.append(dict(**record, identity=identity, excursion=peak(excursion),
                              half_slip=peak(mid.V)*dt/(2*Dc), dt=dt))
            positive = (state.d > 0) & (previous.d == 0)
            existing = columns(previous.d, o)
            if released is None and positive.reshape(o.shape)[:, existing].any():
                released = j
        if j in birth_steps:
            new = (end.theta > 0) & (old.theta == 0)
            col = np.flatnonzero(new)[0]//8
            for name, state, data in (("m", mid, middle), ("e", end, final)):
                C = o.integral(data["F"])/G
                g = o.integral(data["F"]*data["Z"]-start["A"])
                err = abs(g-C*state.f-(state.slip-old.slip))
                rates.append(dict(step=j, stage=name, t=state.time, col=col, stations=new.sum(),
                                  count=np.count_nonzero(state.d.reshape(o.shape)[:, col]),
                                  peak=state.d.reshape(o.shape)[:, col].max(),
                                  C=min(C[new]), U=peak(state.slip[new]), V=peak(state.V[new]),
                                  reaction=peak(state.f[new]), age=min(state.theta[new]),
                                  error=peak(err[new]), relative=peak(err[new])/peak(state.slip[new])))
        for t in times[1:]:
            if abs(end.time*1.e6-t) < 1.e-9:
                observe(end, final, t)
        old, start = end, final
    assert len(observations) == len(times) and abs(old.time-16.e-6) < 1.e-17
    extremes = {k: (min if k in ("remote_margin", "wall_margin", "mass_min", "inactive", "dt") else max)(
        row[k] for row in check) for k in check[0]}
    extremes.update(release=released or 0, initial=initial)
    for name, rows in [("summary", [extremes]), ("samples", observations), ("birth", rates),
                       ("profiles", profiles), ("markers", list(markers.values()))]:
        if rows:
            save(folder/(name+".csv"), compact(rows))
    return extremes


if __name__ == "__main__":
    for path in sys.argv[1:]:
        folder = Path(path)
        n, k, N, load, steps, *box = map(int, folder.name.split("-"))
        print(folder.name, audit(folder, Slab(n, k, *box), N*1.e6), flush=True)
