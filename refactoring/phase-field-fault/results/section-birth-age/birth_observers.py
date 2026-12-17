"""Independent stage checks and fixed registration on private 18F histories."""
from collections import defaultdict
from hashlib import sha256
import sys
import time

import numpy as np
from scipy.optimize import brentq

from experiment import case, coupled, loading, native, prior, root
from control_paths import digest, equal
from front_observers import point_weights, topology
from strip import Strip, preparation
from observe import axes, wake
from snapshot_fields import sampling
from scipy.ndimage import label as regions
from observations import positions
from diagnose import exact_row
from coupled import a, b, eta, Dc
from loading import State, Bordered, columns, peak, read, save, reconstruct, audit, check_increment
from native import table, wide

sites = (1.5, 1.75, 2.25)
fronts = ("s002", "r002", "s020", "r020")
amplitudes = ("point", "mean", "gain")
accounts = ("wall", "bulk", "spring", "AT1", "friction", "radiation", "defect")
pressure = 6.e6


def folder(spec):
    original = root/"controls"/spec.name
    return original if original.exists() else loading.history(root, spec)


def clock(initial, L, Q, V, h, live):
    travel, unit, source = native.age_parts(L, Q, V, h, live)
    return travel, initial*unit, source


def test_clock():
    for birth in (.1, 1., 10.):
        initial = np.array([1., birth, birth, birth])
        live = np.array([True, True, True, False])
        L = Q = np.zeros(4, wide)
        speed = np.array([0., 0., 1., 0.], wide)
        for v in (speed, -speed):
            L, B, Q = clock(initial, L, Q, v, .25*Dc, live)
        assert Q[0] == Q[1] == .5*Dc and Q[3] == B[3] == 0
        assert B[0] == 1 and B[1] == birth and abs(B[2]-birth*np.exp(-.5)) < 1.e-15
        assert abs(Q[2]-Dc*(1-np.exp(-.5))) < 1.e-20 and L[2] == .5*Dc


def replay(state, B, Q, seed):
    """Frozen path resistance shifts. No radiation or mechanical feedback."""
    live = state.theta > 0
    def friction(theta):
        value = np.zeros_like(B)
        value[live] = pressure*a*np.arcsinh(state.V[live]/2.e-6 *
                                            np.exp(.75/a)*theta[live]**(b/a))
        return value
    base = friction(B+Q)
    assert peak(base-(state.f-eta*state.V)) < 1.e-4
    shifts = {}
    for k in (.1, 10.):
        change = friction(np.where(seed, B, k*B)+Q)-base
        assert not change[seed | ~live].any()
        assert peak(change) <= pressure*b*abs(np.log(k))+1.e-6
        shifts[k] = change
    return shifts


def stage_clock(initial, parent, V, state, h):
    L, B, Q = clock(initial, *parent, V, h, state.theta > 0)
    error, distance = peak(B+Q-state.theta), peak(L-state.travel)
    assert error < 1.e-13 and distance < 1.e-15
    return L, B, Q, error, distance


def shorten(o, spec, old, pending, hi):
    """Replay from the same parent. Do not publish the shortened endpoint."""
    solver = Bordered(o, spec.pressure_MPa)
    def residual(t):
        U = old.slip if t == old.time else solver.trial(old, t, spec.shear(t), pending)[1].slip
        return float(U[0]-70.e-6)
    t = brentq(residual, old.time, hi, xtol=1.e-18)
    mid, end, rm, re = solver.trial(old, t, spec.shear(t), pending)
    assert min(loading.minimum(o, mid, rm)[1], loading.minimum(o, end, re)[1]) >= -o.tol/o.scale
    check_increment(spec, solver.N, old, mid, end)
    checks, work, info = audit(o, solver, old, reconstruct(o, old), mid, end)
    assert abs(end.slip[0]-70.e-6) < 1.e-15 and not any(x["islands"] for x in checks)
    return mid, end, work, info, dict(calls=solver.calls, corrections=solver.corrections,
                                    error=abs(end.slip[0]-70.e-6), identity=work["identity"])


def energy(previous, work, fields, prepared):
    return dict(bulk=fields["bulk"], spring=fields["spring"], AT1=fields["fracture"]-prepared,
                **{k: previous[k]+work[k] for k in ("wall", "friction", "radiation", "defect")})


def label(state, B, Q):
    return dict(theta=state.theta, B=B, Q=Q, V=state.V, L=state.travel,
                friction=state.f-eta*state.V)


def snapshot(rows, o, spec, tag, alpha, left, right, midpoint, clocks, totals, strip, weights):
    def blend(x, y):
        return (1-alpha)*x+alpha*y
    d = blend(left.d, right.d)
    lengths = axes(o, d)
    check = positions(o, d)
    assert abs(check["outer"]-lengths["s002"]) < 1.e-9
    assert abs(check["inner"]-lengths["s020"]) < 1.e-9
    t = blend(left.time, right.time)
    components = {**topology(o, d, 8), **topology(o, d, 16)}
    if max(components.values()) > 1:
        print("check components", spec.name, tag, components, flush=True)
        for n in (8, 16, 32, 64, 128):
            values = sampling(o, d, n)
            for level in (.002, .020, .050, .100):
                if max(components[f"components{int(level*1000):03d}_{q}"] for q in (8,16)) == 1:
                    continue
                groups, count = regions(values >= level)
                for i in range(1, count+1):
                    y, x = np.where(groups == i)
                    rows["components"].append(dict(tag=tag, time=t, level=level, n=n, count=count,
                        component=i, size=len(x), ix=x.min(), iy=y.min(), peak=values[y,x].max()))
    lo, hi = clocks
    live = (hi["theta"] > 0) & ((lo["theta"] > 0) | (alpha == 1))
    obs = {k: blend(lo[k], hi[k]) for k in lo}
    if spec.birth_age == 1:
        delta = [replay(s, values["B"], values["Q"], np.repeat(o.initial, 8))
                 for s, values in ((left, lo), (right, hi))]
        for k in (.1, 10.):
            obs["direct"+str(k)] = blend(delta[0][k], delta[1][k])
    else:
        obs["direct0.1"] = obs["direct10.0"] = None
    ledgers = {k: blend(totals[0][k], totals[1][k]) for k in accounts}
    closure = abs(ledgers["wall"]-sum(ledgers[k] for k in accounts[1:]))
    assert closure < 1.e-7
    area = strip.measures(d, obs["L"])
    result = dict(tag=tag, time=t, hold=t-spec.T, left=left.time, right=right.time, alpha=alpha,
                  core=blend(left.slip[0], right.slip[0]), point=weights[2.25]@obs["L"],
                  mean=area["travel"], gain=area["gain"], alternative=area["cell_travel"],
                  area_error=area["gain_check"], mean_error=area["travel_check"], closure=closure,
                  **{k: lengths[k] for k in fronts}, **ledgers, **components)
    for x in sites:
        w = weights[x]
        profile = wake(o, d.reshape(o.shape), x, t*1.e6)
        location = str(round(100*x))
        for name in ("minus", "plus", "minus002", "plus002", "minus020", "plus020"):
            result[name+location] = profile[name]
        j = np.flatnonzero(w)
        formed = live[j].all()
        for key, array in obs.items():
            if key == "L" or key == "friction" or key.startswith("direct"):
                name = {"L": "L", "friction": "resistance",
                        "direct0.1": "direct_low", "direct10.0": "direct_high"}[key]
            else:
                name = key
            result[name+location] = w@array if array is not None and (formed or key == "L") else ""
        if formed:
            assert abs(result["theta"+location]-result["B"+location]-result["Q"+location]) < 1.e-13
        if tag in ("u60", "u70"):
            for i in j:
                rows["neighbors"].append(dict(tag=tag, site=x, index=i, x=o.s[i]/native.ell,
                    weight=w[i], live=int(live[i]), birth=right.birth[i] if live[i] else "",
                    L=obs["L"][i], Vm=midpoint.V[i] if live[i] else "",
                    **{k: obs[k][i] if live[i] else "" for k in ("theta", "B", "Q", "V", "friction")}))
    rows["markers"].append(result)


def measure(spec):
    start = time.process_time()
    o = spec.plane()
    solver = Bordered(o, spec.pressure_MPa)
    src = folder(spec)
    dest = root/"checks"/spec.name
    dest.mkdir(exist_ok=True, parents=True)
    rows = defaultdict(list)
    events = {int(r["step"]): r for r in table(src/"events.csv")}
    steps = sorted(src.glob("step*.npz"))
    reference = (root/"controls"/spec.name).exists()
    identity = spec.control if reference else spec
    if reference:
        ref, = [v for v in table(root/"data/controls.csv") if v["case"] == spec.name]
        assert digest(steps) == ref["original_digest"]
        assert sha256(spec.identity.encode()).hexdigest() == ref["case_hash"]
    seed = np.repeat(o.initial, 8)
    initial = np.where(seed, 1., spec.birth_age)
    prepared = preparation(spec, o)
    rows["preparation"].append(prepared)
    weights = {x: point_weights(o, x) for x in (*sites, .01)}
    strip = Strip(o)
    old = State.initial(o)
    before = reconstruct(o, old)
    assert o.violation(old.d, o.core, before["phase"]) < o.tol
    pending = np.zeros(o.nx, bool)
    L = Q = np.zeros(o.ns, wide)
    lo = label(old, old.theta, Q)
    balances = dict.fromkeys(accounts, wide(0))
    record = []
    found = set()
    for j, file in enumerate(steps, 1):
        mid, end = read(file)
        dt = end.time-old.time
        assert dt > 0 and abs(mid.time-old.time-dt/2) < 1.e-17
        assert not old.time < spec.T < end.time
        assert end.slip[0] > old.slip[0] and weights[.01]@(end.slip-old.slip) >= 0
        expected = (~columns(old.d, o)) & columns(mid.d, o)
        assert np.array_equal(pending, expected)
        with np.load(file) as data:
            assert data["case"].item() == identity.identity
            assert (np.diff(np.r_[end.time, data["queue"]]) > 0).all()
            next_pending = data["next_release"]
            assert np.array_equal(data["bound_mid"], mid.d == old.d)
            assert np.array_equal(data["bound_end"], end.d == mid.d)
        checks, work, final = audit(o, solver, old, before, mid, end)
        rates = check_increment(spec, pressure, old, mid, end)
        for state, h, check in zip((mid, end), (dt/2, dt), checks):
            assert abs(state.shear-spec.shear(state.time)) < 1.e-6
            assert check["islands"] == check["wall_phase"] == 0
            travel, birth, source, error, diff = stage_clock(initial, (L, Q), mid.V, state, h)
            shifts = replay(state, birth, source, seed) if spec.birth_age == 1 else {}
            record.append(dict(**check, **rates, dt=dt, clock=error, path_error=diff,
                               identity=work["identity"], direct=max(map(peak, shifts.values()), default=0.)))
        if pending.any():
            born = np.repeat(pending, 8)
            assert all(end.birth[born] == old.time)
            rows["births"].append(dict(step=j, column=np.flatnonzero(pending)[0], parent=old.time,
                h=dt/2, mid_min=min(mid.theta[born]), mid_max=max(mid.theta[born]),
                end_min=min(end.theta[born]), end_max=max(end.theta[born]),
                initial=spec.birth_age, seed_error=peak((birth+source-end.theta)[seed])))
        assert next_pending.sum() == int(j in events)
        if j in events:
            event = events[j]
            index = int(event["row"])
            assert next_pending[int(event["column"])] and end.time == float(event["lo"])
            high = read(src/f"high{j}.npz")[1]
            assert high.time == float(event["hi"]) > end.time
            for s, sign in ((end, 1), (high, -1)):
                raw = o.local(s.u, s.d, s.shear, s.f)[1][index]
                moment = exact_row(o, s, index)
                assert sign*raw >= 0 and abs(moment["exact"]-raw) < o.tol
                rows["brackets"].append(dict(**event, side="lo" if sign > 0 else "hi",
                    raw=raw, exact=moment["exact"], direct=moment["direct"], tolerance=o.tol))
        hi = label(end, birth, source)
        totals = energy(balances, work, final, prepared["Gamma"])
        if old.slip[0] <= 70.e-6 and end.slip[0] >= 60.e-6:
            assert old.time >= spec.T and (end.d >= old.d).all()
            measures = strip.measures(end.d, end.travel)
            lengths = axes(o, end.d)
            rows["knots"].append(dict(core=end.slip[0], point=weights[2.25]@end.travel,
                mean=measures["travel"], gain=measures["gain"], **{k: lengths[k] for k in fronts}))
            if len(rows["knots"]) == 1:
                measures = strip.measures(old.d, old.travel)
                lengths = axes(o, old.d)
                rows["knots"].insert(0, dict(core=old.slip[0], point=weights[2.25]@old.travel,
                    mean=measures["travel"], gain=measures["gain"], **{k: lengths[k] for k in fronts}))
        targets = {}
        for u in (60, 65, 70):
            if old.slip[0] < u*1.e-6 <= end.slip[0]:
                targets[f"u{u}"] = (u*1.e-6-old.slip[0])/(end.slip[0]-old.slip[0])
        x0, x1 = (weights[.01]@s.slip for s in (old, end))
        if x0 < 70.e-6 <= x1:
            targets["x70"] = (70.e-6-x0)/(x1-x0)
        for t in (24, 32):
            if abs(end.time-spec.T-t*1.e-6) < 1.e-16:
                targets[f"h{t}"] = 1.
        for tag, alpha in targets.items():
            assert tag not in found and old.time >= spec.T and 0 <= alpha <= 1
            found.add(tag)
            snapshot(rows, o, spec, tag, alpha, old, end, mid, (lo, hi), (balances, totals), strip, weights)
        if "u70" in targets and spec.control == loading.Case(8):
            m, e, w, info, costs = shorten(o, spec, old, pending, end.time)
            for state in (m, e):
                _, B, q, _, _ = stage_clock(initial, (L, Q), m.V, state, state.time-old.time)
            rows["shortened"].append(costs)
            snapshot(rows, o, spec, "short70", 1., old, e, m, (lo, label(e, B, q)),
                     (balances, energy(balances, w, info, prepared["Gamma"])), strip, weights)
        old, before, L, Q, pending, lo, balances = end, final, travel, source, next_pending, hi, totals
    stop = (src/"stop.csv").exists()
    assert stop or abs(old.time-40.e-6) < 1.e-16 and not pending.any()
    summary = {k: (min if k in ("wall_margin", "remote_margin", "mass_min") else max)(
        row[k] for row in record) for k in record[0]}
    cost, = table(src/"cost.csv")
    assert len(steps) == int(float(cost["accepted"]))
    rows["audit"].append(dict(reused=int(reference), last=old.time, stopped=int(stop),
        missing=" ".join(sorted({"u60","u65","u70","x70","h24","h32"}-found)),
        digest=digest(steps), case_hash=sha256(spec.identity.encode()).hexdigest(),
        dt_min=min(r["dt"] for r in record), **summary, **cost, check_cpu=time.process_time()-start))
    for key, data in rows.items():
        save(dest/(key+".csv"), data)
    print(spec.name, "checked", len(steps), summary["clock"], summary["ratio"], flush=True)


if __name__ == "__main__":
    test_clock()
    for key in sys.argv[2:]:
        for age in (1, .1, 10):
            measure(case(key, age))
