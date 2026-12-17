"""Measure accepted endpoints, hold clocks and first slip crossings in a fixed window."""
from collections import defaultdict
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import brentq

from native import (Runs, Case, State, Bordered, age_parts, audit, read, save, table, peak, G,
                    ell, Dc, wide, reconstruct, columns)
from loading import minimum, check_increment
from strip import Strip, preparation
from observe import axes, wake
from observations import positions
from snapshot_fields import topology, record_passage, passage_table
from coupled import eta

sites = (.01, 1.5, 1.75, 2., 2.1, 2.2, 2.25, 2.3, 2.4, 2.5)
holds = (0, 8, 12, 16, 20, 24, 28, 32)
targets = (55, 60, 65, 70)
channels = ("wall", "friction", "radiation", "defect")
local_events = (("slip10", "slip", 1.e-8), ("travel10", "travel", 1.e-8),
                ("travelDc", "travel", Dc), ("travel3", "travel", 3*Dc))


def point_weights(o, s):
    """Same two stationary samples as the 18D fixed observer."""
    j = np.searchsorted(o.s, s*ell)
    assert 0 < j < o.ns
    f = (s*ell-o.s[j-1])/(o.s[j]-o.s[j-1])
    line = np.zeros(o.ns)
    line[j-1:j+1] = (1-f, f)
    return line


def fields(state, source):
    live = state.theta > 0
    return dict(d=state.d, U=state.slip, L=state.travel, V=state.V, theta=state.theta, Q=source,
                B=np.where(live, np.exp(-state.travel/Dc), 0.),
                friction=state.f-eta*state.V, logtheta=np.log(np.where(live, state.theta, 1.)))


def samples(left, right, alpha):
    """B and Q are evaluated before interpolation. Never publish a blended birth."""
    assert 0 <= alpha <= 1
    data = {k: (1-alpha)*left[k]+alpha*right[k] for k in left}
    data["live"] = (right["theta"] > 0) & ((left["theta"] > 0) | (alpha == 1))
    return data


def observation(values, weights, midpoint):
    # Zero extension of travel and slip. Clock and traction samples need live support.
    live = values["live"][weights > 0].all()
    result = dict(live=int(live), L=weights@values["L"], U=weights@values["U"])
    for field in ("theta", "B", "Q", "V", "friction", "logtheta"):
        result[field] = weights@values[field] if live else ""
    result.update(mid_V=weights@midpoint if live else "", log_mean="", temporal="", spatial="",
                  exp_mean="", fraction="", closure="")
    if live:
        # Time interpolation first, then spatial averaging. Each Jensen gap is nonnegative.
        time_first = weights@np.exp(-values["L"]/Dc)
        mean_first = np.exp(-result["L"]/Dc)
        theta = result["theta"]
        result.update(log_mean=np.log(theta), temporal=result["B"]-time_first,
                      spatial=time_first-mean_first, exp_mean=mean_first,
                      fraction=result["B"]/theta, closure=abs(theta-result["B"]-result["Q"]))
        assert min(result["temporal"], result["spatial"]) > -1.e-14
        assert result["closure"] < 1.e-13
    return result


def shortened(o, case, old, release, upper, Q):
    """Shorten the original bracket from its accepted parent at fixed strain."""
    assert old.time >= case.T and old.slip[0] < 70.e-6
    solver = Bordered(o, case.pressure_MPa)

    def residual(t):
        if t == old.time:
            return float(old.slip[0]-70.e-6)
        return float(solver.trial(old, t, case.shear(t), release)[1].slip[0]-70.e-6)

    t = brentq(residual, old.time, upper, xtol=1.e-18)
    mid, end, rm, re = solver.trial(old, t, case.shear(t), release)
    assert min(minimum(o, mid, rm)[1], minimum(o, end, re)[1]) >= -o.tol/o.scale
    check_increment(case, solver.N, old, mid, end)
    checks, work, final = audit(o, solver, old, reconstruct(o, old), mid, end)
    assert max(c["islands"] for c in checks) == 0
    for state in (mid, end):
        _, B, source = age_parts(old.travel, Q, mid.V, state.time-old.time, state.theta > 0)
        assert peak(B+source-state.theta) < 1.e-13
    assert abs(end.slip[0]-70.e-6) < 1.e-15
    costs = dict(stages=solver.calls, corrections=solver.corrections, time=t,
                 error=abs(end.slip[0]-70.e-6), ratio=max(c["ratio"] for c in checks),
                 identity=work["identity"])
    return mid, end, source, work, final, costs


def energy(previous, record):
    cumulative = {key: previous[key]+wide(record[key]) for key in channels}
    return dict(**cumulative, **{k: wide(record[k]) for k in ("bulk", "spring", "fracture")})


def observe(runs, case):
    started = time.process_time()
    o = case.plane()
    output = runs.output(case)
    checks, = table(output/"audit.csv")
    stopped = bool(int(checks["stopped"]))
    _, paths = runs.steps(case, o)
    Q = np.load(output/"source.npy")
    records = table(output/"endpoints.csv")
    assert len(records) == len(paths) == len(Q)-1
    strip = Strip(o)
    interpolation = {x: point_weights(o, x) for x in sites}
    results = defaultdict(list)
    prepared = preparation(case, o)
    results["preparation"].append(prepared)
    old = State.initial(o)
    totals = dict.fromkeys(channels, wide(0.))
    totals.update(bulk=0., spring=0., fracture=prepared["Gamma"])
    before, opened = {}, {}
    record_passage(o, old, before, opened)
    clocks = {f"h{h}": case.T+h*1.e-6 for h in holds}
    recorded = set()
    local_crossings = {}
    for j, (path, record) in enumerate(zip(paths, records), 1):
        mid, end = read(path)
        assert float(record["time"]) == end.time
        final = energy(totals, record)
        record_passage(o, end, before, opened)
        matches = {tag: 1. for tag, clock in clocks.items() if abs(end.time-clock) < 1.e-16}
        if stopped and j == len(paths):
            matches["last"] = 1.
        for prefix, a, b in (("u", old.slip[0], end.slip[0]),
                             ("x", interpolation[.01]@old.slip, interpolation[.01]@end.slip)):
            assert b >= a
            for um in targets:
                if a < um*1.e-6 <= b:
                    matches[prefix+str(um)] = (um*1.e-6-a)/(b-a)
        for x in (1.75, 2.25, 2.4, 2.5):
            w = interpolation[x]
            for event, field, threshold in local_events:
                start, finish = w@getattr(old, field), w@getattr(end, field)
                if start < threshold <= finish and (x, event) not in local_crossings:
                    local_crossings[x, event] = (old.time, end.time, start, finish)
                    if x == 2.25 and threshold >= Dc:
                        matches[event] = (threshold-start)/(finish-start)

        def report(tag, alpha, m, state, source, account):
            assert tag not in recorded
            recorded.add(tag)
            time_s = old.time+alpha*(state.time-old.time)
            data = samples(fields(old, Q[j-1]), fields(state, source), alpha)
            d = data["d"]
            widths = axes(o, d)
            independent = positions(o, d)
            assert abs(independent["outer"]-widths["s002"]) < 1.e-9
            assert abs(independent["inner"]-widths["s020"]) < 1.e-9
            components = {**topology(o, d, 8), **topology(o, d, 16)}
            assert set(components.values()) == {1}
            values = {k: (1-alpha)*totals[k]+alpha*account[k] for k in totals}
            values["AT1"] = values.pop("fracture")-prepared["Gamma"]
            balance = values["wall"]-sum(values[k] for k in
                                         ("bulk", "spring", "AT1", "friction", "radiation", "defect"))
            assert abs(balance) < 1.e-7
            meta = dict(tag=tag, time=time_s, held=int(time_s >= case.T-1.e-16),
                        shear=case.shear(time_s), strain=case.shear(time_s)/G)
            results["snapshots"].append(dict(**meta, step=j, left=old.time, right=state.time, weight=alpha,
                core=data["U"][0], x01=interpolation[.01]@data["U"], active=sum(data["live"]),
                support=independent["edge"], **widths, **components, **values, balance=balance,
                **strip.measures(d, data["L"])))
            for x, weights in interpolation.items():
                local = observation(data, weights, m.V)
                results["sections"].append(dict(**meta, x=x, **local))
                if x in (1.5, 1.75, 2.25):
                    profile = wake(o, d.reshape(o.shape), x, time_s*1.e6)
                    results["wake"].append(dict(tag=tag, **profile))
            results["sections"].append(dict(**meta, x="mean", **observation(data, strip.weights, m.V)))

        for tag, alpha in matches.items():
            report(tag, alpha, mid, end, Q[j], final)
        if "u70" in matches and case.refinement == 1 and not case.shift and case.width <= 8:
            release = columns(mid.d, o) & ~columns(old.d, o)
            m, state, q, work, info, costs = shortened(o, case, old, release, end.time, Q[j-1])
            account = energy(totals, {**work, **info})
            report("direct70", 1., m, state, q, account)
            results["shortened"].append(costs)
        old, totals = end, final
    for tag, clock in clocks.items():
        assert (tag in recorded) == (clock <= old.time+1.e-16)
    results["passages"] = [r for r in passage_table(case, o, old, opened, stopped)
                           if r["site"] in ("x175", "x225", "x240", "x250", "one") and
                           r["event"] in ("formation", "002", "020", "r002", "r020", "slip10", "travelDc")]
    for x in (1.75, 2.25, 2.4, 2.5):
        for event, _, _ in local_events:
            data = local_crossings.get((x, event))
            status = ("pre-stop" if stopped else "observed") if data else (
                "censored" if stopped else "absent")
            left, right, low, high = data or ("",)*4
            results["fixed"].append(dict(x=x, event=event, status=status, left=left, right=right,
                                        low=low, high=high))
    results["observation_cost"] = [dict(cpu=time.process_time()-started)]
    for key, rows in results.items():
        save(output/(key+".csv"), rows)
    print(case.name, "observed", len(results["snapshots"]), time.process_time()-started, flush=True)


if __name__ == "__main__":
    runs = Runs(*map(Path, sys.argv[1:5]))
    for key in sys.argv[5:]:
        observe(runs, Case.parse(key))
