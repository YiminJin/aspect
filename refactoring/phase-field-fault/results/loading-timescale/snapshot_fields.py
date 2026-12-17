"""First brackets and snapshots at physical clocks and fixed signed slip."""
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import label

from loading import (Case, history, State, Bordered, G, audit, columns, excursions,
                     peak, read, reconstruct, save, same)
from hold import ell, restore as validate_parent, table
from observe import axes, passage, locations, wake, levels, keys
from observations import positions

fractions = (0., .25, .50, .75, .875, .9375, 1.)
hold_times = (0, 4, 8, 12, 14, 16, 20, 24, 26, 28, 32)
milestones = (10, 20, 25, 30, 35, 40, 45, 55, 65, 70)


def previous(case, o, base, extended):
    """Only fully matched 8 µs histories. Verify the 16 µs join before reading."""
    assert case.ramp_us == 8 and case.hold_us == 32 and case.length == 0
    head = f"{case.grid}-{case.shift}-{case.pressure_MPa}-{case.peak_MPa}-{64*case.refinement}"
    box = f"-{case.width}-{case.height}"
    history = extended/(head+box+"-0")
    start = base/(head+("" if box == "-6-4" else box))
    saved = read(history/"start.npz")[1]
    if not saved.time:
        assert same(State.initial(o), saved)
        return sorted(history.glob("step*.npz"))
    assert same(validate_parent(o, start), saved)
    return sorted(start.glob("step*.npz"))+sorted(history.glob("step*.npz"))


def sampling(o, d, n):
    """Keep both DG traces. Duplicate interface samples are actual neighbors."""
    t = np.linspace(0, 1, n+1)
    P = np.column_stack(((1-t)**2, 2*t*(1-t), t*t))
    values = P@np.asarray(d, float).reshape(o.shape)@P.T
    return values.transpose(0, 2, 1, 3).reshape(o.ny*(n+1), -1)


def topology(o, d, n):
    plane = sampling(o, d, n)
    return {f"components{k}_{n}": label(plane >= level)[1]
            for k, level in zip(keys, levels)}


def station(o, values, live, x):
    # Interpolate even fields across the axis using the reflected sample.
    k = np.searchsorted(o.s, x*ell)
    if k == 0:
        return values[0] if live[0] else ""
    if not live[k-1:k+1].all():
        return ""
    w = (x*ell-o.s[k-1])/(o.s[k]-o.s[k-1])
    return (1-w)*values[k-1]+w*values[k]


def section(o, state):
    fields = reconstruct(o, state)
    spring = o.integral(fields["H"]*fields["tau"]**2)/(2*G)
    assert abs(2*o.ds@spring-fields["spring"]) < 1.e-9
    return fields, dict(d=state.d, U=state.slip, L=state.travel, theta=state.theta,
                        spring=spring, live=state.theta > 0)


def interpolate(left, right, weight):
    # Do not use an interpolated age across birth. Keep this exclusion mask
    # separate from the support of the interpolated Bernstein field.
    assert 0 <= weight <= 1
    live = left["live"] & right["live"]
    interpolated = {k: (1-weight)*left[k]+weight*right[k] for k in left if k != "live"}
    interpolated["theta"][~live] = 0.
    return dict(live=live, **interpolated)


def shape_record(case, o, folder, fields, tag, t, profiles):
    """Use the actual 2D quadrature for increments from the relaxed seed."""
    d = fields["d"]
    gain = o.N@(d-o.base)
    strike = np.tile(o.s/ell, len(o.r))
    normal = np.repeat(o.r/ell, o.ns)
    mass = o.w@gain
    s2, r2 = ((o.w*gain)@(x*x) for x in (strike, normal))
    shape = np.asarray(d, float).reshape(o.shape)
    sites = sorted(set((0., .25, 1., 1.5, 2., 1.5+o.length, 1.75+o.length, *locations(o).values())))
    for x in sites:
        profile = wake(o, shape, x, t*1.e6)
        for name in ("U", "L", "theta", "spring"):
            profile[name] = station(o, fields[name], fields["live"], x)
        profiles.append(dict(tag=tag, **profile))
    np.savez_compressed(folder/(tag+".npz"), **fields)
    last = columns(d, o).nonzero()[0][-1]+1
    top = np.any(shape > 0, axis=(1, 2, 3)).nonzero()[0][-1]+1
    assert last < o.nx and top < o.ny
    lengths = axes(o, d)
    independent = positions(o, d)
    assert abs(independent["outer"]-lengths["s002"]) < 1.e-9
    assert abs(independent["inner"]-lengths["s020"]) < 1.e-9
    return dict(tag=tag, time=t, shear=case.shear(t), held=int(t >= case.T-1.e-16),
                coreU=fields["U"][0], core_age=fields["theta"][0], edge=o.edge,
                core=shape[0, 0, 0, 0], peak=max(d), support=last*o.x.h/ell, active=last*8,
                s_gap=(o.nx-last)*o.x.h/ell, r_gap=(o.ny-top)*o.y.h/ell,
                gain=4*mass, moment=s2/r2 if r2 else "",
                beyond=(o.w*gain)@(strike > o.edge)/mass if mass else "",
                spring=2*o.ds@fields["spring"], **lengths,
                **topology(o, d, 8), **topology(o, d, 16))


def record_passage(o, state, before, opened):
    shape = state.d.reshape(o.shape)
    lengths = axes(o, state.d)
    for name, x in locations(o).items():
        record, reached = passage(o, name, x, state, shape, lengths)
        reached["formation"] = record["age"] > 0
        # The common targets are also tested against the normal component.
        q = x*ell/o.y.h
        j = int(round(q)) if abs(q-round(q)) < 1.e-10 else int(q)
        if j >= o.ny:
            continue
        normal = shape.swapaxes(0, 1).swapaxes(2, 3)
        left = right = normal[0, j, 0, :]
        if abs(q-j) < 1.e-10:
            left = normal[0, j-1, 0, :]
        def value(line, t):
            return (1-t)**2*line[0]+2*t*(1-t)*line[1]+t**2*line[2]
        record["nL"] = value(left, 1. if left is not right else q-j)
        record["nR"] = value(right, q-j)
        for level, key in zip(levels, keys):
            reached["r"+key] = (lengths["r"+key] >= x-1.e-12 and
                                min(record["nL"], record["nR"]) >= level)
        for event, passed in reached.items():
            if passed and (name, event) not in opened:
                prev = before.get(name, record)
                normal_event = event.startswith("r")
                a, b = ("nL", "nR") if normal_event else ("minus", "plus")
                opened[name, event] = dict(left=prev["us"]*1.e-6, right=state.time,
                                           left0=prev[a], right0=prev[b], left1=record[a],
                                           right1=record[b], U0=prev["slip"], U1=record["slip"])
        before[name] = record
    return lengths


def passage_table(case, o, state, opened, stopped):
    for name, x in locations(o).items():
        k = np.searchsorted(o.s/ell, x)
        birth = state.birth[k]
        for event in ("formation", "slip10", "travelDc", *keys, *("r"+key for key in keys)):
            data = opened.get((name, event))
            status = ("pre-stop" if stopped else "observed") if data else (
                "censored" if stopped else "absent")
            if not data:
                data = dict.fromkeys(("left", "right", "left0", "right0", "left1", "right1", "U0", "U1"), "")
            yield dict(site=name, x=x, station=o.s[k]/ell, event=event, status=status, **data,
                       S0=case.shear(data["left"]) if data["left"] != "" else "",
                       S1=case.shear(data["right"]) if data["right"] != "" else "",
                       birth=birth if np.isfinite(birth) else "")


def measure(case, results, sources, legacy=False, stopped=False):
    folder = results/case.name
    folder.mkdir(exist_ok=True, parents=True)
    o = case.plane()
    solver = Bordered(o, case.pressure_MPa)
    incoming = State.initial(o)
    start = reconstruct(o, incoming)
    preparation = start["fracture"]
    sums = dict.fromkeys(("wall", "friction", "radiation", "defect"), np.longdouble(0.))
    tags = {f"f{round(10000*f)}": f*case.T for f in fractions[:-1]}
    # Include the extra 38 µs snapshot from the old finite-marker reference.
    hold = sorted((*hold_times, 30)) if case == Case(8) else hold_times
    tags.update({f"h{x}": case.T+x*1.e-6 for x in hold})
    if not stopped:
        assert abs(read(sources[-1])[1].time-tags["h32"]) < 1.e-15
    observed, profiles, checks, rates, matched, histories = [], [], [], [], [], []
    core_markers = {}
    opened, before = {}, {}
    precomputed = None if legacy else iter(table(sources[0].parent/"audit.csv"))
    for j, file in enumerate([None, *sources]):
        if file is None:
            state = incoming
        else:
            mid, state = read(file)
            dt = state.time-incoming.time
            assert dt > 0 and not incoming.time < case.T-1.e-16 < state.time-1.e-16
            assert abs(mid.shear-case.shear(mid.time)) < 1.e-6
            assert abs(state.shear-case.shear(state.time)) < 1.e-6
            if not legacy:
                with np.load(file) as data:
                    assert data["case"].item() == case.identity
            excursion = excursions(solver.N, incoming, mid, state)
            assert excursion["ratio_age"] <= .43
            if legacy:
                pair, energy, start = audit(o, solver, incoming, start, mid, state)
                for check, field in zip(pair, (mid, state)):
                    checks.append(dict(**check, clock=field.time, dt=dt, **energy, **excursion))
            else:
                for field in (mid, state):
                    item = {k: float(v) for k, v in next(precomputed).items()}
                    assert abs(item["clock"]-field.time) < 1.e-17
                    checks.append(item)
                energy = checks[-1]
            for key in sums:
                sums[key] += energy[key]
            assert state.shear != incoming.shear or energy["wall"] == 0
            assert abs(2*dt*(o.ds@(mid.f*mid.V))-energy["friction"]-energy["radiation"]) < 1.e-10
            for nm in (1, 10, 100, 1000):
                if incoming.slip[0] < nm*1.e-9 <= state.slip[0] and nm not in core_markers:
                    core_markers[nm] = dict(left=incoming.time, right=state.time,
                                            S0=incoming.shear, S1=state.shear, U0=incoming.slip[0],
                                            U1=state.slip[0], middle=mid.V[0], end=state.V[0])
            acceleration = (state.V-incoming.V)/dt
            k = np.argmax(acceleration)
            rates.append(dict(step=j, t=state.time, old=incoming.time, dt=dt,
                              du=state.slip[0]-incoming.slip[0], x=o.s[k]/ell,
                              station=k, start=incoming.V[k], middle=mid.V[k], final=state.V[k],
                              travel=state.travel[k], accel=acceleration[k],
                              core_mid=mid.V[0], core_end=state.V[0], max_mid=peak(mid.V),
                              max_end=peak(state.V), **excursion))
        lengths = record_passage(o, state, before, opened)
        histories.append(dict(time=state.time, shear=state.shear, U=state.slip[0],
                              age=state.theta[0], speed=state.V[0], **lengths, **sums))
        for tag, clock in tags.items():
            if abs(clock-state.time) > 1.e-16:
                continue
            fields, values = section(o, state)
            record = shape_record(case, o, folder, values, tag, state.time, profiles)
            change = fields["fracture"]-preparation
            balance = sums["wall"]-fields["bulk"]-record["spring"]-change-sums["friction"]-sums["radiation"]
            assert abs(balance-sums["defect"]) < 1.e-7
            observed.append(dict(**record, bulk=fields["bulk"], AT1=change, **sums,
                                 wall_margin=min(fields["phase"][~o.allowed])/o.scale))
        for target in milestones:
            if incoming.slip[0] < target*1.e-6 <= state.slip[0]:
                assert not any(x["target"] == target for x in matched)
                w = (target*1.e-6-incoming.slip[0])/(state.slip[0]-incoming.slip[0])
                t = incoming.time+w*(state.time-incoming.time)
                fields = interpolate(section(o, incoming)[1], section(o, state)[1], w)
                record = shape_record(case, o, folder, fields, f"u{target}", t, profiles)
                matched.append(dict(**record, target=target, step=j, left=incoming.time,
                                    right=state.time, U0=incoming.slip[0], U1=state.slip[0], weight=w))
        incoming = state
    assert [row["tag"] for row in observed] == [k for k, v in tags.items() if v <= state.time+1.e-16]
    if precomputed:
        assert next(precomputed, None) is None
    if stopped:
        _, values = section(o, state)
        shape_record(case, o, folder, values, "last", state.time, profiles)
    minima = {"wall_margin", "remote_margin", "mass_min"}
    extrema = {key: (min if key in minima else max)(row[key] for row in checks)
               for key in checks[0] if key not in ("wall", "friction", "radiation", "defect", "clock")}
    summary = dict(last=state.time, stopped=int(stopped), legacy=int(legacy), accepted=len(rates),
                   dt_min=min(row["dt"] for row in rates), minimum_dU=min(row["du"] for row in rates),
                   negative=sum(row["du"] < 0 for row in rates), **extrema)
    save(folder/"checks.csv", [summary])
    save(folder/"rates.csv", rates)
    save(folder/"profiles.csv", profiles)
    save(folder/"clocks.csv", observed)
    save(folder/"history.csv", histories)
    save(folder/"seed.csv", [dict(nm=nm, **core_markers.get(nm, dict.fromkeys(
        ("left", "right", "S0", "S1", "U0", "U1", "middle", "end"), "")))
        for nm in (1, 10, 100, 1000)])
    save(folder/"passages.csv", list(passage_table(case, o, state, opened, stopped)))
    if matched:
        save(folder/"matched.csv", matched)
    print(case.name, len(rates), state.time, state.slip[0]*1.e6, lengths["s020"], flush=True)


def archive(root, base, extended):
    for suffix in ("3-82-6-2", "4", "4-82-6-2", "4-82-6-1-6-4-2", "3-30",
                   "3-82-70", "3-82-6-1-8-6", "3-30-6-1-8-6"):
        case = Case.parse("8-"+suffix)
        measure(case, root/"measures", previous(case, case.plane(), base, extended), legacy=True)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    if sys.argv[2] == "archive":
        archive(root, *map(Path, sys.argv[3:]))
    else:
        for key in sys.argv[2:]:
            case = Case.parse(key)
            work = history(root, case)
            measure(case, root/"measures", sorted(work.glob("step*.npz")),
                    stopped=(work/"stop.csv").exists())
