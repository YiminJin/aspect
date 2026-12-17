"""Continuous superlevel components on DG lines and native section histories."""
from pathlib import Path
import sys
import numpy as np

from hold import (State, baseline, Dc, ell, G, read, reconstruct, save, table, peak,
                  argument, columns)
from advance import unpack
from coupled import eta
from observations import positions

levels = (.002, .020, .05, .10)
keys = ("002", "020", "050", "100")
clocks = (0, 8, 16, 22, 24, 28, 32, 34, 36, 38, 40)
field_times = (0, 8, 16, 24, 28, 32, 40)


def bernstein(coefficients, t):
    a, b, c = coefficients
    return (1-t)**2*a+2*t*(1-t)*b+t**2*c


def front(line, level, width):
    """Length of the component containing zero. Stop at the first open gap."""
    for j, (a, b, c) in enumerate(line):
        if a < level:
            return j*width
        if min(b, c) >= level:
            continue
        # Find a point below the threshold even when both endpoints pass.
        t = (a-b)/(a-2*b+c) if b < min(a, c) else 1.
        if bernstein((a, b, c), t) >= level:
            continue
        lo, hi = 0., t
        for _ in range(45):
            middle = .5*(lo+hi)
            if bernstein((a, b, c), middle) >= level:
                lo = middle
            else:
                hi = middle
        return (j+lo)*width
    return len(line)*width


def maximum(line):
    a, b, c = line.T
    mask = b > np.maximum(a, c)
    values = np.maximum(a, c)
    values[mask] += np.minimum(b[mask]-a[mask], b[mask]-c[mask])**2/(2*b[mask]-a[mask]-c[mask])
    return max(values)


def traces(o, d, x):
    """Normal Bernstein polynomials on the two strike traces at x/ell."""
    q = x*ell/o.x.h
    if abs(q-round(q)) < 1.e-10:
        j = round(q)
        return d[:, j-1, :, 2] if j else d[:, 0, :, 0], d[:, j, :, 0]
    j = int(q)
    line = bernstein(d[:, j].transpose(2, 0, 1), q-j)
    return line, line


def axes(o, d):
    shape = np.asarray(d, float).reshape(o.shape)
    along, across = shape[0, :, 0], shape[:, 0, :, 0]
    return {name+key: front(line, level, h/ell)
            for name, line, h in (("s", along, o.x.h), ("r", across, o.y.h))
            for key, level in zip(keys, levels)}


def locations(o):
    return dict(edge=o.edge, quarter=o.edge+.25, half=o.edge+.50, one=o.edge+1.,
                x175=1.75, x225=2.25, x240=2.4, x250=2.5)


def wake(o, shape, s, us):
    left, right = traces(o, shape, s)
    row = dict(us=us, s=s, minus=left[0, 0], plus=right[0, 0],
               max_minus=maximum(left), max_plus=maximum(right))
    for key, level in zip(keys, levels):
        row["minus"+key] = front(left, level, o.y.h/ell)
        row["plus"+key] = front(right, level, o.y.h/ell)
    return row


def passage(o, site, x, state, shape, lengths):
    k = np.searchsorted(o.s/ell, x)
    left, right = traces(o, shape, x)
    a, b = left[0, 0], right[0, 0]
    row = dict(site=site, s=x, station=o.s[k]/ell, us=state.time*1.e6,
               minus=a, plus=b, slip=state.slip[k], travel=state.travel[k],
               age=state.theta[k], speed=state.V[k])
    conditions = {key: lengths["s"+key] >= x-1.e-12 and min(a, b) >= level
                  for key, level in zip(keys, levels)}
    conditions.update(slip10=state.slip[k] >= 1.e-8, travelDc=state.travel[k] >= Dc)
    return row, conditions


def source(folder, parents, name):
    # A prior 16 us parent has a complete native history at its own cadence.
    if read(folder/"start.npz")[1].time:
        yield from sorted((parents/name).glob("step*.npz"))
    yield from sorted(folder.glob("step*.npz"))


def stats(folder, parents):
    o, N, S, steps, name = unpack(folder.name)
    sites = locations(o)
    incoming = State.initial(o)
    preexisting = bool(read(folder/"start.npz")[1].time)
    energy = reconstruct(o, incoming)
    initial = energy["fracture"]
    pressure = N*1.e6
    friction, radiation = np.zeros((2, o.ns), np.longdouble)
    observed, profiles, history, ramps, opening, peaks, line_work = [], [], [], [], {}, [], []
    prior_rows, matched_slip = {}, []
    records = iter(table(folder/"audit.csv")[1::2])
    wall = defect = 0.
    for file in [None, *source(folder, parents, name)]:
        if file is None:
            end = incoming
        else:
            mid, end = read(file)
            dt = end.time-incoming.time
            du = mid.V*dt
            friction += (mid.f-eta*mid.V)*du
            radiation += eta*mid.V*du
            if file.parent == folder:
                row = next(records)
                assert abs(float(row["clock"])-end.time) < 1.e-17
                wall += float(row["wall"])
                defect += float(row["defect"])
            if end.time > 16.0000001e-6:
                a = (end.V-incoming.V)/dt
                k = int(np.argmax(a))
                X, Y, Z = (argument(pressure, state) for state in (incoming, mid, end))
                excursion = abs(Y-X)+abs(Z-Y)
                peaks.append(dict(step=int(file.stem[4:]), start=incoming.time, stop=end.time,
                                  station=k, x=o.s[k]/ell, acceleration=a[k], V0=incoming.V[k],
                                  V1=end.V[k], travel=end.travel[k], maximum=peak(excursion),
                                  excursion=excursion[k], speed=peak(mid.V), ratio=peak(du)/(2*Dc)))
        shape = np.asarray(end.d, float).reshape(o.shape)
        lengths = axes(o, end.d)
        us = end.time*1.e6
        for target in (45, 55, 65, 70):
            if incoming.slip[0] < target*1.e-6 <= end.slip[0]:
                for state in (incoming, end):
                    matched_slip.append(dict(target_um=target, time=state.time,
                                             slip=state.slip[0], **axes(o, state.d)))
        matched = round(us) in clocks and abs(us-round(us)) < 1.e-8
        for key, x in sites.items():
            record, conditions = passage(o, key, x, end, shape, lengths)
            if matched:
                k = np.searchsorted(o.s/ell, x)
                record["left_station"] = o.s[k-1]/ell
                weight = (x*ell-o.s[k-1])/(o.s[k]-o.s[k-1])
                for field, samples in (("U", end.slip), ("L", end.travel), ("age", end.theta)):
                    record["matched_"+field] = (
                        samples[k-1]+weight*(samples[k]-samples[k-1])
                        if min(end.theta[k-1:k+1]) > 0 else "")
                history.append(record)
            for label, reached in conditions.items():
                if reached and (key, label) not in opening:
                    prev = prior_rows.get(key, record)
                    opening[key, label] = dict(site=key, s=x, station=record["station"],
                                              event=label, left=prev["us"], right=us,
                                              dL0=prev["minus"], dR0=prev["plus"],
                                              dL1=record["minus"], dR1=record["plus"],
                                              U0=prev["slip"], U1=record["slip"],
                                              age=record["age"])
            prior_rows[key] = record
        if matched:
            us = round(us)
            if preexisting and us in (8, 16):
                prior, = [r for r in table(baseline/"data/samples.csv")
                          if r["case"] == name and float(r["us"]) == us]
                wall, defect = float(prior["wall"]), float(prior["defect"])
            energy = reconstruct(o, end)
            check = positions(o, end.d)
            assert abs(check["outer"]-lengths["s002"]) < 1.e-9
            assert abs(check["inner"]-lengths["s020"]) < 1.e-9
            spring = o.integral(energy["H"]*energy["tau"]**2)/(2*G)
            total = lambda values: 2*(o.ds@values)
            assert abs(total(spring)-energy["spring"]) < 1.e-9
            delta = energy["fracture"]-initial
            balance = wall-energy["bulk"]-total(friction+radiation+spring)-delta
            assert abs(balance-defect) < 1.e-7, (us, balance, defect)
            active = columns(end.d, o)
            last = np.flatnonzero(active)[-1]+1
            first = last*8
            normal = np.flatnonzero(np.any(shape > 0, axis=(1, 2, 3)))[-1]+1
            assert last < o.nx and normal < o.ny
            observed.append(dict(us=us, edge=o.edge, support=last*o.x.h/ell, core=shape[0, 0, 0, 0],
                                 peak=max(end.d), coreU=end.slip[0], core_age=end.theta[0],
                                 s_gap=(o.nx-last)*o.x.h/ell, r_gap=(o.ny-normal)*o.y.h/ell,
                                 virgin=min(energy["phase"].reshape(o.shape)[:, last:].ravel())/o.scale,
                                 exterior=min(energy["phase"][~o.allowed])/o.scale,
                                 bulk=energy["bulk"], spring=energy["spring"], AT1=delta,
                                 wall=wall, friction=total(friction), radiation=total(radiation),
                                 defect=defect, **lengths))
            for x in sorted(set((0., 1., 1.5, 2., 1.5+o.length, 1.75+o.length, *sites.values()))):
                profiles.append(wake(o, shape, x, us))
            if us in field_times:
                for j in range(first):
                    line_work.append(dict(us=us, station=j, s=o.s[j]/ell, ds=o.ds[j],
                                          U=end.slip[j], L=end.travel[j], age=end.theta[j],
                                          V=end.V[j], friction=friction[j], radiation=radiation[j],
                                          spring=spring[j], birth=end.birth[j]))
                np.savez_compressed(folder/f"field{us}", d=shape)
        incoming = end
    assert [r["us"] for r in observed] == [t for t in clocks if t <= us+1.e-8]
    assert next(records, None) is None
    assert us == 40 or (folder/"failed.npz").is_file()
    for key, x in sites.items():
        idx = np.searchsorted(o.s/ell, x)
        birth = end.birth[idx]
        for label in (*keys, "slip10", "travelDc"):
            item = opening.get((key, label))
            if item is None:
                item = dict.fromkeys(next(iter(opening.values()), dict(
                    site="", s="", station="", event="", left="", right="", dL0="", dR0="",
                    dL1="", dR1="", U0="", U1="", age="")), "")
                item.update(site=key, s=x, station=o.s[idx]/ell, event=label)
            item["birth"] = birth if np.isfinite(birth) else ""
            ramps.append(item)
    for key, data in (("axes", observed), ("wake", profiles), ("traces", history),
                      ("passages", ramps), ("stations", line_work), ("rates", peaks)):
        save(folder/(key+".csv"), data)
    if matched_slip:
        save(folder/"matched.csv", matched_slip)


if __name__ == "__main__":
    for directory in sys.argv[2:]:
        stats(Path(directory), Path(sys.argv[1]))
        print(directory, flush=True)
