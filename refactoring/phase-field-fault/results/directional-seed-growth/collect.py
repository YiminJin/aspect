"""Compact reductions from the accepted native fields. All distances in ell."""
import csv
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from hold import save, table, read, ell, argument
from advance import unpack
from observe import keys, field_times

medium = "3-0-6-82-64-6-4-0"
fine = "4-0-6-82-64-6-4-0"
shifted = "4-2-6-82-64-6-4-0"
larger = "3-0-6-82-64-8-6-0"
square = "3-0-6-82-64-6-6-0"
windows = ((8, 16), (16, 28), (28, 40), (16, 40), (22, 34), (24, 36), (32, 40),
           (16, 24), (24, 28), (28, 32))


def compact(x):
    try:
        return format(float(x), ".12g")
    except ValueError:
        return x


def direction(rows, start, end, key):
    def change(axis):
        return float(rows[end][axis+key])-float(rows[start][axis+key])
    s, r = change("s"), change("r")
    return dict(start=start, end=end, level=int(key)/1000, ds=s, dr=r, D=s-r)


def uncertainty(paths):
    for start, end in windows:
        for key in keys:
            D = {case: direction(path, start, end, key)["D"] for case, path in paths.items()
                 if end in path}
            m, f, k = D[medium], D[fine], D[shifted]
            mf, ff = (D[name.replace("-64-", "-128-")] for name in (medium, fine))
            conditional = D[medium.replace("-64-", "-128-")+"-64"]
            temporal = max(abs(m-mf), abs(m-conditional), abs(f-ff))
            mesh = max(abs(m-f), abs(mf-ff))
            alignment = abs(f-k)
            bound = max(.05, temporal, mesh, alignment, abs(m-k))
            smallest = min(m, f, k, mf, ff, conditional)
            yield dict(start=start, end=end, level=int(key)/1000, time=temporal,
                       mesh=mesh, alignment=alignment, bound=bound, minimum=smallest,
                       excess=smallest-2*bound, large=D[larger], square=D[square])


def time_comparisons(paths, traces):
    """Use matched clocks and identical native stations on a fixed grid."""
    readings = {(r["case"], int(round(float(r["us"]))), r["site"]): r for r in traces}
    for base in (medium, fine):
        refined = base.replace("-64-", "-128-")
        for case in ([refined, refined+"-64"] if base == medium else [refined]):
            for us in field_times[1:]:
                for field in ("coreU", "core_age", "AT1", "spring", "friction", "radiation",
                              "s002", "s020", "r002", "r020"):
                    v, ref = (float(paths[c][us][field]) for c in (base, case))
                    yield dict(case=case, us=us, site="slab", field=field, coarse=v, refined=ref,
                               change=v-ref, fraction=(v-ref)/ref if ref else "")
                for site in ("edge", "quarter", "half", "one", "x175", "x225", "x240", "x250"):
                    pair = [readings[c, us, site] for c in (base, case)]
                    assert pair[0]["station"] == pair[1]["station"]
                    for field in ("travel", "age"):
                        v, ref = (float(r[field]) for r in pair)
                        live = all(float(r["age"]) > 0 for r in pair)
                        resolved = min(float(r["travel"]) for r in pair) >= 1.e-8
                        yield dict(case=case, us=us, site=site, field=field, coarse=v, refined=ref,
                                   change=v-ref if live else "",
                                   fraction=(v-ref)/ref if live and resolved else "")


def summary(folder):
    stopped = (folder/"failed.npz").exists()
    stats, = table(folder/("stopped.csv" if stopped else "cost.csv"))
    records = table(folder/"audit.csv")
    stats.update(stopped=int(stopped), last=records[-1]["clock"])
    assert len(records) == 2*int(stats["accepted"])
    for k in records[0]:
        if k in ("clock", "friction", "radiation", "defect", "wall"):
            continue
        reduce = min if k in ("remote_margin", "wall_margin", "mass_min", "inactive", "dt") else max
        stats[k] = reduce(float(row[k]) for row in records)
    rates = table(folder/"rates.csv")
    q = max(rates, key=lambda x: float(x["acceleration"]))
    return dict(**stats, max_accel=q["acceleration"], accel_time=q["stop"],
                accel_dt=float(q["stop"])-float(q["start"]), accel_V0=q["V0"], accel_V1=q["V1"],
                accel_X=q["excursion"], accel_L=q["travel"],
                station=q["station"], x=q["x"], speed=max(float(v["speed"]) for v in rates),
                excursion=max(float(r["maximum"]) for r in rates),
                half_step=max(float(r["ratio"]) for r in rates))


def energy(o, fields, rows, stations):
    """No assignment of DG face energy to bins. Integrate only station quantities."""
    def vector(t, field):
        v = np.zeros(o.ns)
        for row in stations:
            if int(row["us"]) == t:
                v[int(row["station"])] = float(row[field])
        return v

    for start, end in windows[:3]+windows[-3:]:
        if end not in fields:
            continue
        def change(k):
            return float(rows[end][k])-float(rows[start][k])
        terms = {k: change(k) for k in ("wall", "bulk", "spring", "AT1", "friction", "radiation", "defect")}
        assert terms["wall"] == 0
        gain = (o.N@(fields[end]-fields[start]).ravel()).reshape(-1, o.ns)
        assert np.all(gain >= 0)
        area = o.integral(gain)
        for key in ("friction", "radiation", "spring", "L"):
            q = vector(end, key)-vector(start, key)
            if key != "L":
                assert abs(2*o.ds@q-terms[key]) < 1.e-7
            terms["outside_"+key] = 2*o.ds@np.where(o.s/ell > o.edge, q, 0.)
        total = o.ds@area
        if total:
            beyond = o.ds@np.where(o.s/ell > o.edge, area, 0.)/total
            ms = o.ds@(area*o.s**2)
            mr = o.ds@o.integral(gain*o.r[:, None]**2)
            ratio = np.sqrt(ms/mr)
        else:
            beyond = ratio = ""
        yield dict(start=start, end=end, phase_fraction=beyond, rms_ratio=ratio, **terms)


def event_tests(o, folder):
    for row in table(folder/"events.csv"):
        j, col = int(row["step"]), int(row["column"])
        lower = read(folder/f"step{j:04d}.npz")[1]
        mid, end = read(folder/f"step{j+1:04d}.npz")
        new = (end.theta > 0) & (lower.theta == 0)
        assert np.array_equal(np.flatnonzero(new), np.arange(col*8, (col+1)*8))
        assert np.all(mid.birth[new] == lower.time)
        yield dict(**row, tied=sum(new), first=mid.time, number=(mid.d.reshape(o.shape)[:, col] > 0).sum(),
                   phase=max(mid.d.reshape(o.shape)[:, col].ravel()), U=max(mid.slip[new]),
                   next_U=max(end.slip[new]), age=min(end.theta[new]))


def peak_history(root, windows):
    """Keep both the actual quadrature speed and the diagnostic endpoint inverse."""
    for row in windows:
        if row["event"] != "acceleration":
            continue
        name, split = row["case"], row["split"]
        folder = root/"local"/f"{name}_acceleration_{split}"
        index = int(max(table(root/"work"/name/"rates.csv"),
                        key=lambda r: float(r["acceleration"]))["station"])
        pressure = int(name.split("-")[2])*1.e6
        for path in sorted(folder.glob("step*.npz")):
            mid, end = read(path)
            yield dict(case=name, split=split, station=index, t_mid=mid.time, t_end=end.time,
                       V_mid=mid.V[index], V_end=end.V[index], f_mid=mid.f[index],
                       f_end=end.f[index], X_mid=argument(pressure, mid)[index],
                       X_end=argument(pressure, end)[index], age=end.theta[index], U=end.slip[index])


def pilot(paths, archive):
    with ZipFile(archive) as z:
        data = csv.DictReader(z.read("comparison.csv").decode().splitlines())
        for row in data:
            _, n, k, N, load, steps, rate, stop = row["path"].split("-")
            case = "-".join((n, k, N, load, steps, "6", "4", "0"))
            if rate == "16":
                case = case.replace("-64-", "-128-")+"-64"
            us = int(row["time_us"])
            if case not in paths or us not in paths[case]:
                continue
            reference = paths[case][us]
            error = {axis+key: float(reference[axis+key])-float(row[axis+str(int(key)/1000)])
                     for axis in ("s", "r") for key in keys[:3]}
            yield dict(case=case, path=row["path"], us=us, **error,
                       AT1=float(reference["AT1"])-float(row["AT1"]))


def reduce(root, out):
    paths, snapshots = {}, {}
    names = ("checks", "axes", "passages", "traces", "wake", "matched", "direction", "energy",
             "events", "rows", "stations")
    data = {name: [] for name in names}
    for file in sorted((root/"work").glob("*/axes.csv")):
        folder, name = file.parent, file.parent.name
        def add(key, rows):
            data[key].extend(dict(case=name, **row) for row in rows)
        o = unpack(name)[0]
        add("checks", [summary(folder)])
        axis = table(folder/"axes.csv")
        path = {int(row["us"]): row for row in axis}
        paths[name] = path
        add("axes", axis)
        add("direction", (direction(path, a, b, level) for a, b in windows if b in path for level in keys))
        add("passages", table(folder/"passages.csv"))
        if (folder/"matched.csv").exists():
            add("matched", table(folder/"matched.csv"))
        add("traces", (row for row in table(folder/"traces.csv")
                       if round(float(row["us"])) in field_times))
        add("wake", (row for row in table(folder/"wake.csv") if int(row["us"]) in field_times))
        if (folder/"events.csv").exists():
            add("events", event_tests(o, folder))
            add("rows", table(folder/"rows.csv"))
        fields = {}
        for t in field_times:
            if t not in path:
                continue
            with np.load(folder/f"field{t}.npz") as state:
                fields[t] = state["d"]
                if "-6-82-" in name:
                    snapshots[f"{name}_{t}"] = fields[t]
        stations = table(folder/"stations.csv")
        add("energy", energy(o, fields, path, stations))
        if name in (medium, larger) or ((o.length or name.startswith("2-")) and "-82-" in name):
            add("stations", stations)

    data["uncertainty"] = list(uncertainty(paths))
    data["halving"] = list(time_comparisons(paths, data["traces"]))
    archive = Path(__file__).resolve().parents[2]/"Stage_18B_review.zip"
    if archive.exists():
        data["pilot_difference"] = list(pilot(paths, archive))
    data["local"] = [row for file in sorted((root/"local").glob("*.csv")) for row in table(file)]
    data["peaks"] = list(peak_history(root, data["local"]))
    data["replays"] = [dict(window=file.parent.name, **summary_of_window(file))
                       for file in sorted((root/"local").glob("*/cost.csv"))]
    for key, records in data.items():
        if records:
            save(out/f"{key}.csv", [{k: v if k == "event" else compact(v)
                                     for k, v in row.items()} for row in records])
            print(key, len(records))
    np.savez_compressed(out/"fields.npz", **snapshots)


def summary_of_window(file):
    cost, = table(file)
    checks = table(file.parent/"audit.csv")
    assert len(checks) == 2*int(cost["accepted"])
    for key in ("ratio", "projection", "inventory", "friction_Pa", "age_error",
                "local_error", "travel_error", "weak", "identity"):
        cost[key] = max(float(row[key]) for row in checks)
    assert not any(float(row["wall"]) for row in checks)
    return cost


if __name__ == "__main__":
    reduce(*map(Path, sys.argv[1:]))
