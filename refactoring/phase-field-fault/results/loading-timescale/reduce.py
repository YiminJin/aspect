"""Assemble portable tables from native case reductions. No integration here."""
from collections import defaultdict
from csv import DictReader
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

from loading import Case, prior, save, read, restore, reconstruct, peak, G, b as aging_b, Dc, history
from hold import table, ell
from diagnose import exact_row
from differences import paired, same_mesh, mesh, values
from snapshot_fields import keys, milestones
from coupled import eta

windows = [("f0", "h0"), ("f5000", "h0"), ("f7500", "h0"), ("f8750", "h0"),
           ("f9375", "h0"), ("f5000", "f7500"), ("f7500", "f8750"), ("f8750", "f9375")]
windows += [(f"h{a}", f"h{b}") for a, b in ((0, 8), (8, 20), (20, 32), (0, 16),
            (0, 32), (4, 16), (8, 16), (8, 32), (12, 24), (14, 26), (16, 28), (24, 32))]
windows += [(f"u{a}", f"u{b}") for a, b in zip(milestones, milestones[1:])]
windows += [("u45", "u70"), ("u55", "u70"), ("u45", "u65")]


def numeric(row):
    result = {}
    for k, v in row.items():
        try:
            result[k] = v if k == "event" else float(v)
        except ValueError:
            result[k] = v
    return result


def write(out, name, rows):
    def compact(value):
        if isinstance(value, (float, np.floating)):
            # Localized brackets can be much narrower than the nominal time resolution.
            precision = 17 if name in ("events", "rows", "independent", "blocked", "failures") else 12
            return format(value, f".{precision}g")
        return value
    if rows:
        save(out/(name+".csv"), [{k: compact(v) for k, v in row.items()} for row in rows])


def original(out, main, records):
    """Fresh 8 µs case versus every old common marker and time."""
    key = "3-0-6-82-64-6-4-0"
    rows = []
    for row in table(prior/"data/axes.csv"):
        if row["case"] == key:
            us = int(row["us"])
            tag = "f0" if us == 0 else f"h{us-8}"
            current = main[tag]
            for field in ("coreU", "core_age", "s002", "s020", "r002", "r020",
                          "bulk", "spring", "AT1", "friction", "radiation"):
                expected = float(row[field])
                actual = current[field]
                assert abs(expected-actual) < 2.e-8*max(abs(expected), 1.e-10), (us, field)
                rows.append(dict(test=tag, field=field, old=expected, new=actual))
    targets = {(r["site"], r["event"]): r for r in records if r["case"] == Case(8).name}
    for row in table(prior/"data/passages.csv"):
        if row["case"] == key:
            current = targets[row["site"], row["event"]]
            for side in ("left", "right"):
                x = float(row[side])*1.e-6 if row[side] else ""
                y = current[side]
                assert x == y or abs(x-y) < 1.e-12
                rows.append(dict(test=row["site"]+"_"+row["event"], field=side, old=x, new=y))
    write(out, "reference", rows)


def pilot(root, out, data, errors):
    """Compare both orders of interpolation used in the review material."""
    rows = []
    reference = prior.parents[1]/"Stage_18C_review.zip"
    if not reference.exists():
        return
    with ZipFile(reference) as archive:
        def records(key):
            return list(DictReader(archive.read(key+".csv").decode().splitlines()))

        for label, case in (("base", Case(8)), ("pilot4", Case(80)), ("pilot8", Case(80, refinement=2))):
            if case not in data:
                continue
            samples = table(root/"measures"/case.name/"history.csv")
            for row in records("rate-comparison"):
                if row["case"] != label:
                    continue
                tag = row["match"].replace("hold", "h").replace("slip", "u")
                record = data[case][tag]
                for key in ("s020", "r020", "s002", "r002"):
                    value = record[key]
                    if tag.startswith("u"):
                        j = int(record["step"])
                        a, b = (float(samples[n][key]) for n in (j-1, j))
                        value = a+(b-a)*record["weight"]
                    expected = float(row[key])
                    rows.append(dict(case=case.name, tag=tag, field=key, pilot=expected,
                                     like_pilot=value, delta=value-expected, native=record[key]))
        for row in records("field-matching"):
            first = Case(8) if row["pair"] == "8 vs 80 us" else Case(80)
            for error in errors:
                key = error["field"]
                if (error["first"] == first.name and error["second"] == Case(80, refinement=2).name
                        and error["tag"] == "u"+str(int(float(row["target_um"])))
                        and key in ("d", "U", "theta") and error["region"] == "all"):
                    name = ("slip" if key == "U" else key)+"_relL2"
                    value = error["rel"]
                    expected = float(row[name])
                    rows.append(dict(case=first.name, tag=error["tag"], field=name, pilot=expected,
                                     like_pilot=value, delta=value-expected, native=value))
    write(out, "pilot", rows)


def contrasts(data, out):
    direction, energy = [], []
    grouped = defaultdict(dict)
    for case, snapshots in data.items():
        for start, end in windows:
            if start not in snapshots or end not in snapshots:
                continue
            a, b = snapshots[start], snapshots[end]
            meta = dict(case=case.name, start=start, end=end, t0=a["time"], t1=b["time"],
                        S0=a["shear"], S1=b["shear"])
            for key in keys:
                ds, dr = (b[axis+key]-a[axis+key] for axis in "sr")
                direction.append(dict(**meta, level=key, ds=ds, dr=dr, D=ds-dr))
                if case.peak_MPa == 82 and case.pressure_MPa == 6 and not case.length:
                    grouped[case.ramp_us, start, end, key][case] = ds-dr
            if "bulk" in a:
                changes = {k: b[k]-a[k] for k in
                           ("wall", "bulk", "spring", "AT1", "friction", "radiation", "defect", "coreU")}
                energy.append(dict(**meta, **changes))
    results = []
    for (T, start, end, key), D in grouped.items():
        if Case(T) not in D:
            continue
        vals = [D.get(Case(T, n, refinement=r, shift=k))
                for n, r, k in ((3, 1, 0), (3, 2, 0), (4, 1, 0), (4, 2, 0), (4, 1, 2))]
        def spread(*pairs):
            return max((abs(vals[i]-vals[j]) for i, j in pairs
                        if vals[i] is not None and vals[j] is not None), default=None)
        temporal = spread((0, 1), (2, 3))
        mesh_change = spread((0, 2), (1, 3))
        alignment = spread((2, 4))
        empirical = max(.05, temporal or 0., mesh_change or 0., alignment or 0., spread((0, 4)) or 0.)
        worst = min(x for x in vals if x is not None)
        results.append(dict(T=T, start=start, end=end, level=key, grid3=vals[0], halved=vals[1],
                            grid4=vals[2], shifted=vals[4], time=temporal, mesh=mesh_change,
                            alignment=alignment, bound=empirical, minimum=worst,
                            excess=worst-2*empirical, large=D.get(Case(T, width=8, height=6)),
                            complete=int(None not in (temporal, mesh_change, alignment))))
    write(out, "direction", direction)
    write(out, "distinction", results)
    write(out, "energy", energy)


def rise_time(case, rates):
    """First held upward crossings, measured independently on both clocks."""
    scale = 2*ell*eta/G
    for field in ("core_mid", "core_end"):
        seconds = np.array([(r["old"]+r["t"])/2 if field == "core_mid" else r["t"] for r in rates])
        v = np.array([r[field] for r in rates])
        crossings = {}
        for level in (2, 3):
            indices = np.where((seconds[:-1] >= case.T-1.e-16) &
                               (v[:-1] < level) & (v[1:] >= level))[0]
            if len(indices):
                i = indices[0]
                w = (level-v[i])/(v[i+1]-v[i])
                crossings[level] = (seconds[i], seconds[i+1],
                                    seconds[i]+w*(seconds[i+1]-seconds[i]), len(indices))
        if len(crossings) == 2:
            x, y = crossings[2], crossings[3]
            dt = y[2]-x[2]
            if dt > 0:
                yield dict(case=case.name, speed=field, a0=x[0], a1=x[1], b0=y[0], b1=y[1],
                           count2=x[3], count3=y[3], dt=dt, rise_ell=dt/scale, T_ell=case.T/scale,
                           rise_strike=dt/scale/case.width, rise_normal=dt/scale/case.height)


def halving(data, profiles):
    stations = {(r["case"], r["tag"], r["s"]): r for r in profiles}
    for T in (8, 80, 800):
        a, b = Case(T), Case(T, refinement=2)
        if a not in data or b not in data:
            continue
        for tag, ref in data[b].items():
            if tag not in data[a] or tag.startswith("u") or tag == "f0":
                continue
            for x in ("slab", .25, 1.5, 2.25, 2.4):
                if x == "slab":
                    left, right = data[a][tag], ref
                    keys = ("coreU", "core_age", "s002", "s020", "r002", "r020",
                            "AT1", "friction", "radiation", "spring", "wall")
                else:
                    left, right = (stations[c.name, tag, x] for c in (a, b))
                    if left["U"] == "" or right["U"] == "" or min(left["U"], right["U"]) < 1.e-8:
                        continue
                    keys = ("U", "L", "theta", "spring")
                for key in keys:
                    change = left[key]-right[key]
                    yield dict(T=T, tag=tag, time=ref["time"], site=x, field=key,
                               coarse=left[key], halved=right[key], difference=change,
                               relative=change/right[key] if right[key] else "")


def paths(root, out):
    combined = defaultdict(list)
    snapshots = {}
    for check in sorted((root/"measures").glob("*/checks.csv")):
        folder = check.parent
        case = Case.parse(folder.name)
        work = history(root, case)
        main = case.grid == 3 and case.width == 6 and case.peak_MPa == 82 and case.pressure_MPa == 6
        seed_comparison = case.grid == 3 and case.width == 14 and not case.shift
        snapshots[case] = {}
        for name in ("checks", "clocks", "matched", "profiles", "passages", "seed", "direct", "local", "history"):
            file = folder/(name+".csv")
            if not file.exists():
                continue
            rows = table(file)
            for index, raw in enumerate(rows):
                if name == "history":
                    keep = index % 8 == 0 or index == len(rows)-1 or abs(float(raw["time"])-case.T) <= 1.e-16
                    if not keep or not (main or seed_comparison):
                        continue
                row = numeric(raw)
                if name in ("clocks", "matched"):
                    snapshots[case][raw["tag"]] = row
                if name == "profiles" and float(row["s"]) not in (0., .25, 1., 1.5, 1.75, 2., 2.25, 2.4, 2.5):
                    continue
                combined[name].append({**row, "case": case.name})
        rates = list(map(numeric, table(folder/"rates.csv")))
        combined["rise"].extend(rise_time(case, rates))
        for label, a, b in (("ramp", 0., case.T), ("hold", case.T, np.inf)):
            region = [r for r in rates if a+1.e-16 < r["t"] <= b+1.e-16]
            if not region:
                continue
            for field in ("accel", "core_mid", "max_mid", "max_end", "excursion", "moving"):
                row = max(region, key=lambda r: r[field])
                combined["rates"].append(dict(case=case.name, branch=label, maximum=field, **row))
        if not work.is_dir():
            continue
        for name in ("cost", "events", "retries", "rows", "independent"):
            file = work/(name+".csv")
            if name == "independent":
                file = root/"work"/case.name/"independent.csv"
            if file.exists():
                for row in table(file):
                    item = dict(**numeric(row))
                    item["case"] = case.name
                    combined[name].append(item)
        if (work/"stop.csv").exists():
            o = mesh(case)
            parent, _, _ = restore(case, work/"failed_parent.npz")
            mid, end = read(work/"failed.npz")
            for tag, state in (("parent", parent), ("mid", mid), ("end", end)):
                terms = reconstruct(o, state)
                idx = np.argmin(np.where(o.allowed, np.inf, terms["phase"]))
                i, j, r, s = np.unravel_index(idx, o.shape)
                weak = peak(o.integral(terms["H"]))*case.pressure_MPa*1.e6*aging_b/(G*Dc)
                combined["failures"].append(dict(case=case.name, stage=tag, time=state.time,
                    shear=state.shear, row=idx, x=(j+s/2)*o.x.h/ell, y=(i+r/2)*o.y.h/ell,
                    margin=terms["phase"][idx]/o.scale, independent=exact_row(o, state, idx)["exact"],
                    U=state.slip[0], weak=weak, cause=table(work/"stop.csv")[0]["cause"]))
    for key, rows in combined.items():
        write(out, key, rows)
    original(out, snapshots[Case(8)], combined["passages"])
    write(out, "halving", list(halving(snapshots, combined["profiles"])))
    contrasts(snapshots, out)
    errors = list(same_mesh(root, snapshots))
    write(out, "differences", errors)
    pilot(root, out, snapshots, errors)
    write(out, "paired", list(paired(root, snapshots)))
    return snapshots


def field_samples(root, out):
    """Uniform pixel centers for plotting only. Preserve DG jumps."""
    arrays = {}
    z = (np.arange(16)+.5)/16
    P = np.c_[(1-z)**2, 2*z*(1-z), z*z]
    for T in (8, 80, 800):
        case = Case(T, refinement=2)
        o = mesh(case)
        for tag, key in (("f0", "initial"), ("h16", f"h{T}"), ("u70", f"u{T}")):
            coeff = values(root, case, tag)["d"].astype(float).reshape(o.shape)
            image = (P@coeff@P.T).transpose(0, 2, 1, 3).reshape(16*o.ny, -1)
            if key in arrays:
                assert np.array_equal(arrays[key], image)
            arrays[key] = image
    np.savez_compressed(out/"fields.npz", **arrays)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    paths(root, root/"data")
    field_samples(root, root/"data")
