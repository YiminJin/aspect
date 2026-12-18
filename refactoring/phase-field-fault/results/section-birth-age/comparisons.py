"""Reduce complete age triplets with identical discretization and registration."""
from collections import defaultdict
import csv
from pathlib import Path
import sys

from intervals import amplitudes, fronts, compare, sign_test, wall_interval

walls = (("6x4", "8x4"), ("6x4", "6x6"), ("9x8", "12x8"))
energy = ("bulk", "spring", "AT1", "friction", "radiation", "wall", "defect")
local = tuple(k+s for s in ("150", "175", "225") for k in
              ("theta", "B", "Q", "V", "L", "resistance", "minus", "plus",
               "minus002", "plus002", "minus020", "plus020"))
fields = (*amplitudes, *fronts, "alternative", "core", "hold", *energy, *local)


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def write(name, rows):
    if not rows:
        return
    with (output/(name+".csv")).open("w") as stream:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        writer = csv.DictWriter(stream, keys, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: format(v, ".12g") if isinstance(v, float) else v for k,v in row.items()})


def percentage(field, delta, reference):
    if field == "defect" or abs(reference) < 1.e-12:
        return None
    if field.startswith(("L", "point", "mean", "alternative", "core")) and abs(reference) < 1.e-8:
        return None
    return 100*delta/reference


def practical(field, delta, percent):
    if field in (*fronts, "D002", "D020") or field.startswith(("minus0", "plus0")):
        return int(abs(delta) > .05)
    if field in amplitudes and percent is not None:
        return int(abs(percent) > 2)


def metadata(name):
    key, _, value = name.split("_")
    _, n, _, _, q, w, h, shift, _, _ = map(int, key.split("-"))
    return f"{w}x{h}", (n, shift, q), float(value[5:])


def gather():
    files = defaultdict(list)
    series, paths = {}, defaultdict(dict)
    for f in sorted((root/"checks").glob("*/audit.csv")):
        name = f.parent.name
        box, grid, age = metadata(name)
        meta = dict(case=name, box=box, n=grid[0], shift=grid[1], factor=grid[2], age=age)
        for source in sorted(f.parent.glob("*.csv")):
            if source.stem == "brackets":
                continue  # Independent probes include the original values from both sides.
            rows = read(source)
            # Reserve n for mesh density in the combined export.
            if source.stem == "components":
                for row in rows:
                    row["subdivisions"] = row.pop("n")
            if source.stem == "knots":
                paths[box][grid, age] = rows
            if source.stem == "markers":
                points = {r["tag"]: {k:float(v) for k,v in r.items() if v and k!="tag"} for r in rows}
                series[box, grid, age] = points
                if "u60" in points and "u70" in points:
                    a, b = points["u60"], points["u70"]
                    change = {k:b[k]-a[k] for k in fields if k in a and k in b}
                    for level in ("002", "020"):
                        change["D"+level] = change["s"+level]-change["r"+level]
                    assert abs(change["wall"]) < 1.e-8
                    points["increment"] = change
                    files["increments"].append(dict(**meta, **change))
            name_out = "brackets" if source.stem == "probes" else source.stem
            files[name_out].extend(dict(r, **meta) for r in rows)
    for name, rows in files.items():
        write(name, rows)
    write("interval", [row for box in sorted(paths) for row in compare(box, paths[box])])
    write("wall_interval", [row for start, end in walls if start in paths and end in paths
                            for row in wall_interval(paths, start, end)])
    return series


def contrasts(data):
    paired, interactions, tests, replay = [], [], [], []
    decisions = defaultdict(list)
    for (box, grid, age), points in data.items():
        if age == 1:
            continue
        control = data[box, grid, 1.]
        for tag, values in points.items():
            if tag not in control:
                continue
            for field in (*fields, "D002", "D020"):
                if field not in values or field not in control[tag]:
                    continue
                y, ref = values[field], control[tag][field]
                delta = y-ref
                pct = percentage(field, delta, ref)
                meta = dict(n=grid[0], shift=grid[1], factor=grid[2], age=age, tag=tag, field=field)
                paired.append(dict(box=box, **meta, control=ref, perturbed=y, C=delta,
                                   percent=pct, exceeds=practical(field, delta, pct)))
                decisions[box, age, tag, field].append((grid, delta))
                if field.startswith("resistance") and tag != "increment":
                    key = ("direct_low" if age < 1 else "direct_high")+field[-3:]
                    if key in control[tag]:
                        direct = control[tag][key]
                        replay.append(dict(box=box, **meta, direct=direct, coupled=delta,
                                           difference=delta-direct))
                for small, large in walls:
                    if small != box or (large, grid, age) not in data:
                        continue
                    upper = data[large, grid, age].get(tag, {})
                    unit = data[large, grid, 1.].get(tag, {})
                    if field not in upper or field not in unit:
                        continue
                    other = upper[field]-unit[field]
                    percent = percentage(field, other, unit[field])
                    difference = percent-pct if pct is not None and percent is not None else None
                    interactions.append(dict(start=box, end=large, **meta, first=delta, second=other,
                                             interaction=other-delta, percentage_points=difference))
                    decisions[box+"_"+large, age, tag, field].append((grid, other-delta))
    for (group, age, tag, field), samples in decisions.items():
        grids = len({grid[0] for grid,v in samples})
        values = [v for grid,v in samples]
        lo, hi = min(values), max(values)
        tests.append(dict(group=group, age=age, tag=tag, field=field, count=len(values), grids=grids,
                          low=lo, high=hi, minimum=min(map(abs,values)), twice=2*(hi-lo),
                          sign=sign_test(lo, hi, grids)))
    for name, rows in (("effects", paired), ("interactions", interactions),
                       ("signs", tests), ("replay", replay)):
        write(name, rows)


def convergence(data):
    changes, ranges, directions = [], [], []
    for (box, (n, s, q), age), points in data.items():
        for tag, values in points.items():
            if tag not in ("u60","u65","u70","increment","h24","h32"):
                continue
            alternatives = [("mesh",(n+1,s,q),tag), ("alignment",(n,2,q),tag),
                            ("time",(n,s,2),tag)]
            if tag == "u70":
                alternatives.extend([("fixed",(n,s,q),"x70"), ("shortened",(n,s,q),"short70")])
            for kind, grid, match in alternatives:
                if grid == (n,s,q) and match == tag:
                    continue
                other = data.get((box,grid,age),{}).get(match,{})
                for field in (*amplitudes, *fronts, "D002","D020","theta225","resistance225","hold"):
                    if field not in values or field not in other:
                        continue
                    def change(k):
                        return data[box,grid,k][match][field]-data[box,(n,s,q),k][tag][field]
                    delta = change(age)
                    changes.append(dict(box=box, n=n, shift=s, factor=q, age=age, tag=tag, field=field,
                                        kind=kind, change=delta, percent=percentage(field,delta,other[field]),
                                        paired_change=delta-change(1.)))
            if (n,s,q) != (3,0,1):
                continue
            repeats = [p[tag] for (g,m,k),p in data.items() if g==box and k==age and tag in p]
            for field in (*amplitudes, *fronts, "D002", "D020", "theta225", "resistance225", "hold",
                          "minus020225", "plus020225", "minus002225", "plus002225"):
                samples = [r[field] for r in repeats if field in r]
                if not samples:
                    continue
                lo, hi = min(samples), max(samples)
                pct = percentage(field, hi-lo, lo) if lo > 0 else None
                ranges.append(dict(box=box, age=age, tag=tag, field=field, count=len(samples),
                                   low=lo, high=hi, spread=hi-lo, percent=pct,
                                   exceeds=practical(field,hi-lo,pct)))
                if field in ("D002","D020"):
                    threshold = 2*max(.05, hi-lo)
                    directions.append(dict(box=box, age=age, level=field, minimum=lo,
                                           spread=hi-lo, threshold=threshold,
                                           passes=int(lo > threshold) if len(samples)>1 else None))
    write("sensitivity", changes)
    write("ranges", ranges)
    write("direction", directions)


def pilot(data):
    rows = []
    for k, ref in ((.1,(30.7303,4.40110,4.65765,108.333,2.45342,4.97374,2.06831)),
                   (1.,(30.9147,4.10124,4.36070,101.941,2.42970,5.21322,1.97688)),
                   (10.,(31.1022,3.80082,4.06314,95.456,2.40563,5.45250,1.87648))):
        p = data["6x4",(3,0,1),k]
        y = p["u70"]
        for field, scale, value in zip(("hold","point","mean","gain","s020","resistance225","increment"),
                                       (1.e6,1.e6,1.e6,1.e6,1,1.e-6,1.e6),ref):
            measured = scale*(p["increment"]["point"] if field=="increment" else y[field])
            rows.append(dict(age=k, field=field, reference=value, observed=measured,
                             absolute=abs(measured-value), scaled=abs(measured/value-1)))
    write("pilot",rows)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    output = root/"data"
    data = gather()
    contrasts(data)
    convergence(data)
    pilot(data)
    print(len(data), "paths")
