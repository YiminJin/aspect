"""Separate symmetry-preserving changes of the two pairs of exterior walls."""
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np

from native import Case, table, save, history, Runs, archive

rectangles = {"small": ((6, 4), (8, 4), (6, 6), (8, 6)),
              "large": ((9, 6), (12, 6), (9, 8), (12, 8))}
pairs = {"W_low": (0, 1), "W_high": (2, 3), "H_low": (0, 2), "H_high": (1, 3),
         "joint": (0, 3)}
tags = ("h8", "h16", "h20", "h24", "h28", "h32", "u55", "u60", "u65", "u70")
sites = ("1.5", "1.75", "2.0", "2.1", "2.2", "2.25", "2.3", "2.4", "2.5")
lengths = ("s002", "r002", "s020", "r020", "s050", "r050", "s100", "r100")
primary = ("L225", "mean", "gain")
energies = ("wall", "bulk", "spring", "AT1", "friction", "radiation", "defect")


def write(dest, name, records):
    """Use a common schema even when a comparison is censored."""
    rows = list(records)
    if rows:
        def compact(x):
            return format(x, ".13g") if isinstance(x, (float, np.floating)) else x
        save(dest/(name+".csv"), [{k: compact(v) for k, v in row.items()} for row in rows])


def gather(runs):
    result = defaultdict(list)
    for f in sorted((runs.root/"checks").glob("*/snapshots.csv")):
        folder = f.parent
        case = Case.parse(folder.name)
        for file in sorted(folder.glob("*.csv")):
            if file.stem == "endpoints":
                continue
            for row in table(file):
                result[file.stem].append(dict(case=case.name, **{k: v for k, v in row.items()
                                                    if k != "case"}))
        if case.name in archive:
            continue
        work = history(runs.root, case)
        for k in ("cost", "events", "retries", "rows"):
            file = work/(k+".csv")
            if file.exists():
                for row in table(file):
                    assert row.pop("case", case.name) == case.name
                    result[k].append(dict(case=case.name, **row))
        failed = runs.root/"work"/case.name/"independent.csv"
        if failed.exists():
            result["rejections"].extend(table(failed))
    for key, rows in result.items():
        write(runs.root/"data", key, rows)
    return result


def values(rows):
    by_case = defaultdict(dict)
    for r in rows["snapshots"]:
        y = {k: float(r[k]) for k in (*lengths, *energies, "core", "time", "gain", "cell_travel")}
        y["mean"] = float(r["travel"])
        by_case[Case.parse(r["case"])][r["tag"]] = y
    for r in rows["sections"]:
        point = r["x"]
        if point not in (*sites, "mean"):
            continue
        y = by_case[Case.parse(r["case"])][r["tag"]]
        suffix = str(round(float(point)*100)) if point != "mean" else "mean"
        if point != "mean":
            y["L"+suffix] = float(r["L"])
        if point in ("1.5", "1.75", "2.25", "mean") and int(r["live"]):
            for field in ("theta", "B", "Q", "V", "log_mean", "friction"):
                y[field+suffix] = float(r[field])
    for r in rows["wake"]:
        y = by_case[Case.parse(r["case"])][r["tag"]]
        for trace in ("minus", "plus"):
            y["d_"+r["s"]+"_"+trace] = float(r[trace])
        for key in ("050", "100"):
            for side in ("minus", "plus"):
                width = float(r[side+key])
                if width > 0:
                    y["w"+key+"_"+r["s"]+"_"+side] = width
    for records in by_case.values():
        if "u55" in records and "u70" in records:
            a, b = records["u55"], records["u70"]
            for level in ("002", "020"):
                b["D"+level] = (b["s"+level]-a["s"+level])-(b["r"+level]-a["r"+level])
    return by_case


def location(field):
    return field in lengths or field.startswith(("w0", "D0"))


def relative_scale(field, value):
    """Exclude negligible travel, extinct survival and roundoff-scale work."""
    if field == "defect" or (field == "wall" and abs(value) < 1.e-8):
        return False
    if field.startswith("L") or field in ("mean", "cell_travel", "core"):
        return abs(value) >= 1.e-8
    if field.startswith(("B", "Q", "theta")):
        return abs(value) >= 1.e-12
    return bool(value)


def effects(group, tag):
    """Corners are 00, 10, 01, 11. Keep observed single changes if another corner stopped."""
    data = [entry.get(tag, {}) for entry in group]
    for k in sorted(set().union(*data)):
        y = [d.get(k) for d in data]
        delta = {key: y[b]-y[a] if y[a] is not None and y[b] is not None else ""
                 for key, (a, b) in pairs.items()}
        if all(v == "" for v in delta.values()):
            continue
        delta["interaction"] = delta["W_high"]-delta["W_low"] if None not in y else ""
        yield k, dict(zip(("Y00", "Y10", "Y01", "Y11"), y)), delta


def passage_changes(rows):
    """Interval differences in seconds. A censored corner contributes no time."""
    arrivals = defaultdict(dict)
    for source in ("passages", "fixed"):
        for r in rows[source]:
            if source == "passages" and (r["site"] == "one" or r["event"] not in ("002", "020")):
                continue
            if source == "fixed" and r["event"] not in ("travel10", "travelDc"):
                continue
            c = Case.parse(r["case"])
            arrivals[c][r["x"], r["event"]] = ((float(r["left"]), float(r["right"]))
                                                  if r["left"] else None)
    for name, corners in rectangles.items():
        for T, grid, factor in ((8, 3, 1), (8, 3, 2), (8, 4, 1), (800, 3, 1)):
            paths = [arrivals.get(Case(T, grid, refinement=factor, width=w, height=h))
                     for w, h in corners]
            if not all(paths):
                continue
            for key in sorted(paths[0]):
                times = [path[key] for path in paths]
                changes = {}
                for label, (a, b) in pairs.items():
                    if times[a] and times[b]:
                        changes[label] = times[b][0]-times[a][1], times[b][1]-times[a][0]
                if all(times):
                    low, high = changes["W_low"], changes["W_high"]
                    changes["interaction"] = high[0]-low[1], high[1]-low[0]
                for effect in (*pairs, "interaction"):
                    lower, upper = changes.get(effect, ("", ""))
                    yield dict(rectangle=name, T=T, grid=grid, factor=factor,
                               x=key[0], event=key[1], effect=effect, lower=lower, upper=upper)


def wall_changes(data):
    effects_table, decisions = [], []
    for name, corners in rectangles.items():
        for T in (8, 800):
            variations = defaultdict(dict)
            for grid, factor in ((3, 1), (4, 1), (3, 2), (5, 1)):
                group = [data.get(Case(T, grid, refinement=factor, width=w, height=h), {})
                         for w, h in corners]
                for tag in (*tags, "x55", "x65", "x70", "direct70"):
                    for field, y, delta in effects(group, tag):
                        meta = dict(rectangle=name, T=T, grid=grid, factor=factor, tag=tag, field=field)
                        effects_table.append(dict(**meta, **y, **delta))
                        if tag not in tags:
                            continue
                        for key, change in delta.items():
                            if change == "":
                                continue
                            origin = "Y"+("00", "10", "01", "11")[pairs.get(key, (0, 3))[0]]
                            variations[tag, field, key][grid, factor] = change, y[origin]
            for (tag, field, effect), replicas in variations.items():
                delta = [v for v, y in replicas.values()]
                spread = max(delta)-min(delta)
                smallest = min(map(abs, delta))
                grids = len({n for n, f in replicas})
                mesh = grids >= 2
                sign = "unrepeated" if not mesh else "unresolved"
                if mesh and min(delta)*max(delta) > 0 and smallest > 2*spread:
                    sign = "positive" if min(delta) > 0 else "negative"
                if ((field == "time" and tag.startswith("h")) or
                    (field == "core" and tag.startswith("u"))):
                    sign = "prescribed"
                # For an individual effect normalize by its own smaller specimen.
                # Near zero the absolute change is the only useful comparison.
                relative = [abs(v/y) for v, y in replicas.values() if relative_scale(field, y)]
                worst = max(relative) if len(relative) == len(replicas) else ""
                verdict = ""
                if mesh and location(field):
                    verdict = int(max(map(abs, delta)) <= .05)
                if mesh and field in primary and worst != "":
                    verdict = int(worst <= .02)
                decisions.append(dict(rectangle=name, T=T, tag=tag, field=field, effect=effect,
                    repeats=len(delta), grids=grids, minimum=smallest, spread=spread,
                    twice=2*spread, sign=sign, largest=max(map(abs, delta)), relative=worst,
                    amplitude_pass=verdict))
    return effects_table, decisions


def direction(data):
    grouped = defaultdict(list)
    changes = []
    for case, points in data.items():
        if not {"u55", "u70"} <= points.keys():
            continue
        for k in ("002", "020"):
            a, b = points["u55"], points["u70"]
            ds = b["s"+k]-a["s"+k]
            dr = b["r"+k]-a["r"+k]
            grouped[case.ramp_us, case.width, case.height, k].append((case, ds-dr))
            changes.append(dict(case=case.name, level=k, ds=ds, dr=dr, D=ds-dr))
    decisions = []
    for (T, W, H, k), paths in grouped.items():
        D = [v for _, v in paths]
        spread = max(D)-min(D)
        threshold = 2*max(.05, spread)
        grids = len({case.grid for case, _ in paths})
        decisions.append(dict(T=T, W=W, H=H, level=k, count=len(D), grids=grids, minimum=min(D),
                              spread=spread, threshold=threshold, excess=min(D)-threshold,
                              passes=int(min(D) > threshold) if grids > 1 else ""))
    return changes, decisions


def difference(c, d, source, tag, a, b):
    for k in sorted(a.keys() & b.keys()):
        absolute = abs(a[k]-b[k])
        finite = relative_scale(k, b[k])
        rel = absolute/abs(b[k]) if finite else ""
        passed = int(absolute <= .05) if location(k) else int(rel <= .02) if finite else ""
        yield dict(first=c.name, second=d.name, source=source, tag=tag, field=k, a=a[k], b=b[k],
                   change=b[k]-a[k], absolute=absolute, relative=rel, passes=passed)


def sensitivities(data):
    for c, records in data.items():
        for tag in tags:
            if tag not in records:
                continue
            a = records[tag]
            for source, candidate in (("time", replace(c, refinement=2)),
                                      ("mesh", replace(c, grid=c.grid+1)),
                                      ("alignment", replace(c, shift=2))):
                if candidate == c or tag not in data.get(candidate, {}):
                    continue
                yield from difference(c, candidate, source, tag, a, data[candidate][tag])
            for source, other in (("fixed center", tag.replace("u", "x")),
                                  ("shortened", "direct70" if tag == "u70" else "")):
                if tag != other and other in records:
                    yield from difference(c, c, source, tag, a, records[other])
            yield from difference(c, c, "cell quadrature", tag, {"mean": a["mean"]},
                                  {"mean": a["cell_travel"]})


def ranges(data):
    """Full observed envelope, keeping a mixed presence distinct from a small width."""
    groups = defaultdict(list)
    for c, values in data.items():
        groups[c.ramp_us, c.width, c.height].append((c, values))
    for (T, W, H), paths in groups.items():
        for tag in tags:
            fields = set().union(*(path.get(tag, {}) for _, path in paths))
            for field in sorted(fields):
                sample = {c: path[tag][field] for c, path in paths if field in path.get(tag, {})}
                low, high = min(sample.values()), max(sample.values())
                denom = min(map(abs, sample.values()))
                spread = high-low
                relative = spread/denom if relative_scale(field, denom) else ""
                grids = len({c.grid for c in sample})
                verdict = ""
                if grids > 1 and len(sample) == len(paths):
                    if location(field):
                        verdict = int(spread <= .05)
                    elif relative != "":
                        verdict = int(relative <= .02)
                yield dict(T=T, W=W, H=H, tag=tag, field=field, total=len(paths), present=len(sample),
                           grids=grids, low=low, high=high, spread=spread, relative=relative,
                           passes=verdict)


def extensions(data):
    """Fixed-aspect diagonal increments and the additional strike-wall comparison."""
    for grid in (3, 4):
        for w, h, W, H in ((6, 4, 9, 6), (9, 6, 12, 8), (12, 8, 14, 8)):
            c = Case(8, grid, width=w, height=h)
            d = Case(8, grid, width=W, height=H)
            for tag in tags:
                if tag in data.get(c, {}) and tag in data.get(d, {}):
                    yield from difference(c, d, "strike" if h == H else "diagonal", tag,
                                          data[c][tag], data[d][tag])


def energy_windows(data):
    for case, points in data.items():
        for start, end in (("h0", "h16"), ("h16", "h24"), ("h24", "h32"),
                           ("u55", "u65"), ("u65", "u70"), ("u55", "u70")):
            if not {start, end} <= points.keys():
                continue
            a, b = points[start], points[end]
            changes = {k: b[k]-a[k] for k in energies}
            held = a["time"] >= case.T-1.e-16
            if held:
                assert abs(changes["wall"]) < 1.e-8
            yield dict(case=case.name, start=start, end=end, t0=a["time"], t1=b["time"],
                       held=int(held), **changes)


def compare(runs):
    out = runs.root/"data"
    rows = gather(runs)
    data = values(rows)
    contrasts, resolution = wall_changes(data)
    changes, distinction = direction(data)
    write(out, "effects", contrasts)
    write(out, "signs", resolution)
    write(out, "arrival_changes", passage_changes(rows))
    write(out, "direction", changes)
    write(out, "distinction", distinction)
    write(out, "sensitivity", sensitivities(data))
    write(out, "resolution", ranges(data))
    write(out, "extensions", extensions(data))
    write(out, "energy", energy_windows(data))
    print(len(data), "histories,", len(contrasts), "wall contrasts")


if __name__ == "__main__":
    compare(Runs(*map(Path, sys.argv[1:])))
