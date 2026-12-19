"""Recompute all comparisons from ordinary ASPECT outputs. Requires NumPy."""
import argparse
import csv
from pathlib import Path

import numpy as np

from reference import (BOUND, C, FORCE_WORK, G, KF, MECH_WORK, S,
                       cell_scales, exact, graph, inverse, maximum, reference)


def require(ok, failure):
    if not ok:
        raise ValueError(failure)


def save(path, records):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def read_table(folder):
    with (folder/"summary").open() as f:
        return {r.pop("name"): {k: float(v) for k, v in r.items()}
                for r in csv.DictReader(f, delimiter=" ")}


def read(path):
    data = np.loadtxt(path)
    require(np.all(np.isfinite(data)), f"Nonfinite data in {path}")
    return data


def sign(name):
    return {"p": .08, "n": -.08}.get(name[0], 0.)


def rays(st, pieces, nx, alpha, arc):
    ns = st[:, 15].astype(int)
    k = np.repeat(np.arange(len(st)), ns)
    start = np.cumsum(ns)-ns
    end = start+ns-1
    cell, lo, hi = pieces.T
    require(len(k) == len(pieces) and np.all(hi > lo), "Empty or missing spans")
    require(np.array_equal(lo[start], st[:, 13]) and np.array_equal(hi[end], st[:, 14])
            and np.all((k[1:] != k[:-1]) | (lo[1:] == hi[:-1])), "Gap or overlap")
    xi = st[:, 5]
    y, p, dd = graph(xi, alpha)
    g = np.hypot(1., p)
    a, b, curvature = g*(-.25-y), g*(.25-y), dd/g**3
    length = b-a
    h = .75/nx
    center = (lo+hi)/2
    x0 = xi[k]-center*p[k]/g[k]
    y0 = y[k]+center/g[k]
    ix, iy = np.floor((x0+.375)/h), np.floor((y0+.25)/h)
    require(np.array_equal(cell, ix+nx*iy), "Wrong supporting cell")
    require(np.all(st[:, 11] > 0) and np.all(np.diff(xi) > 0), "Bad station rule")
    # Direct log quotient is ill conditioned for small curvature.
    target = length.copy()
    nz = curvature != 0
    target[nz] = np.log1p(curvature[nz]*length[nz]/(1-curvature[nz]*b[nz]))/curvature[nz]
    frame = np.column_stack((y, 1/g, p/g, -p/g, 1/g))
    return dict(frame=max(maximum(st[:, 6:11]-frame), maximum(st[:, 12]-curvature)*.5),
                limits=max(maximum(st[:, 13]-a), maximum(st[:, 14]-b))/.5,
                length=maximum(st[:, 16]-length)/.5,
                first=max(maximum(st[:, 17]-(a+b)*length/2),
                          maximum(st[:, 18]-(xi+p*y)*length),
                          maximum(st[:, 19]))/.25,
                inventory=maximum(st[:, 20]-target)/.5,
                arc=abs(st[:, 11].sum()-arc)/.75,
                min_j=float(np.minimum(1-curvature*a, 1-curvature*b).min()),
                min_span=float((hi-lo).min()))


def row_411(folder, name, actual, expected):
    x, y, u, v, xi, ws, wz, jac, w, test, stress, z = read(folder/(name+".detail")).T
    h = .75/36
    foot, p, det = inverse(x, y, .08)
    expected_test = (1-u)**2*v**2
    require(np.all((x >= -.375+9*h) & (x <= -.375+10*h)
                   & (y >= -.25+h) & (y <= -.25+2*h)), "Row 411 membership")
    unit = max(maximum((x+.375)/h-9-u), maximum((y+.25)/h-1-v))
    cosine = (1-p*p)/(1+p*p)
    error = max(unit, maximum(xi-foot), maximum(det-jac), maximum(w/(ws*wz*jac)-1),
                maximum(test-expected_test), maximum(stress-cosine),
                maximum(z-np.hypot(1, p)*(y-graph(foot, .08)[0])))
    mass = np.dot(w, test)*9/h**2
    projected = np.dot(w, test*stress**2)*9/h**2
    require(error <= 1e-11 and abs(1-(S/C)**2*projected-actual) <= 1e-11,
            "Wrong local projection, basis or scatter at row 411")
    return dict(rule=name, count=len(x), strikes=len(np.unique(xi)), local_error=error,
                area_ratio=w.sum()/h**2, test_ratio=mass, shear_square_ratio=projected,
                mean_cosine_square=projected/mass, margin=actual, reference=expected)


def physical(folder, nx):
    dofs, mesh = read(folder/"dofs"), read(folder/"mesh")
    lower, left, right, mass = read(folder/"controls")
    h, ny = .75/nx, nx*2//3
    n2 = (2*nx+1)*(2*ny+1)
    n = 2*n2+(nx+1)*(ny+1)
    size = n+nx*ny*9
    require(len(dofs) == size and len(np.unique(dofs[:, 0])) == size, "DoF count/permutation")
    require(lower > .595 and left == 1 and right == 0, "Chart or DG trace")
    x, y = np.meshgrid(np.arange(nx)*h-.375, np.arange(ny)*h-.25)
    corners = np.column_stack([a.ravel() for a in (x, y, x+h, y+h)])
    require(np.all(mesh[:, 0] == 1) and maximum(mesh[:, 1:5]-corners) < 1e-14
            and maximum(mesh[:, 5:]-h) < 1e-14, "Physical cells or faces")
    ref, _ = reference(nx, 0.)
    bulk = maximum(dofs[:n, 5]-ref["bulk"])/h
    require(bulk <= 1e-11 and maximum(dofs[n:, 5]/(KF*h*h/9)-1) <= 1e-11
            and abs(mass/(KF*h*h/9)-1) <= 1e-11, "Mixed action or Cartesian AT1 mass")
    impulse = np.repeat(np.arange(nx*ny) == nx+nx//4, 9)
    require(np.array_equal(dofs[n:, 4], impulse), "Wrong impulse")
    return dofs, mesh, bulk


def errors(nx, folder, name, summary, fixed):
    h, ny = .75/nx, 2*nx//3
    n2 = (2*nx+1)*(2*ny+1)
    n = 2*n2+(nx+1)*(ny+1)
    alpha = sign(name)
    ref, _ = reference(nx, alpha)
    st = read(folder/(name+".stations"))
    spans = read(folder/(name+".spans"))
    cells = read(folder/(name+".cells"))
    loads = read(folder/(name+".rows"))
    require(len(st) == summary["stations"] and np.dot(st[:, 15], st[:, 3]) == summary["samples"],
            f"{name} wrong number of stations/samples")
    ray = rays(st, spans, nx, alpha, ref["arc"])
    margin = 1+loads[n:]/fixed[n:, 5]
    area = cells[:, 0]/h**2-1
    masses = cells[:, 4:13]*9/h**2-1
    delta = margin-ref["margins"]
    force = (loads[:2*n2]-ref["force"])/(G*h*.001)
    require(maximum(loads[2*n2:n]) == 0., "Pressure load from shear")
    first = lambda mask: int(np.flatnonzero(mask)[0]) if mask.any() else -1
    inside = margin.reshape(ny, nx, 9)[1:-1, 1:-1]
    neg = int((inside < 0).sum())
    # Flat tangent would erase the diagonal contribution and make the
    # drive a constant times the sampled basis masses.
    wrong_tangent = maximum(ref["margins"]-(1-(S/C)**2*(1+masses.ravel())))
    missing = abs(summary["missing_R"]-ref["area"])/FORCE_WORK
    transpose = max(abs(summary["line"]-summary["area"]),
                    abs(summary["smooth_line"]-summary["smooth_area"]))/FORCE_WORK
    work = max(abs(summary["smooth_line"]-ref["line"]),
               abs(summary["smooth_area"]-ref["area"]))/FORCE_WORK
    mech = abs(summary["mechanical"]-ref["mechanical"])/MECH_WORK
    virtual = abs(loads @ fixed[:, 3]-summary["mechanical"])/MECH_WORK
    fe = max(summary[k] for k in ("position", "measure", "pressure", "basis", "shift", "spin",
                                   "shear", "extension", "gradient", "projection", "direct"))
    out = dict(nx=nx, rule=name, area_m2=cells[:, 0].sum(), area=maximum(area),
               cell_moments=maximum((cells[:, :4]-exact(nx))/h**2),
               basis=maximum(masses), impulse=maximum(cells[:, 14]-ref["cells"][:, 14])/h**2,
               signed_A=maximum(cells[:, 15]-ref["cells"][:, 15])/(.001*h**2),
               force=maximum(force), margin=maximum(delta), minimum=margin.min(), negative=neg,
               first_area=first(abs(area)>1e-10), first_basis=first(abs(masses.ravel())>1e-10),
               first_force=first(abs(force)>1e-10), first_margin=first(abs(delta)>1e-9),
               first_negative=first(margin<0), first_bound=first(margin<BOUND-1e-9),
               row411=margin[411], mechanical=mech, scatter=virtual, transpose=transpose,
               smooth=work, missing_R=missing, wrong_tangent=wrong_tangent, fe=fe, **ray)
    gates = {"geometry": max(out[k] for k in ("area", "cell_moments", "basis", "impulse", "signed_A")) <= 1e-10,
             "rays": max(ray[k] for k in ("frame", "limits", "length", "first", "inventory", "arc")) <= 1e-11,
             "FE": fe <= 1e-11, "force": out["force"] <= 1e-10,
             "margin": maximum(delta) <= 1e-9 and margin.min() >= BOUND-1e-9,
             "work": max(mech, virtual, transpose, work) <= 1e-11}
    out["failed"] = ",".join(k for k, ok in gates.items() if not ok) or "pass"
    require(ray["min_j"] > .595 and fe <= 1e-11 and virtual <= 1e-11 and transpose <= 1e-11,
            f"{name} map, scatter or transpose")
    if alpha and name.endswith("84"):
        require(missing > 1e-6 and wrong_tangent > 1e-3, "Insensitive negative controls")
    return out, (st, spans, cells, loads)


def counterexamples(nx, name, obs, data, ref):
    h = .75/nx
    cells, loads = data[2:]
    margins = 1+loads[-len(ref["margins"]):]/(KF*h*h/9)
    for label in ("first_basis", "first_margin", "first_bound", "first_negative"):
        row = obs[label]
        if row < 0:
            continue
        k, local = divmod(row, 9)
        mass = cells[k, 4+local]*9/h**2
        yield dict(nx=nx, rule=name, check=label, row=row, i=k % nx, j=k//nx,
                   ix=local % 3, iy=local//3, area_ratio=cells[k, 0]/h**2,
                   test_ratio=mass, mean_cos_sq=(1-margins[row])/((S/C)**2*mass),
                   reference_cos_sq=(1-ref["margins"][row])/(S/C)**2,
                   observed=margins[row], expected=ref["margins"][row])


def compare(nx, name, base, trial, original, other, straight=False):
    st, spans, cells, loads = base
    t, pieces, c, rows = trial
    h, ny = .75/nx, nx*2//3
    n = 2*(2*nx+1)*(2*ny+1)+(nx+1)*(ny+1)
    require(np.array_equal(st[:, :5], t[:, :5]) and np.array_equal(spans[:, 0], pieces[:, 0]),
            f"{name} point keys or support")
    require(straight or (np.array_equal(st[:, :16], t[:, :16]) and np.array_equal(spans, pieces)),
            "Geometry changed on replay")
    stations = max(maximum(st[:, 5:21]-t[:, 5:21])/.25, maximum(st[:, 21:]-t[:, 21:])/.0005,
                   maximum(spans[:, 1:]-pieces[:, 1:])/.5)
    cell = maximum((cells-c)/cell_scales(nx))
    load = max(maximum(loads[:n]-rows[:n])/(G*h*.001),
               maximum(loads[n:]-rows[n:])/(KF*h*h/9))
    work = max(abs(original[k]-other[k])/FORCE_WORK
               for k in ("line", "area", "smooth_line", "smooth_area"))
    work = max(work, abs(original["mechanical"]-other["mechanical"])/MECH_WORK)
    require(max(stations, cell, load, work) <= 1e-11, f"{nx} {name} fixed rule mismatch")
    return dict(station=stations, cell=cell, load=load, work=work)


def costs(performance, metrics):
    """Median over traversals and signs. Component times are rank maxima."""
    for nx in (36, 48):
        for ranks in (1, 2):
            for rule in ("direct", "flat", "base", "44", "54", "64", "74", "84", "63", "83", "86"):
                names = (rule,) if rule in ("direct", "flat") else ("p"+rule, "n"+rule)
                runs = [r for r in performance if r["rule"] in names and r["run"].startswith(f"{nx}-{ranks}-")]
                tests = [r for r in metrics if r["rule"] in names and r["nx"] == nx]
                times = np.array([[r[k] for k in ("build", "fe", "scatter", "reduce")] for r in runs])
                times *= 1000
                build, fe, scatter, reduce = np.median(times, axis=0)
                yield dict(nx=nx, ranks=ranks, rule=rule,
                           stations=int(runs[0]["stations"]), samples=int(runs[0]["samples"]),
                           layout_MiB=max(r["bytes"] for r in runs)/2**20,
                           peak_MiB=max(r["rss_kib"] for r in runs)/1024,
                           build_ms=build, fe_ms=fe, scatter_ms=scatter, reduce_ms=reduce,
                           total_ms=np.median(times.sum(axis=1)),
                           basis=max(r["basis"] for r in tests), force=max(r["force"] for r in tests),
                           margin=max(r["margin"] for r in tests),
                           passed=all(r["failed"] == "pass" for r in tests))


def main(root, out):
    out.mkdir(exist_ok=True, parents=True)
    metrics, diagnostics, ref_table, comparison, performance, checks = [], [], [], [], [], []
    failures, force_failures = [], []
    required = {"direct", "flat"} | {bend+rule for bend in "pn"
                                    for rule in ("base", "44", "54", "64", "74", "84", "63", "83", "86")}
    for nx in (36, 48):
        for alpha in (0., .08, -.08):
            ref, diff = reference(nx, alpha)
            require(max(diff.values()) < 1.e-12, f"Unresolved reference {nx} {alpha} {diff}")
            ref_table.append(dict(nx=nx, alpha=alpha, margin411=ref["margins"][411],
                                  arc_m=ref["arc"], work_J_m=ref["line"], **diff))
        folders = [root/f"{nx}-{ranks}-{order}" for ranks in (1, 2) for order in ("normal", "reverse")]
        tables = [read_table(f) for f in folders]
        base = folders[0]
        dofs, mesh, _ = physical(base, nx)
        require(required <= tables[0].keys(), "Missing qualification rule")
        for f, table in zip(folders, tables):
            d, m, err = physical(f, nx)
            require(np.array_equal(mesh, m) and np.array_equal(dofs[:, 1:5], d[:, 1:5])
                    and maximum(dofs[:, 5]-d[:, 5]) <= 1.e-11, "Changed physical data")
            checks.append(dict(run=f.name, cells=len(m), physical_dofs=len(d),
                               renumbered=int(np.count_nonzero(d[:, 0] != dofs[:, 0])),
                               mixed=err, mixed_repeat=maximum(dofs[:, 5]-d[:, 5])))
            require(table.keys() == tables[0].keys(), "Different rule sets")
            if "-2-" in f.name:
                require(table["p84"]["shared"] > 0, "No partition-crossing station")
            for case, record in table.items():
                require(np.isfinite(list(record.values())).all() and record["min_owned"] > 0, "Inactive rank or NaN")
                count = (record["min_owned"]+record["max_owned"]) if "-2-" in f.name else record["min_owned"]
                require(count == record["samples"], "Wrong global occupancy")
                require(max(record[key] for key in ("position", "measure", "pressure", "basis", "shift",
                                                    "spin", "shear", "extension", "gradient", "projection",
                                                    "direct")) <= 1.e-11, f"{f.name} {case} FE values")
                require(max(abs(record["area"]-record["line"]),
                            abs(record["smooth_area"]-record["smooth_line"])) <= FORCE_WORK*1.e-11,
                        f"{f.name} {case} work identity")
                require(case != "p84" or 0 < record["prefix"] < record["stations"], "Prefix skipped")
                performance.append(dict(run=f.name, rule=case, **record))
        for name, stats in tables[0].items():
            obs, data = errors(nx, base, name, stats, dofs)
            metrics.append(obs)
            if obs["failed"] != "pass":
                ref, _ = reference(nx, sign(name))
                failures.extend(counterexamples(nx, name, obs, data, ref))
                i = obs["first_force"]
                if i >= 0:
                    actual, expected = data[3][i], ref["force"][i]
                    force_failures.append(dict(nx=nx, rule=name, row=i,
                                               component=int(i >= (2*nx+1)*(4*nx//3+1)),
                                               x_m=dofs[i, 1], y_m=dofs[i, 2],
                                               actual_N_m=actual, expected_N_m=expected,
                                               error=abs(actual-expected)/(G*.001*.75/nx)))
            for f, table in zip(folders[1:], tables[1:]):
                current = tuple(read(f/(name+"."+suffix)) for suffix in ("stations", "spans", "cells", "rows"))
                defect = compare(nx, name, data, current, stats, table[name])
                comparison.append(dict(run=f.name, rule=name, **defect))
            if name == "direct":
                direct = data
            if name == "flat":
                counts = {36: (304, 29184), 48: (384, 49152)}
                require((stats["stations"], stats["samples"]) == counts[nx], "Straight counts")
                defect = compare(nx, name, direct, data, tables[0]["direct"], stats, True)
                comparison.append(dict(run=f"{nx}-straight", rule=name, **defect))
            if nx == 36 and name in ("pbase", "p84", "p64", "p44"):
                ref, _ = reference(nx, .08)
                diagnostics.append(row_411(base, name, obs["row411"], ref["margins"][411]))
            print(nx, name, obs["failed"], *(f"{obs[k]:.4g}" for k in
                  ("area", "basis", "margin", "force", "mechanical", "smooth", "inventory", "negative", "row411")))
    for file, records in [("metrics", metrics), ("row411", diagnostics), ("reference", ref_table),
                          ("repeat", comparison), ("observations", performance), ("bulk", checks),
                          ("failures", failures), ("force_failures", force_failures),
                          ("cost", list(costs(performance, metrics)))]:
        save(out/(file+".csv"), records)

    for obs in metrics:
        name = obs["rule"]
        if name in ("flat", "direct", "p64", "n64", "p74", "n74", "p84", "n84", "p86", "n86"):
            require(obs["failed"] == "pass", f"{name} failed {obs['failed']}")
        if name.endswith("base"):
            require(obs["negative"] > 0 and obs["area"] > .05, "Missing strike counterexample")
        if name[1:] in ("63", "83") or (name[1:] == "54" and obs["nx"] == 36):
            require(obs["force"] > 1.e-10, "Missing force counterexample")
        if name[1:] == "44":
            require(obs["basis"] > 1.e-10 and obs["margin"] > 1.e-9, "Missing basis counterexample")
        if obs["nx"] == 36 and name == "pbase":
            require(obs["negative"] == 336 and abs(obs["row411"]+.2001910526) < 1.e-9,
                    "Different 36 × 24 counterexample")
    print("Qualified controls and reference passed. See metrics.csv for individual candidate failures.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.root, args.out)
