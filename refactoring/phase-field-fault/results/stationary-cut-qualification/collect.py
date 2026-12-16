"""Reduce scratch output to the tables used in the report and figure."""
import csv
from pathlib import Path
import sys

import numpy as np
from scipy.sparse.linalg import splu
from model import normals, mixed_problem, F, c
from study import here, ref, probes, peak, selected, D

dest = here/"data"
meshes = (16, 24, 32, 40, 48, 56, 64, 80)


def read(folder, name):
    with (folder/f"{name}.csv").open() as stream:
        return list(csv.DictReader(stream))


def write(name, rows):
    ref.table(dest/f"{name}.csv", rows)


def column(rows, name):
    return np.array([float(row[name]) for row in rows])


def points(folder, split):
    rows = [row for row in read(folder, "probes") if row["clock"] == str(split)]
    np.testing.assert_allclose(column(rows, "s"), probes, atol=1.e-15)
    return np.array([column(rows, field) for field in ("slip_um", "age_s", "density_J_m2")])


def intact(n):
    """First term of the locked elasticity solve, before applying the
    band stiffness correction. Use precisely the same loading and Bp.
    """
    band = ref.Band(n, 30)
    matrix, load, ids, free = mixed_problem(band)
    grad, integral = normals(band, ids, free, probes)[-2:]
    u = splu(matrix).solve(ref.beta(4*D)*load)
    return F*(integral@(grad@u))/c


def rms(x):
    return np.sqrt(np.mean(x*x))


def localize(root):
    fields, summary, stations = [], [], []
    s = abs(probes)
    zones = dict(patch=s <= .1, flank=(s > .1) & (s <= .30), tip=s > .30)
    for n in meshes:
        folder = root/f"{n}q4"
        locked = column(read(folder, "loading"), "reaction_MPa")
        first = intact(n)
        shear = np.array([column(read(folder, "normal"), f"gamma{i}") for i in range(12)]).T
        slip, age, density = points(folder, 32)
        trace = np.load(folder/"32.npy")
        at_peak = trace[trace[:, 0] == 8*D][0]
        np.testing.assert_allclose(trace[-1, 6:19], slip[selected], atol=1.e-13, rtol=0)
        np.testing.assert_allclose(trace[-1, 19:32], age[selected], atol=1.e-13, rtol=0)
        for j, i in enumerate(np.flatnonzero(selected)):
            stations.append(dict(n=n, s=probes[i], slip8_um=at_peak[6+j], age8_s=at_peak[19+j],
                                 rate8_um_s=at_peak[32+j], slip13_um=slip[i], age13_s=age[i]))
        for i, x in enumerate(probes):
            fields.append(dict(n=n, s=x, intact_MPa=first[i], locked_MPa=locked[i],
                               outer_microstrain=shear[i, [0, -1]].mean(),
                               inner_microstrain=shear[i, 1:-1].mean(),
                               slip_um=slip[i], age_s=age[i], density_J_m2=density[i]))
        if n == 16:
            initial = (first, locked, shear, density)
        comparisons = [(previous_n, previous)] if n > 16 else []
        if n > 24:
            comparisons.append((16, initial))
        for prior, values in comparisons:
            a, b, g, w = values
            change = shear-g
            for region, mask in zones.items():
                diff = change[mask]
                edge = diff[:, [0, -1]]
                total = (locked-b)[mask]
                smooth = (first-a)[mask]
                summary.append(dict(start=prior, end=n, region=region,
                                    rms_intact_MPa=rms(smooth), rms_locked_MPa=rms(total),
                                    rms_correction_MPa=rms(total-smooth),
                                    mean_locked_MPa=total.mean(), max_locked_MPa=peak(total),
                                    edge_fraction=(edge**2).sum()/(diff**2).sum(),
                                    edge_MPa=edge.mean()*F*.125/(6*c),
                                    inner_MPa=diff[:, 1:-1].mean()*F*.125*5/(6*c),
                                    abs_density_fraction=abs(density-w)[mask].sum()/abs(density-w).sum(),
                                    signed_density_J_m=.005*(density-w)[mask].sum()))
        previous_n, previous = n, (first, locked, shear, density)
    write("stations", stations)
    write("profiles", fields)
    write("location", summary)


def reduced(root):
    folders = sorted(root.glob("[0-9]*q[48]"))
    groups = {}
    for name in ("runs", "phases", "cost"):
        rows = [row for folder in folders for row in read(folder, name)]
        if name != "cost":
            rows += read(root, name)
        groups[name] = rows
        write("reduced_cost" if name == "cost" else name, rows)
    runs = {(int(r["n"]), int(r["order"]), r["clock"]): r for r in groups["runs"]}
    for supplied in read(dest, "supplied"):
        key = int(supplied["N"]), 8, supplied["clock"].removeprefix("D/")
        row = runs[key]
        assert abs(float(row["work"])-float(supplied["work_J_per_m"])) < 1.e-8
        assert abs(float(row["max_slip_um"])-float(supplied["sampled_max_abs_final_slip_um"])) < 1.e-8
    rules = []
    for n, order, clock in runs:
        if order != 8 or (n, 4, clock) not in runs:
            continue
        a, b = (runs[n, q, clock] for q in (4, 8))
        error = abs(points(root/f"{n}q4", clock)-points(root/f"{n}q8", clock))
        rules.append(dict(n=n, clock=clock, work_J_m=abs(float(a["work"])-float(b["work"])),
                          sampled_um=abs(float(a["max_slip_um"])-float(b["max_slip_um"])),
                          probe_um=peak(error[0]), probe_s=peak(error[1]), density_J_m2=peak(error[2])))
    write("integration", rules)
    write("time", read(root, "time"))
    # Retain adaptive samples, the approach to 8D and regular quarter-D output.
    write("trace", [r for r in read(root, "trace") if r["n"] == "16" and
                    (r["clock"] in ("serial", "N16-D1", "N16-D4", "8", "32", "128"))])


def simulator(root):
    cases = sorted(root.glob("N*-D*"))
    for name in ("cost", "errors"):
        write(name, [row for case in cases for row in read(case, name)])
    attempts, checks = [], []
    for case in cases:
        rows = read(case, "rows")
        storage = read(case, "storage")
        assert len(rows) == len(storage)
        for row, energy in zip(rows, storage):
            assert row["attempt"] == energy["attempt"]
            keys = "case attempt end dt veto ratio work storage midpoint_m endpoint_m energy_J_m".split()
            attempts.append(dict(**{k: row[k] for k in keys}, signed_raw_J_m=energy["signed_raw_J_m"],
                                 shift_J_m=energy["shift_J_m"], with_rows_J_m=energy["with_rows_J_m"]))
        maxima = {k: peak(column(rows, k)) for k in list(rows[0])[9:]}
        misses = column(storage, "raw_J_m") >= 1.e-6
        checks.append(dict(case=case.name, raw_storage_failures=int(misses.sum()), **maxima))
        assert np.all(column(rows, "missing_segment_J_m") > column(rows, "gate_J_m"))
    write("attempts", attempts)
    write("checks", checks)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    if len(sys.argv) > 2:
        dest = Path(sys.argv[2])
        dest.mkdir()
        write("supplied", read(here/"data", "supplied"))
    simulator(root)
    reduced(root)
    localize(root)
