"""Matched physical clocks and independent changes of numerical resolution."""
from pathlib import Path
import csv
import sys

import numpy as np

from checks import save
from experiment import reference_grid, suite

times = (.5, 1., 1.5, 2.)
cases = ("wave", "spot")
quantities = ("V", "slip", "U", "t", "traction", "q", "a", "velocity",
              "Ec", "excess", "Eb", "work", "friction")
units = ("m/s", "m", "m", "Pa", "Pa", "1/s", "1", "m/s", *("J/m2",)*5)
# Fixed reference scales across all meshes at the same width.
scales = (.30, .30, .30, 1.5, 1.5, .30, .30, .30, *(.28125,)*5)
x, dx, z, dz = reference_grid()


def rms(values, quantity, width):
    """Spatial RMS for each physical clock, scalar absolute values for energies."""
    squares = values**2
    if values.ndim == 1:
        return abs(values)
    mean = squares @ dx/8
    if values.ndim == 3:
        normal = dz*(abs(z) < width) if quantity == "traction" else dz
        mean = mean @ normal/normal.sum()
    return np.sqrt(mean)


def load(directory, case, label, law):
    with np.load(directory/f"{case}-{label}-{law}.npz") as data:
        return {k: data[k] for k in quantities}


def compare(directory, case, width, clocks, refinement, bounds):
    # At the smaller width repeat the last change of each direction with
    # the same number of cells per half-width. z64 isolates normal spacing.
    if width == .5:
        label = "fine"
        axes = dict(bulk=["bulk1", "bulk2"], line=["line1", "line2"],
                    time=["time1", "time2"], quadrature=["quad1", "quad2"])
    else:
        label = "narrow"
        axes = dict(bulk=["narrow1"], line=["narrowLine"],
                    time=["narrowTime"], quadrature=["narrowQuad"])
    reference = {law: load(directory, case, label, law) for law in ("L", "R")}
    budget = {k: {} for k in quantities}
    pairs = [(axis, a, b) for axis, levels in axes.items()
             for a, b in zip(levels, levels[1:]+[label])]
    if width == .5:
        pairs += [("normal", "fine", "z64"), ("joint", "fine", "joint")]
    for axis, a, b in pairs:
        first, last = [{law: load(directory, case, tag, law) for law in reference} for tag in (a, b)]
        for key in quantities:
            diff = {law: last[law][key]-first[law][key] for law in reference}
            change = {law: rms(value, key, width).max() for law, value in diff.items()}
            paired = rms(diff["L"]-diff["R"], key, width).max()
            gap = rms(last["L"][key]-last["R"][key], key, width).max()
            refinement.append(dict(case=case, width=width, quantity=key, axis=axis,
                                   first=a, last=b, **change, paired=paired, gap=gap))
            if b == label:
                budget[key][axis] = change["L"]+change["R"]

    for key, unit, scale in zip(quantities, units, scales):
        left = reference["L"][key]
        right = reference["R"][key]
        if key in ("q", "a"):
            scale /= 2*width
        norms = [rms(v, key, width) for v in (left, right, left-right)]
        for time, L, R, gap in zip(times, *norms):
            clocks.append(dict(case=case, width=width, time=time, quantity=key, unit=unit,
                               L=L, R=R, gap=gap, scaled=gap/scale))
        gap = max(norms[2])
        total = sum(budget[key].values())
        bounds.append(dict(case=case, width=width, quantity=key, unit=unit,
                           peak_clock=times[np.argmax(norms[2])], gap=gap, **budget[key], total=total,
                           scale=scale, scaled_gap=gap/scale, scaled_total=total/scale,
                           ratio=gap/total if total else 0.))


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def compact(path, rows):
    def format_value(v):
        try:
            return f"{float(v):.11g}"
        except ValueError:
            return v
    columns = dict.fromkeys(k for row in rows for k in row)
    save(path, [{k: format_value(row.get(k, "")) for k in columns} for row in rows])


def trajectory_peaks(directory, case, width):
    label = "fine" if width == .5 else "narrow"
    left, right = [np.load(directory/f"{case}-{label}-{law}-history.npz") for law in ("L", "R")]
    rows = []
    for k, unit in zip(quantities, units):
        error = rms(left[k]-right[k], k, width)
        instant = "midpoint" if k in ("q", "V", "velocity") else "endpoint"
        time = (np.argmax(error)+(0.5 if instant == "midpoint" else 1.))*2/len(error)
        rows.append(dict(case=case, width=width, quantity=k, unit=unit, stage=instant,
                         time=time, gap=error.max()))
    left.close()
    right.close()
    return rows


def main(directory, out):
    runs, clocks, refinement, bounds, stiffness = [], [], [], [], []
    for group in ("pilot", "uniform", "axes", "width", "extra", "joint", "stiffness"):
        for label, case, mesh, law in suite(group):
            row, = read(directory/f"{case}-{label}-{law}.csv")
            assert int(row["nx"]) == mesh.nx and float(row["dt"]) == mesh.dt
            runs.append(row)
    for law in ("L", "R"):
        for field in ("V", "q", "t", "a", "Ec"):
            errors = [float(row[f"peak_ref_{field}"]) for row in runs if row["case"] == "uniform"
                      and row["law"] == law and row["run"] != "pilot"]
            assert len(errors) == 3 and np.all(np.diff(errors) < 0), (law, field, errors)
    compact(out/"runs.csv", runs)
    for key in ("profile", "sections", "ledger", "walls"):
        rows = [row for case in cases for law in ("L", "R")
                for row in read(directory/f"{case}-fine-{law}-{key}.csv")]
        compact(out/f"{key}.csv", rows)
    for case in cases:
        for width in (.5, .25):
            compare(directory, case, width, clocks, refinement, bounds)
        zero = load(directory, case, "m1", "R0")
        for m in (1, 4, 16, 64):
            for law in ("L", "R"):
                finite = load(directory, case, f"m{m}", law)
                changes = {k: rms(finite[k]-zero[k], k, .5).max()
                           for k in ("V", "slip", "q", "t", "velocity", "work", "Ec")}
                stiffness.append(dict(case=case, m=m, law=law, **changes))
        for key in ("V", "q", "t", "slip", "Ec", "work"):
            errors = [row[key] for row in stiffness if row["case"] == case and row["law"] == "R"]
            assert np.all(np.diff(errors) < 0), (case, key, errors)
    compact(out/"peaks.csv", [row for case in cases for width in (.5, .25)
                              for row in trajectory_peaks(directory, case, width)])
    compact(out/"stiffness.csv", stiffness)
    compact(out/"clocks.csv", clocks)
    compact(out/"refinement.csv", refinement)
    compact(out/"uncertainty.csv", bounds)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
