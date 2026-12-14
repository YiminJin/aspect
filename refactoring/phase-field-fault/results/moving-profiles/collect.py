"""Compress ledgers and measure one-axis changes at matching times."""
import csv
from pathlib import Path
import sys

import numpy as np

from checks import close, maximum, save
from wave import suite


def read(folder, name, law, mode):
    stem = folder/f"{name}-{law}-{mode}"
    with stem.with_suffix(".csv").open() as file:
        rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(file)]
    mid = next(i for i, row in enumerate(rows) if row["time"] == 1.5)
    one = next(i for i, row in enumerate(rows) if row["time"] == 1.)
    active = rows[one+1:]
    with np.load(stem.with_suffix(".npz")) as data:
        dx = data["dx"]
        observed = dict(speed=data["speed"], slip=data["slip"])
    for i in (mid, -1):
        for k in ("Ec", "excess", "Eb", "U", "surface"):
            observed[k+str(rows[i]["time"])] = rows[i][k]
    for k in ("XH", "transfer", "external", "viscous", "relaxation", "friction"):
        observed[k] = sum(row[k] for row in active)
    peak = {k: maximum([row[k] for row in rows]) for k in
            ("physical", "constitutive", "point", "defect", "reaction", "Vint_projection")}
    return rows, observed, peak, dx


def collect(inputs, out, baseline):
    archive = list(csv.DictReader((baseline/"ledger.csv").open()))
    summary, changes, ledger, fields = [], [], [], {}
    for name, (nx, steps, order) in suite.items():
        for law in ("L", "R"):
            for mode in ("fixed", "cycle"):
                rows, obs, peak, dx = read(inputs, name, law, mode)
                fields[name, law, mode] = obs
                if name == "fine":
                    # Compare every original Stage 2 work entry.
                    if mode == "fixed":
                        ref = [r for r in archive if r["law"] == law and r["case"] == "wave"]
                        assert len(ref) == len(rows)
                        for original, now in zip(ref, rows):
                            for k in ("top", "bottom", "wall", "applied", "external", "viscous", "relaxation",
                                      "friction", "native", "slip_work", "spring_work", "pressure_work"):
                                close(k, float(original[k]), 8*now[k])
                    ledger.extend(dict(law=law, mode=mode, **{k: f"{v:.11g}" for k, v in row.items()})
                                  for row in rows if mode == "fixed" or row["time"] > 1.)
                summary.append(dict(name=name, nx=nx, steps=steps, order=order, law=law, mode=mode,
                                    **peak, **{k: np.sqrt(dx @ (v*v)/8) if np.ndim(v) else v
                                              for k, v in obs.items()}))

    def compare(axis, one, two):
        a, b = fields[one], fields[two]
        changes.append(dict(axis=axis, first="/".join(one), second="/".join(two),
                            **{k: np.sqrt(dx @ ((v-b[k])**2)/8) if np.ndim(v) else abs(v-b[k])
                               for k, v in a.items()}))

    for law in ("L", "R"):
        for axis, group in (("space", ("coarse", "central", "fine")),
                            ("time", ("dt16", "central", "dt64")),
                            ("rule", ("q3", "central", "q7"))):
            for lo, hi in zip(group, group[1:]):
                compare(axis, (lo, law, "cycle"), (hi, law, "cycle"))
    for name in suite:
        for law in ("L", "R"):
            compare("motion", (name, law, "fixed"), (name, law, "cycle"))
        compare("history", (name, "L", "cycle"), (name, "R", "cycle"))
    save(out/"wave.csv", summary)
    save(out/"changes.csv", changes)
    save(out/"ledger.csv", ledger)


if __name__ == "__main__":
    collect(*map(Path, sys.argv[1:]))
