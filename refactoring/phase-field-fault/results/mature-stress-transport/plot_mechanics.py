"""Plot the transported physical shear and rate on the unit-box mechanics control."""
import argparse
import csv
import math
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "benchmarks/fixed_fault/coupled_newton"))
from check import uniform_rate


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def plot(cases, destination):
    dt = .0125
    parent_rate = uniform_rate(.25, .1)
    angle = dt * parent_rate
    beta = math.exp(-dt)
    x = np.linspace(0, 1, 101)
    fig, (tensor, rate) = plt.subplots(1, 2, figsize=(8.6, 3.5), layout="constrained")
    for drift, label, color in ((0., "Receiving-cell parent", "#a85c12"),
                                (8. * dt, "Translated parent", "#355a76")):
        updated_parent = .3 * math.sin(angle) + (.05 + .4 * (x - drift)) * math.cos(angle)
        speed = uniform_rate(.3 * math.sin(angle) + (.25 - .4 * drift) * math.cos(angle), dt)
        tensor.plot(x, beta * updated_parent + 10. * (1. - beta) * speed, color=color, label=label)
        rate.axhline(speed, color=color, label=label)
    for name, marker in (("shear-picard", "o"), ("shear-newton", "+")):
        root = cases / name / "output"
        data = rows(root / "material-1-rank0.csv")
        stations = rows(root / "material-1-surface-0.csv")
        style = dict(marker=marker, linestyle="none", color="#202020", fillstyle="none", label=name[6:].title())
        tensor.plot([float(r["x"]) for r in data], [float(r["tauxy"]) for r in data], **style)
        rate.plot([int(r["i"]) for r in stations], [float(r["V_m_s"]) for r in stations], **style)
    tensor.set(xlabel="Position x (m)", ylabel="Accepted shear stress (Pa)")
    rate.set(xlabel="Material vertex ID", ylabel="Accepted slip rate (m/s)", xticks=[0, 1],
             xlim=(-.2, 1.2), ylim=(.058, .08))
    tensor.legend(fontsize=8, frameon=False)
    for axis in (tensor, rate):
        axis.spines[["right", "top"]].set_visible(False)
    fig.savefig(destination, dpi=180)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("figure", type=Path)
    args = parser.parse_args()
    plot(args.cases, args.figure)
