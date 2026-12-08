"""Plot the transverse transfer and measured x-momentum residual on the same ridge."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from check import KEYS, SPEED, measurements, position, shear_density


def plot(work, output, ranks):
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.4, 3.8), layout="constrained")
    y = np.linspace(.36, .64, 501)
    rows = {}
    for route, color, marker in (("mature", "#15616d", "o"), ("growing", "#a44115", "^")):
        directory = work / f"ridge-{route}-{ranks}"
        rows[route], samples, _ = measurements(directory, ranks, "ridge", route)
        left.plot(y, shear_density(y, route, "ridge", 32), color=color, label=route.capitalize())
        native = sorted({(round(float(p["y"]), 12), float(p["rate"])/SPEED)
                         for p in samples if .36 < float(p["y"]) < .64 and float(p["x"]) < .125})
        ys, density = np.array(native).T
        left.scatter(ys, density, color=color, marker=marker, s=13)
    left.set(xlabel="Transverse coordinate y (m)", ylabel="Engineering shear rate / V (1/m)",
             title="Prescribed slip transfer")
    left.legend(frameon=False)
    left.spines[["top", "right"]].set_visible(False)
    xy = np.array([position(k) for k in KEYS if k[0] == 0])
    difference = np.array([value for k, value in zip(KEYS, rows["mature"][:,1]-rows["growing"][:,1])
                           if k[0] == 0])
    bound = np.max(np.abs(difference))
    points = right.scatter(*xy.T, c=difference, marker="s", s=21, cmap="RdBu_r", vmin=-bound, vmax=bound)
    right.set(xlabel="x (m)", ylabel="y (m)", aspect="equal",
              title="Mature − growing x-momentum residual")
    fig.colorbar(points, ax=right, label="Row difference (Pa m)", shrink=.83)
    fig.savefig(output, dpi=165)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ranks", type=int, default=2)
    args = parser.parse_args()
    plot(args.work, args.output, args.ranks)
