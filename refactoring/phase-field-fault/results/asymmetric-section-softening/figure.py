"""Render the local-rate comparison and the moving-length negative control."""
import csv
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

from problem import duration, radius, width
from reference import rotation_rate


def plot(folder):
    def read(name):
        with (folder / (name + ".csv")).open() as stream:
            return list(csv.DictReader(stream))

    centers = read("centers")
    history = [r for r in read("histories") if r["measure"] == "rotation"]
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#a0aab0", "axes.titleweight": "bold",
                         "text.color": "#153341", "axes.labelcolor": "#153341"})
    fig, (rates, speed) = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for ax in (rates, speed):
        ax.grid(axis="y", color="#d9e2e7", lw=.6)
        ax.set_axisbelow(True)
    orange, blue, teal = "#b54519", "#1e62a0", "#007265"
    rates.set_title("A   Local shear at 25 µs", loc="left")
    rates.set(xlabel="Material offset  r − R  (mm)", ylabel="Fault shear rate  q  (s⁻¹)",
              xlim=(-10, 10), ylim=(-.115, .133), xticks=[-10, -5, 0, 5, 10])
    rates.axhline(0., color="#506472", lw=.9)
    for path, color in (("asymmetric", orange), ("uniform", blue)):
        row, = [r for r in history if r["method"] == "continuous" and r["path"] == path
                and float(r["t_s"]) == duration/2]
        x = np.linspace(-1., 1., 401)
        q = rotation_rate({key: float(row[key]) for key in ("t_s", "U_m", "V_m_s")}, x, path)
        rates.plot(width*1000*x, q, lw=2, color=color, label=path.title()+" softening")
        rates.fill_between(width*1000*x, q, 0, where=q < 0., color=color, alpha=.12)
        points = [r for r in centers if r["path"] == path]
        rates.scatter([width*1000*float(r["x"]) for r in points],
                      [float(r["q_s"]) for r in points], s=15, facecolor="white",
                      edgecolor=color, linewidth=.9, zorder=4)
    rates.scatter([], [], s=15, facecolor="white", edgecolor="#395668", label="FE increments")
    rates.legend(frameon=False, fontsize=9, loc="upper left")
    rates.text(.98, .045, f"Both paths    {float(row['V_m_s'])*1.e6:.2f} µm/s",
               ha="right", transform=rates.transAxes)

    speed.set_title("B   Section speed during the hold", loc="left")
    speed.set(xlabel="Elapsed time  (µs)", ylabel="Speed  (µm/s)", xlim=(0, 50), ylim=(74, 150))
    def series(key, path="asymmetric"):
        return np.array([float(r[key]) for r in history
                         if r["method"] == "continuous" and r["path"] == path])

    t, v = series("t_s"), series("V_m_s")
    speed.plot(t*1.e6, series("V_m_s", "fixed")*1.e6, color="#677580", lw=2.3, label="Fixed profile")
    speed.plot(t*1.e6, v*1.e6, color=teal, lw=2.3, label="Both softening paths")
    # This diagnostic for the asymmetric path never enters A.
    slip, center = series("U_m"), series("centroid_m")
    s = t/duration
    dc = width*.3*s*(1-s)/(7*duration*(1+.05*s*s*(3-2*s))**2)
    apparent = (1+center/radius)*v+dc*slip/radius
    speed.plot(t*1.e6, apparent*1.e6, color=orange, ls="--", lw=1.8,
               label="Moving radius (incorrect)")
    speed.legend(loc="center", bbox_to_anchor=(.58, .51), frameon=False, fontsize=9)
    fig.savefig(folder / "softening.png", dpi=180)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
