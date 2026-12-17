"""Draw the geometry, rotational locking test and velocity-weakening cycle."""
import csv
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Wedge
import numpy as np


colors = {"plain": "#22659a", "area": "#be4b21", "rotation": "#007568"}


def geometry(ax):
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(-14, 18)
    ax.set_ylim(-13.5, 13.5)
    ax.add_patch(Wedge((0, 0), 12, 0, 360, width=4, color="#e6edf1"))
    ax.add_patch(Wedge((0, 0), 11, 0, 360, width=2, color="#9cdbcd"))
    for r in (8, 12):
        ax.add_patch(Circle((0, 0), r, color="#354953", fill=False, lw=1.2))
    ax.add_patch(Circle((0, 0), 10, color="#007568", fill=False, lw=1.2, ls="--"))
    ax.plot(0, 0, "o", ms=3, color="#354953")
    ax.plot([0, 8], [0, 0], color="#354953", lw=1)
    ax.plot([8, 12], [0, 0], color="#be4b21", lw=3)
    ax.text(4, -1.35, "R = 10 cm", ha="center")
    ax.annotate("", (15, 0), (12, 0), arrowprops=dict(arrowstyle="->", color="#354953"))
    ax.text(15.3, -.4, r"$e_r$")
    ax.annotate("", (10, 5), (10, 0), arrowprops=dict(arrowstyle="->", color="#354953"))
    ax.text(12.0, 4.2, r"$e_\theta$")
    ax.text(-.2, 3.5, "Inner wall\n8 cm", ha="center", va="center")
    ax.annotate("Band 9–11 cm", xy=(7.07, 7.07), xytext=(9.5, 10.7),
                arrowprops=dict(arrowstyle="-", color="#354953"))
    ax.annotate("Outer wall\n12 cm", xy=(9.6, -7.2), xytext=(11, -10.5),
                arrowprops=dict(arrowstyle="-", color="#354953"))


def plot(folder):
    def read(name):
        with (folder / (name + ".csv")).open() as stream:
            return list(csv.DictReader(stream))

    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#a0aab0", "axes.titleweight": "bold",
                         "text.color": "#193441", "axes.labelcolor": "#193441"})
    fig, ((annulus, lock), (rate, travel)) = plt.subplots(2, 2, figsize=(10.2, 6.7), layout="constrained")
    for ax, title in ((annulus, "A    Physical radius and one cut"), (lock, "B    Fault rotation with section slip locked"),
                      (rate, "C    Velocity weakening under reversed motion"),
                      (travel, "D    Travel relative to the rotational choice")):
        ax.set_title(title, loc="left", fontsize=11)
        ax.grid(axis="y", color="#d9e2e7", lw=.6)
    geometry(annulus)
    for key, color in colors.items():
        points = [row for row in read("constraints") if row["measure"] == key]
        x = np.array([float(row["epsilon"]) for row in points])
        lock.plot(x, [100*float(row["square"]) for row in points], color=color, label=key.title())
        lock.scatter(x, [100*float(row["FE_fraction"]) for row in points], edgecolor=color,
                     s=28, facecolor="white", zorder=4)
    lock.set(xlabel="Half-width / radius   w/R", ylabel="Remaining compliance (%)", xticks=x)
    lock.legend(frameon=False, loc="upper left")
    for table in ("pulses", "discrete"):
        rows = [r for r in read(table) if r.get("law", "weak") == "weak"]

        def series(key, field):
            return np.array([float(row[field]) for row in rows if row["measure"] == key])

        t = series("rotation", "t_s")*1000
        for name, color in colors.items():
            v = 1000*series(name, "V_m_s")
            extra = 1.e6*(series(name, "travel_m")-series("rotation", "travel_m"))
            style = dict(color=color, lw=1.7)
            if table == "discrete":
                style.update(ls="none", marker="o", ms=4, mfc="white", markevery=3)
            rate.plot(t, v, **style)
            travel.plot(t, extra, **style)
    rate.set(xlabel="Time (ms)", ylabel="Signed section rate (mm/s)")
    travel.set(xlabel="Time (ms)", ylabel="Travel difference (µm)")
    for ax in (rate, travel):
        ax.set_xlim(0, 2)
        ax.set_xticks([0, .5, 1, 1.5, 2])
    fig.savefig(folder / "annulus.png", dpi=170)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
