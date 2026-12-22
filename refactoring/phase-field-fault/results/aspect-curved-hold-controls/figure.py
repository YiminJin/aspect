"""Compare fixed section sets. Only accepted endpoints enter the lines."""
from collections import defaultdict
import csv
import gzip
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np


def number(x):
    if 0 < abs(x) < .001:
        return f"{x:.2e}".replace("e-0", "e−")
    return f"{x:.4g}"


def figure(folder, output):
    data = defaultdict(list)
    with gzip.open(folder/"series.csv.gz", "rt") as src:
        for row in csv.DictReader(src):
            if row["stage"] == "1":
                data[row["part"], row["mode"], row["clock"]].append(row)
    dark = "#132e42"
    colors = {"A": "#aa431c", "B": "#12669a", "new": "#417454"}
    parts = (("seed", "Seed"), ("flat", "Flat extension"), ("left", "Left bend"),
             ("right", "Right bend"), ("new", "Later births"))
    columns = (("mean_um", "Mean fresh slip (µm)"), ("peak_m_s", "Peak speed (m/s)"),
               ("loss_J_m", "Friction + radiation (J/m)"))
    plt.rcParams.update({"font.size": 10, "text.color": dark, "axes.labelcolor": dark,
                         "axes.edgecolor": "#b9c9d1", "xtick.color": dark, "ytick.color": dark,
                         "axes.spines.right": False, "axes.spines.top": False})
    fig, axes = plt.subplots(len(parts), 3, figsize=(13.4, 11.8), sharex=True)
    fig.subplots_adjust(left=.195, right=.98, top=.846, bottom=.094, wspace=.245, hspace=.29)
    fig.text(.027, .956, "Sliding after the walls stop", fontsize=22, fontweight="bold")
    fig.text(.028, .923, "Fixed displacement from 8 µs     /     36 × 24 elastic mesh     /     Values at 44 µs above each curve", fontsize=11)
    handles = [Line2D([], [], color=colors[mode], lw=2.5, label=label)
               for mode, label in (("A", "A   Evolving damage"), ("B", "B   Frozen damage"),
                                   ("new", "A   Sections born after 8 µs"))]
    handles.extend([Line2D([], [], color=dark, label="Nested clock", lw=1.5),
                    Line2D([], [], color=dark, label="Coarse observations", ls="", marker="o", mfc="white", ms=4)])
    fig.legend(handles=handles, frameon=False, ncol=5, loc="upper left", bbox_to_anchor=(.02, .915),
               columnspacing=2, fontsize=10)
    for i, (part, name) in enumerate(parts):
        last = data[part, "A", "fine"][-1]
        pos = axes[i, 0].get_position()
        y = (pos.y0+pos.y1)/2
        fig.text(.028, y+.022, name, fontsize=12, fontweight="bold")
        fig.text(.028, y-.001, f'{last["count"]} sections', fontsize=10)
        fig.text(.028, y-.020, f'{float(last["length_m"])*1.e3:.3f} mm', fontsize=10)
        if part == "new":
            fig.text(.028, y-.039, "Both bends · linear", fontsize=9)
        for j, (key, title) in enumerate(columns):
            ax = axes[i, j]
            if i == 0:
                ax.set_title(title, pad=12, loc="left", fontsize=12, color=dark, fontweight="bold")
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#e1e9ed", lw=.8)
            ax.set_xticks([8, 13, 22, 31, 44])
            ax.set_xlim(7.8, 44.4)
            for t in (13, 31):
                ax.axvline(t, color="#ced9df", ls=":", lw=.9)
            ax.tick_params(length=3, labelsize=9)
            lines = []
            for mode in ("A" if part == "new" else "AB"):
                color = colors["new" if part == "new" else mode]
                for grid in ("fine", "coarse"):
                    rows = data[part, mode, grid]
                    t = np.array([float(r["us"]) for r in rows])
                    q = np.array([float(r[key]) for r in rows])
                    assert t[0] == 8 and t[-1] == 44
                    if part != "new" and j != 1:
                        assert q[0] == 0 and q[1:].min() > 0
                        t, q = t[1:], q[1:]
                    if grid == "fine":
                        lines.append((mode, color, q))
                        ax.plot(t, q, color=color, lw=2)
                    else:
                        k = np.unique([abs(t-z).argmin() for z in (8, 8.5, 9, 10, 11, 13, 16, 19, 22, 25, 28, 31, 34, 37, 40, 43, 44)])
                        ax.plot(t[k], q[k], "o", color=color, ms=3.4, mew=1, mfc="white", clip_on=False)
            if part == "new":
                ymax = max(q.max() for _, _, q in lines)
                ax.set_ylim(-.028*ymax, ymax*1.28)
                ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
                ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
            else:
                ax.set_yscale("log")
                ax.set_yticks([1.e-4, 1.e-2, 1., 100.] if j != 1 else [1.e-5, 1.e-3, 1.e-1, 10.])
                ax.set_ylim([(1.e-5, 1500), (4.e-6, 85), (5.e-6, 3000)][j])
                ax.minorticks_off()
            for n, (mode, color, q) in enumerate(lines):
                ax.text(.026+.455*n, .96, f"{mode}  {number(q[-1])}", color=color,
                        transform=ax.transAxes, va="top", fontsize=9.6, fontweight="bold")
            if i == len(parts)-1:
                ax.set_xlabel("Physical time (µs)", labelpad=6)
    fig.text(.028, .029, "The first four rows use log scales and omit the zero start of slip and loss. Means use arclength weights. Later sections contribute zero until birth.", fontsize=9.5)
    fig.savefig(output, dpi=175, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    figure(Path(sys.argv[1]), sys.argv[2])
