"""Render the birth-age comparisons directly from the small exports."""
from collections import defaultdict
from pathlib import Path
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from comparisons import read, walls
from intervals import sample, amplitudes

colors = {.1: "#007864", 1.: "#3a465a", 10.: "#b64214"}
titles = ("Travel at 2.25 ℓ (µm)", "Mean travel (µm)", "Phase gain (mm²)")
variants = {(3,0,1): "3", (4,0,1): "4", (5,0,1): "5", (4,2,1): "4s",
            (3,0,2): "3 half", (4,0,2): "4 half"}


def histories(data, dest):
    paths = defaultdict(list)
    for row in read(data/"knots.csv"):
        if row["box"] == "6x4":
            grid = tuple(int(row[k]) for k in ("n", "shift", "factor"))
            paths[grid, float(row["age"])].append(row)
    u, y, _ = sample(paths)
    fig, axes = plt.subplots(3, 3, figsize=(11, 8.4), sharex=True)
    fig.subplots_adjust(top=.86, bottom=.14, hspace=.25, wspace=.24, left=.09, right=.985)
    for j, (field, title) in enumerate(zip(amplitudes, titles)):
        ax = axes[0,j]
        ax.set_title(title, pad=10)
        for age, color in colors.items():
            runs = 1.e6*np.array([y[grid, age][field] for grid in variants])
            ax.fill_between(u*1.e6, runs.min(axis=0), runs.max(axis=0), color=color, alpha=.25)
            ax.plot(u*1.e6, runs[0], label=f"{age:g} s", color=color)
        for i, age in enumerate((.1, 10.), 1):
            for (grid, name), color in zip(variants.items(), mpl.colormaps["tab10"].colors):
                diff = y[grid, age][field]-y[grid, 1.][field]
                axes[i,j].plot(u*1.e6, diff*1.e6, label=name, color=color, lw=1.5,
                               linestyle="--" if grid[-1]==2 else "-")
        axes[2,j].set(xlim=(60,70), xticks=[60,62,64,66,68,70])
    axes[0,0].set_ylabel("Absolute observable")
    axes[1,0].set_ylabel("0.1 s minus 1 s")
    axes[2,0].set_ylabel("10 s minus 1 s")
    fig.suptitle("New section age   /   6 × 4 half-box", fontsize=16, y=.986)
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(.5,.951), ncols=3)
    fig.supxlabel("Signed near-axis slip (µm)", y=.078, fontsize=11)
    fig.legend(*axes[1,0].get_legend_handles_labels(), loc="lower center", ncols=6, title=None)
    fig.savefig(dest/"histories.png", dpi=170)
    plt.close(fig)


def wall_moves(data, dest):
    rows = read(data/"interactions.csv")
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.4), sharex=True)
    fig.subplots_adjust(top=.80, bottom=.15, hspace=.20, wspace=.23, left=.10, right=.985)
    for j, (field, title) in enumerate(zip(amplitudes, titles)):
        axes[0,j].set_title(title, pad=10)
        for i, age in enumerate((.1,10.)):
            ax = axes[i,j]
            ax.axhline(0., color="#6c7380", lw=.9)
            for n, dx, marker in ((3,-.07,"o"), (4,.07,"s")):
                samples = [r for r in rows if r["field"]==field and r["tag"]=="u70"
                           and int(r["n"])==n and float(r["age"])==age]
                impacts = {(r["start"],r["end"]): float(r["interaction"])*1.e6 for r in samples}
                ax.scatter(np.arange(3)+dx, [impacts[move] for move in walls],
                           color=colors[age], facecolors="white" if n==3 else colors[age],
                           marker=marker, label=f"Grid {n}", s=48, zorder=3)
            ax.set(xticks=range(3), xticklabels=["W 6→8\nH 4","H 4→6\nW 6","W 9→12\nH 8"],
                   xlim=(-.45,2.45))
            ax.margins(y=.18)
    axes[0,0].set_ylabel("Change in 0.1 s effect")
    axes[1,0].set_ylabel("Change in 10 s effect")
    fig.suptitle("Change in paired effect when moving one wall   /   70 µm core slip",
                 fontsize=15, y=.977)
    fig.text(.5,.875, "Larger box minus smaller box     ·     Open circles show grid 3     ·     Filled squares show grid 4",
             ha="center")
    fig.supxlabel("Half-box dimensions in ℓ", y=.023, fontsize=11)
    fig.savefig(dest/"walls.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    mpl.rcParams.update({"axes.spines.top":False, "axes.spines.right":False, "axes.grid":True,
                         "axes.axisbelow":True, "grid.alpha":.22, "legend.frameon":False})
    source, output = map(Path,sys.argv[1:])
    output.mkdir(exist_ok=True, parents=True)
    histories(source, output)
    wall_moves(source, output)
