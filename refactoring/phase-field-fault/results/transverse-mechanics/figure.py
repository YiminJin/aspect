"""Plot the exact two-layer solutions at four positive compliance scales."""
import csv
from fractions import Fraction
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

with Path(sys.argv[1]).open() as stream:
    cases = {row["case"]: row for row in csv.DictReader(stream)}


def rates(load, scale, model):
    row = cases[f"{load}_{scale}_{model}"]
    return np.array([float(Fraction(row[f"q{i}"])) for i in (1, 2)])


ink, muted, grid = "#162f40", "#445e70", "#dce5e8"
colors = {"L": "#075e9e", "R": "#be4c13"}
scales = [1, 4, 16, 64]
plt.rcParams.update({"font.size": 10, "text.color": ink, "axes.labelcolor": muted,
                     "xtick.color": muted, "ytick.color": muted, "axes.spines.right": False,
                     "axes.spines.top": False, "axes.edgecolor": "#9aafb9"})
fig, panels = plt.subplots(2, 3, figsize=(12, 7.25))
fig.subplots_adjust(left=.079, right=.98, top=.765, bottom=.097, wspace=.22, hspace=.47)
fig.text(.033, .942, "Slip shear rate across a two-layer fault", fontsize=19, weight="bold")
fig.text(.033, .895, "Fixed frame and compatible initial history   /   Midpoint of a 0.5 s step",
         color=muted, fontsize=11)
handles = [Line2D([], [], color=colors["L"], lw=2.6, label="Local (L)"),
           Line2D([], [], color=colors["R"], lw=2.2, ls="--", label="Restricted (R)"),
           Line2D([], [], color=ink, ls="", marker="o", label="Layer 1"),
           Line2D([], [], color=ink, ls="", marker="^", label="Layer 2")]
fig.legend(handles=handles, frameon=False, loc="upper right", bbox_to_anchor=(.99, .969),
           ncol=2, columnspacing=1.7, handlelength=3)

for col, (load, title, subtitle) in enumerate([
        ("wall", "Wall motion", "Equal midpoint shear"),
        ("jump", "Interior force", "Shear jump of +0.04 Pa"),
        ("held", "Held velocity", "Both gradients fixed at 0.15 s⁻¹")]):
    profile, sweep = panels[:, col]
    profile.set_title(title, weight="bold", size=13, pad=25)
    profile.text(.5, 1.035, subtitle, transform=profile.transAxes, ha="center", color=muted)
    for ax in (profile, sweep):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=grid, lw=.8)
        ax.tick_params(length=0, pad=5)
    profile.set(xlim=(0, 2), ylim=(0, .202), xticks=[0, .5, 1, 1.5, 2],
                yticks=[0, .05, .1, .15, .2], xlabel="Transverse position z (m)   ·   m = 1")
    profile.axvspan(1, 2, color="#eef4f6", zorder=-2)
    profile.axvline(1, color="#a4b9c1", lw=1, zorder=0)
    sweep.set_xscale("log", base=4)
    sweep.set_xticks(scales, labels=scales)
    sweep.set(xlim=(.8, 80), xlabel="Compliance multiplier m = 1/ε")
    if load == "jump":
        sweep.set(ylim=(-1.06, 1.31), yticks=[-1, -.5, 0, .5, 1])
        sweep.axhline(0., lw=1, color=muted, zorder=0)
    else:
        sweep.set(ylim=(0, .225), yticks=[0, .05, .1, .15, .2])
    for model in ("L", "R"):
        color = colors[model]
        style = dict(color=color, ls="-" if model == "L" else "--", lw=2.8 if model == "L" else 2)
        data = np.array([rates(load, m, model) for m in scales])
        for i, marker in enumerate(("o", "^")):
            value = data[0, i]
            profile.plot([i, i+1], [value, value], **style)
            if model == "L" or load != "wall":
                offset = .013 if value >= rates(load, 1, "R" if model == "L" else "L")[i] else -.023
                profile.text(i+.5, value+offset, f"{value:.4f}", ha="center",
                             color=ink if load == "wall" else color, size=10)
            sweep.plot(scales, data[:, i], marker=marker, markersize=7 if model == "L" else 4, **style)
    if load == "wall":
        for ax in (profile, sweep):
            ax.text(.06, .86 if ax is profile else .55, "L and R coincide", transform=ax.transAxes, color=muted)
    if load == "jump":
        sweep.text(.055, .125, "Local counter-slip", transform=sweep.transAxes, color=colors["L"])

for ax in panels[:, 0]:
    ax.set_ylabel("Slip shear rate q (s⁻¹)")
fig.savefig(sys.argv[2], dpi=170, facecolor="white")
