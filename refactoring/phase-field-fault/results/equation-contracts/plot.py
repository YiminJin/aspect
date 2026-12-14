"""Stage 4A incoming sharp profile. Replot from the retained CSVs."""
import csv
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import ScalarFormatter
import numpy as np

folder, output = map(Path, sys.argv[1:])
def read(name):
    with (folder/name).open() as stream:
        return list(csv.DictReader(stream))


trials = read("trials.csv")
costs = read("phase.csv")
cut = read("section.csv")
colors = {"DG": "#ac442c", "overlap": "#00756d"}
ink, grey = "#142e44", "#465f71"
plt.rcParams.update({"text.color": ink, "axes.labelcolor": ink, "axes.edgecolor": "#b9c7cd",
                     "xtick.color": grey, "ytick.color": grey, "font.size": 10,
                     "axes.spines.right": False, "axes.spines.top": False})
fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.9))
fig.subplots_adjust(left=.085, bottom=.115, right=.968, top=.82, hspace=.57, wspace=.26)
fig.text(.056, .932, "Translation of a sharp fault profile", fontsize=20, weight="bold")
fig.text(.056, .892, "Incoming shift of 30 mm in 5 ms   /   prescribed rigid motion   /   order-six sampling", color=grey)
handles = [Line2D([], [], color=c, marker=m, label=label, lw=2)
           for c, m, label in zip(colors.values(), ("o", "D"), ("DG", "Overlap"))]
fig.legend(handles=handles, loc="upper right", frameon=False, bbox_to_anchor=(.97, .958), ncol=2)
titles = ["A    Native stress near the advancing edge", "B    Separate knot force errors",
          "C    Peak error under refinement", "D    Time per incoming replay"]
for ax, title in zip(axes.flat, titles):
    ax.set_title(title, loc="left", pad=11, fontsize=12, weight="bold")
    ax.grid(axis="y", color="#e4ebee")
    ax.set_axisbelow(True)

spatial, force, stress, cost = axes.flat
for name, marker in zip(colors, ("o", "D")):
    color = colors[name]
    data = [row for row in cut if row["case"] == name]
    spatial.scatter([float(row["x_m"]) for row in data], [float(row["error_Pa"]) for row in data],
                    color=color, marker=marker, s=13, edgecolor="white", linewidth=.3, zorder=3)
    refined = [r for r in trials if r["case"] == name and r["dg_steps"] == "40"]
    stress.plot(range(3), [float(row["maximum_Pa"]) for row in refined], color=color, marker=marker, lw=2)
    times = [r for r in costs if r["method"] == name and r["dg_steps"] == "40" and r["bounded"] == "1"]
    cost.plot(range(3), [float(row["leg_ms"]) for row in times], color=color, marker=marker, lw=2)

spatial.axhline(0, color=grey, lw=.65)
spatial.annotate("496_0:0", (.876055, 680.83), (.79, 726), arrowprops={"arrowstyle": "->", "color": grey}, fontsize=9)
spatial.set(xlabel="x (m) at y = 0.3761 m", ylabel="Signed error (Pa)", ylim=(-220, 810))
for ax in (spatial, stress):
    ax.axhline(600, color=grey, linestyle="--", lw=1)
    ax.text(.98, 600, "600 Pa", ha="right", va="bottom", transform=ax.get_yaxis_transform(), color=grey, fontsize=9)
coarse = {r["case"]: r for r in trials if r["dg_steps"] == "10"}
labels = ["DG", "Phase", "Stress", "Mobile", "All"]
names = ["DG", "overlap_phase", "overlap_stress", "overlap_mobile", "overlap"]
x = np.arange(len(names))
for field, offset, label, color in [("slip_error", -.15, "Slip", "#334d72"),
                                    ("maxwell_error", .15, "Maxwell", "#bc8526")]:
    ratios = [100*abs(float(coarse[n][field])/float(coarse[n]["reference_Pa_m"])) for n in names]
    force.bar(x+offset, ratios, width=.28, label=label, color=color)
force.axhline(2, color=grey, linestyle="--", lw=1)
force.text(4.25, 2.08, "2%", ha="right", fontsize=9, color=grey)
force.legend(frameon=False, loc="upper right", fontsize=9)
force.set(xticks=x, xticklabels=labels, ylabel="Absolute error (%)", xlabel="Field translated by overlap", ylim=(0, 4.5))
for ax, ticks in ((stress, [20, 50, 100, 200, 500, 1000]), (cost, [1, 3, 10, 30, 100, 300, 1000])):
    ax.set(yscale="log", xticks=range(3), xticklabels=["64 × 32", "128 × 64", "256 × 128"],
           xlabel="Full mesh dimensions (cells)", yticks=ticks, xlim=(-.12, 2.12))
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.minorticks_off()
stress.set_ylabel("Maximum absolute error (Pa)")
cost.set_ylabel("Median wall time (ms)")
fig.text(.056, .024, "A–B    64 × 32 with 10 DG substeps.       C–D    40 DG substeps at each resolution. Overlap uses one shift.",
         color=grey, fontsize=10)
fig.savefig(output, dpi=160)
