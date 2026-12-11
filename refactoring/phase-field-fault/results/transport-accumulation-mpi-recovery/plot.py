"""Plot the continuous transport sequence from its compact tables."""
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

directory = Path(sys.argv[1])


def read(name):
    with (directory / (name + ".csv")).open() as stream:
        return list(csv.DictReader(stream))


def column(rows, name):
    return np.array([float(row[name]) for row in rows])


fig, panels = plt.subplots(2, 2, figsize=(10.3, 6.8), constrained_layout=True, sharex=True)
rates, peaks, forces, widths = panels.ravel()
colors = ["#145a86", "#c05f1e", "#187e67", "#7a4387"]

nodal = read("nodal-rates")
for node, color in enumerate(colors):
    rows = [r for r in nodal if r["node"] == str(node)]
    rates.plot(column(rows, "travel_m"), column(rows, "error_pct_of_continuum"),
               ".-", color=color, label=f"Node {node}")
rates.set(title="Signed nodal-rate error", ylabel="(Production − discrete) / |continuum rate| (%)")
rates.legend(ncol=2)

profiles = read("profiles")
for ax, field, scale, title, unit in [
    (peaks, "peak", 1, "Sampled damage peak", "Damage"),
    (widths, "width_m", 1000, "Width along translation", "Damage-weighted standard deviation (mm)"),
]:
    for series, color, label in [("P", colors[0], "Production"), ("D", colors[1], "Discrete")]:
        for lobe in ["0", "1"]:
            rows = [r for r in profiles if r["series"] == series and r["lobe"] == lobe]
            ax.plot(column(rows, "travel_m"), scale * column(rows, field),
                    linestyle="-" if lobe == "0" else "none", color=color,
                    marker="o" if lobe == "0" else "+", fillstyle="none",
                    markersize=6 if lobe == "0" else 5, label=f"{label}, lobe {int(lobe)+1}")
    ax.set(title=title, ylabel=unit)
    ax.ticklabel_format(axis="y", useOffset=False)
    ax.yaxis.set_major_locator(MaxNLocator(6))
    ax.legend(ncol=2, fontsize=8, loc="best")

cell = read("cell-forces")
for term, color in zip(["slip", "Maxwell", "sum"], colors):
    rows = [r for r in cell if r["term"] == term]
    forces.plot(column(rows, "travel_m"), column(rows, "P_minus_D"), ".-",
                color=color, label=term.capitalize())
forces.set(title="Q2 bubble force in the cell containing node 1", ylabel="Production − discrete (Pa m)")
forces.legend(ncol=3, fontsize=8)

for ax in panels.ravel():
    ax.grid(alpha=0.22)
    ax.spines[["right", "top"]].set_visible(False)
    ax.set_xticks(np.arange(0, .31, .06))
for ax in panels[1]:
    ax.set_xlabel("Travel (m)")
fig.savefig(directory / "transport.png", dpi=170)
