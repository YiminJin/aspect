"""Recreate the loading comparison, same-parent test and activation brackets."""
import csv
import gzip
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

here = Path(__file__).resolve().parent


def records(name):
    with gzip.open(here/"data"/(name+".csv.gz"), "rt") as f:
        yield from csv.DictReader(f)


colors = ["#887451", "#c44926", "#106d89", "#59559a"]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlelocation": "left", "axes.titleweight": "bold"})
fig = plt.figure(figsize=(12, 7.7), layout="constrained")
grid = fig.add_gridspec(2, 2, height_ratios=(1.16, 1))
loading = fig.add_subplot(grid[0, :])
local = fig.add_subplot(grid[1, 0])
activation = fig.add_subplot(grid[1, 1])

for ax in (loading, local):
    ax.grid(axis="y", color="#e1e5e7", zorder=-5)
    ax.axhline(1, color="#202c32", lw=1, ls="--")
    ax.set_ylabel("Rate discrepancy / allowance")

samples = list(records("resolved_matched"))
for (name, legend), color in zip((("iPlain", "Uncorrected"), ("iScreen", "Screened"),
                                  ("iAll", "Every step"), ("iDeep", "Reference spread")), colors):
    group = [r for r in samples if r["run"] == name and
             r["other"] == ("iShift" if name == "iDeep" else "iDeep")]
    assert group
    loading.plot([float(r["time"])*1.e6 for r in group], [float(r["mixed"]) for r in group],
                 ".-", label=legend, markersize=2.5, lw=1, color=color, alpha=.9)
loading.set_yscale("log")
loading.set_xlim(5.12, 5.50)
loading.set_ylim(1.e-3, 300)
loading.set_xlabel("Physical time (µs)")
loading.legend(loc="upper left", ncol=2, framealpha=.94)
loading.set_title("A   Established sections during loading", pad=10)
loading.text(5.496, 1.17, "Target", ha="right")

series = list(records("alias_samples"))
for shift, label, color in (("0.0", "Aligned", colors[2]), ("0.31", "Shifted", colors[1])):
    for i, symbol, style, stage in (("0", "o", "-", "first g"), ("3", "s", ":", "end")):
        rows = sorted((r for r in series if r["shift"] == shift and r["index"] == i),
                      key=lambda r:int(r["pieces"]))
        local.plot([int(r["pieces"]) for r in rows], [float(r["mixed"]) for r in rows],
                   color=color, label=label+", "+stage, marker=symbol, lw=1.4, ms=4, ls=style,
                   markerfacecolor="white" if i == "3" else color)
with (here/"data/replay/alias.csv").open() as f:
    estimate = float(next(csv.DictReader(f))["mixed"])
local.axhline(estimate, color="#394d51", lw=1.2)
local.text(14, .045, f"Whole vs halves   {estimate:.5f}")
local.set_xscale("log", base=2)
local.set_xticks(sorted({int(r["pieces"]) for r in series}))
local.xaxis.set_major_formatter(ScalarFormatter())
local.set_ylim(-.05, 1.13)
local.set_xlabel("Nominal subdivisions of 244.14 ps")
local.set_title("B   Same parent at 5.172607 µs", pad=10)
local.legend(fontsize=9, frameon=False, loc="center right")

events = {r["run"]:r for r in records("events") if r["stop"] == "3689"}
labels = []
for i, (key, label) in enumerate((("iPlain_64a_c4", "Uncorrected 64"), ("iAll_32a_c4", "Every step 32"),
                                  ("iAll_64a_c4", "Every step 64"), ("iShift_64a_c4", "Shifted input 64"),
                                  ("iAll_a512", "Fine aligned"), ("iAll_q512", "Fine shifted"))):
    e = events[key]
    def ps(field):
        return (float(e[field])-5.7428e-6)*1.e12
    labels.append(label)
    activation.plot([ps("r1"), ps("s0")], [-i, -i], color="#b5c7c9", lw=2)
    for event, title, color in (("r", "Release", colors[2]), ("s", "Stop", colors[1])):
        activation.plot([ps(event+"0"), ps(event+"1")], [-i, -i], "|-", color=color, lw=4,
                        ms=9, label=title if not i else None)
activation.set_yticks([-i for i in range(len(labels))], labels)
activation.set_ylim(-5.6, 1.42)
activation.set_xlabel("Time from 5.7428 µs (ps)")
activation.set_title("C   Brackets on the first tip", pad=10)
activation.legend(frameon=False, loc="upper left", ncol=2)
activation.grid(axis="x", color="#e1e5e7", zorder=-5)
fig.savefig(here/"loading.png", dpi=170)
