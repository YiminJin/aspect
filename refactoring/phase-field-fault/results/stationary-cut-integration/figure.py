"""Reproduce the stationary clocks and tangent figure from the small tables."""
from pathlib import Path
import sys
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator
import numpy as np

root = Path(__file__).resolve().parent
data = Path(sys.argv[1]) if len(sys.argv) > 1 else root/"data"
attempts = np.genfromtxt(data/"attempts.csv", names=True, delimiter=",", dtype=None, encoding="utf8")
slopes = np.genfromtxt(data/"tangent.csv", names=True, delimiter=",")
blue, teal, red, ink = "#23529e", "#007865", "#b04420", "#172842"
plt.rcParams.update({"text.color": ink, "axes.labelcolor": ink, "xtick.color": ink, "ytick.color": ink,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#b6c5d1",
                     "axes.titleweight": "bold", "font.size": 10, "legend.frameon": False})
fig, (clock, work, sweep) = plt.subplots(1, 3, figsize=(13.4, 4.1), layout="constrained")
for axis in (clock, work, sweep):
    axis.grid(axis="y", color="#d6e0e9", linewidth=.7)
    axis.set_axisbelow(True)
for axis in (clock, work):
    axis.set_xlabel("Endpoint time (ms)")
    axis.axvspan(8*.9765625, 9*.9765625, color="#ebedf2", lw=0)
    axis.set_xticks(range(6, 14))
    axis.set_xlim(5.6, 13)
for name, label, marker, color in [("serial", "Ordinary retry", "o", blue),
                                   ("fixed", "Fixed 13B times", "s", teal),
                                   ("horizontal", "Horizontal", "^", "#8c698d")]:
    values = attempts[(attempts["case"] == name) & (attempts["veto"] == 0)]
    attrs = dict(color=color, marker=marker, ms=4, lw=1.45, mfc="white", label=label)
    if name != "horizontal":
        clock.plot(1000*values["end"], values["ratio"], **attrs)
    work.plot(1000*values["end"], values["work"], **attrs)
rejected = attempts[(attempts["case"] == "serial") & (attempts["veto"] == 1)]
clock.scatter(rejected["end"]*1000, rejected["ratio"], marker="x", color=red, s=45, label="Veto")
clock.axhline(.25, color=red, ls="--", lw=1)
clock.text(12.9, .259, "Slip cap", ha="right", color=red)
clock.set(title="Travel per step", ylabel=r"$\Delta t\,\max |V|/D_c$", ylim=(-.012, .4))
clock.legend(loc="upper right", fontsize=9)
work.set(title="Accepted friction work", ylabel="Cumulative work (J/m)", ylim=(-.12, 3.5))
work.legend(loc="center right", fontsize=9)
for cross, label, color in [(0, "Full", blue), (1, "Disjoint", teal)]:
    rows = slopes[slopes["disjoint"] == cross]
    sweep.loglog(rows["epsilon"], rows["relative"], "o-", lw=1.5, ms=4, color=color, label=label)
    sweep.loglog(rows["epsilon"], rows["frozen_relative"], "--", lw=1.25, color=color,
                 label=label+", fixed age")
sweep.axhline(1.e-8, ls=":", color=red, lw=1.1)
sweep.text(1.2e-7, 1.65e-8, "Target", color=red)
sweep.set(title="Distributed tangent at the veto", xlabel="Centered perturbation factor",
          ylabel="Relative action error", ylim=(2.e-12, 10))
sweep.yaxis.set_major_locator(LogLocator(10, numticks=8))
sweep.legend(loc="upper left", ncol=2, columnspacing=1, fontsize=8)
fig.savefig(root/"stationary.png", dpi=170)
