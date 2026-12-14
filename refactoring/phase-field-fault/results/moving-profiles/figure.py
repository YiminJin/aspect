"""Plot the equilibrated shape cycle and the native sharp-profile cut."""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np


root = Path(__file__).resolve().parent
history = np.genfromtxt(root/"tables/ledger.csv", delimiter=",", names=True, dtype=None, encoding="utf8")
cut = np.genfromtxt(Path(sys.argv[1])/"cut.csv", delimiter=",", names=True)
local, restricted, ink, accent = "#116785", "#a14119", "#182f44", "#b93958"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
                     "text.color": ink, "axes.labelcolor": ink, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "axes.titlepad": 10, "axes.edgecolor": "#9aa7b4"})
fig, ((energy, delta), (phase, stress)) = plt.subplots(2, 2, figsize=(11, 6.8), layout="constrained")
for ax in (energy, delta, phase, stress):
    ax.grid(axis="y", color="#e2e8ed")
    ax.set_axisbelow(True)
for law, name, color in (("L", "Local shear", local), ("R", "Section slip", restricted)):
    rows = history[history["law"] == law]
    fixed = rows[(rows["mode"] == "fixed") & (rows["time"] >= 1)]
    cycle = rows[rows["mode"] == "cycle"]
    time = fixed["time"]
    Ec = np.r_[fixed["Ec"][0], cycle["Ec"]]
    energy.plot(time, 1000*Ec, color=color, lw=2.2, label=f"{law}   {name}")
    delta.plot(time, 1.e6*(Ec-fixed["Ec"]), color=color, lw=2.2)
energy.legend(loc="lower center", frameon=False)
energy.set(title="A    Cohesive storage during the cycle", ylabel="Energy (mJ/m²)")
delta.set(title="B    Effect of the prescribed shape change", ylabel="Cycle − fixed (µJ/m²)")
for ax in (energy, delta):
    ax.set(xlabel="Time (s)", xlim=(1, 2), xticks=np.arange(1, 2.1, .25))
    ax.axvline(1.5, ls=":", color="#7f8f9d", zorder=0)
# Reflection across the lobe center gives equal phase errors for
# first and worst. The resistance differs at the two station coordinates.
row = cut[np.isclose(cut["y"], .37605516384)]
x = row["x"]
phase.plot(x, row["exact"], "-", color=ink, label="Exact shift", lw=2.1)
phase.plot(x, row["unbounded"], "o--", color="#287e6c", ms=4, label="Without bound")
phase.plot(x, row["bounded"], "o-", color=accent, ms=4, label="Bounded DG")
phase.legend(frameon=False)
phase.set(title="C    Incoming phase after 5 ms", ylabel="Phase (dimensionless)", ylim=(-.0005, .008))
stress.plot(x, row["rigid"], "o-", color=local, ms=4)
stress.axhline(600, color=accent, ls="--", lw=1.3)
stress.text(.904, 633, "600 Pa limit", color=accent, ha="center")
stress.set(title="D    Rigid midpoint error on the same cut", ylabel="Shear stress error (Pa)", ylim=(-220, 800))
for ax in (phase, stress):
    ax.axvspan(.875, .90625, color="#d8e3ed", alpha=.38, lw=0, zorder=-1)
    ax.set(xlim=(.862, .919), xlabel="Horizontal coordinate (m)")
fig.savefig(sys.argv[2], dpi=165)
