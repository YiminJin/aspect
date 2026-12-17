"""Plot original rows, regular-grid endpoints and fixed-slip section results."""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, LogFormatterMathtext, NullFormatter

from obstacle import Obstacle, limit

out = Path(sys.argv[1])


def data(name):
    return np.genfromtxt(out/(name+".csv"), delimiter=",", names=True, encoding="utf8", dtype=None)


colors = {6: "#b54517", 70: "#006a85"}
ink = "#1e3249"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "text.color": ink, "axes.labelcolor": ink, "legend.frameon": False})
fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.4), layout="constrained")
for ax, label in zip(axes.flat, ("A   Intact directional test", "B   Slip after release",
                                 "C   First positive branch", "D   Midpoint time refinement")):
    ax.set_title(label, loc="left", fontsize=12, weight="bold", pad=10)
    ax.grid(color="#d9e1e6", linewidth=.65)
    ax.set_axisbelow(True)

ax = axes[0, 0]
ob = Obstacle(64)
S = np.linspace(70, 90, 121)
ax.axvspan(85, 90, color="#f9e8dc")
ax.axhline(0, color=ink, lw=.8)
ax.plot(S, [ob.intact(s) for s in S], color=ink, lw=2)
for s, label, offset in [(80, "Midpoint", (0, 12)), (85, "Equality", (-42, -19)),
                         (90, "Invalid", (-55, -2))]:
    ax.plot(s, ob.intact(s), "o", color=colors[6] if s == 90 else colors[70])
    ax.annotate(label, (s, ob.intact(s)), xytext=offset, textcoords="offset points")
ax.set(xlabel="Trial shear S (MPa)", ylabel="Normalized intact row", xticks=np.arange(70, 91, 5))

ax = axes[0, 1]
trace, continuous = data("trajectory"), data("continuous")
for N in colors:
    rows = trace[trace["N"] == N]
    ax.semilogy(rows["S"], rows["U"]*1.e-6, lw=2, color=colors[N], label=f"N = {N} MPa")
    marker = continuous[(continuous["N"] == N) & (continuous["order"] == 48)
                        & (continuous["label"] == "10nm")]
    ax.scatter(marker["S"], [1.e-8], color=colors[N], edgecolor="white", zorder=4)
ax.axhline(1.e-8, color=ink, linewidth=.8, linestyle="--")
ax.text(109, 2.e-7, "10 nm", ha="center")
ax.set(xlabel="Trial shear S (MPa)", ylabel="Endpoint slip U (m)", ylim=(1.e-37, 1.e-5))
ax.yaxis.set_major_locator(FixedLocator(10.**np.arange(-35, -4, 5)))
ax.yaxis.set_major_formatter(LogFormatterMathtext())
ax.legend(loc="lower right", frameon=True, edgecolor="none", framealpha=1)

ax = axes[1, 0]
x = np.linspace(-2.5, 2.5, 501)
ax.plot(x, limit(x), color=ink, lw=2, label="One-sided continuum limit")
ob = Obstacle(32)
phase = ob.solve(5.e-27, ob.zero)
s = ob.mesh
ax.plot(s.x[::3], (s.P@phase.y)[::3], "o", color=colors[70], markersize=4,
        markerfacecolor="white", label="DGQ2, 32 cells")
ax.set(xlim=(-2.5, 2.5), ylim=(-.05, 1.08), xlabel="Transverse distance r / ℓ",
       ylabel="Scaled phase y = d / u")
ax.legend(loc="upper right")

ax = axes[1, 1]
compare = data("comparison")
for N in colors:
    rows = compare[(compare["N"] == N) & (compare["cells"] == 128) & (compare["S"] == 90)]
    ax.loglog(rows["cap"]*2000, abs(rows["U_relative"]), "o-", color=colors[N],
              label=f"N = {N} MPa")
ax.loglog([20, 90], [.0015, .0015*(90/20)**2], "--", color=ink, lw=1.2, label="Slope 2")
ax.set(xlabel="Step duration (µs)", ylabel="Relative slip error at S = 90 MPa")
durations = [15.625, 31.25, 62.5, 125, 250, 500]
ax.set_xticks(durations, [str(t) for t in durations])
ax.xaxis.set_minor_formatter(NullFormatter())
ax.legend(loc="lower left")
fig.savefig(out/"activation.png", dpi=165)
