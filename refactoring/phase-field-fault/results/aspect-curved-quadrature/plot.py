"""Plot ASPECT's actual clipped sections and cell minima in the rising case."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle
import numpy as np

from reference import KF

base = Path(sys.argv[1])/"36-1-normal"
target = Path(sys.argv[2])
st = np.loadtxt(base/"p84.stations")
spans = np.loadtxt(base/"p84.spans")
h = .75/36
box = (-.375, .375, -.25, .25)
corner = (-.375+9*h, -.25+h)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "axes.labelcolor": "#243647", "xtick.color": "#243647", "ytick.color": "#243647"})
fig, grid = plt.subplots(2, 2, figsize=(12.4, 8.7), layout="constrained")
fig.suptitle("A fixed Cartesian mesh and a rising fault guide", fontsize=16, fontweight="bold")


def mark(ax):
    ax.add_patch(Rectangle(corner, h, h, fill=False, edgecolor="#170e26", linewidth=1.5, zorder=6))
    ax.set(xlabel="x (m)", ylabel="y (m)", aspect="equal")


x, y = np.arange(37)*h-.375, np.arange(25)*h-.25
for ax in grid[0]:
    ax.vlines(x, -.25, .25, color="#cfd7dd", lw=.53)
    ax.hlines(y, -.375, .375, color="#cfd7dd", lw=.53)
    mark(ax)
ax = grid[0, 0]
selected = np.searchsorted(st[:, 5], (x[1:]+x[:-1])/2)
rays = st[selected, None, 5:7]+st[selected, 13:15, None]*st[selected, None, 9:11]
ax.add_collection(LineCollection(rays, colors="#27758b", linewidths=.9))
ax.plot(st[:, 5], st[:, 6], color="#ae4619", lw=2.5)
ax.set(xlim=box[:2], ylim=box[2:], title="A    Guide and selected full-depth normals")
ax = grid[0, 1]
k = np.repeat(np.arange(len(st)), st[:, 15].astype(int))
ids = np.unique(k[spans[:, 0] == 45])
selected = ids[np.linspace(1, len(ids)-2, 8).astype(int)]
take = np.isin(k, selected)
cuts = st[k[take]]
lines = cuts[:, None, 5:7]+spans[take, 1:, None]*cuts[:, None, 9:11]
ax.add_collection(LineCollection(lines, colors=np.where(spans[take, 0] == 45, "#ae4619", "#27758b"),
                                 linewidths=1.2))
ax.scatter(*lines[:, 0].T, s=9, c="#153950", zorder=4)
ax.set(xlim=(corner[0]-1.75*h, corner[0]+2.75*h), ylim=(-.25, -.25+3*h),
       title="B    Face crossings near cell (9, 1)")
ax.annotate("row 411", (corner[0], corner[1]+h), xytext=(-60, 20),
            textcoords="offset points", arrowprops=dict(arrowstyle="->", lw=1.2))

norm = TwoSlopeNorm(vmin=-.22, vcenter=0., vmax=.10)
cmap = LinearSegmentedColormap.from_list("signed",
        ["#a82435", "#e5774b", "#faf5df", "#a2dbce", "#0f5579"])
for ax, rule, title in zip(grid[1], ["pbase", "p84"],
                           ["C    Original strike panels", "D    Splits at every vertex event"]):
    load = np.loadtxt(base/(rule+".rows"))[-36*24*9:]
    margins = 1+load/(KF*h*h/9)
    values = margins.reshape(24, 36, 9).min(axis=2)
    image = ax.imshow(values, origin="lower", extent=box, cmap=cmap, norm=norm, interpolation="nearest")
    mark(ax)
    ax.set_title(title)
    ax.annotate(f"row 411   {margins[411]:+.5f}", (corner[0]+h/2, corner[1]+h),
                xytext=(-50, 26), textcoords="offset points",
                bbox=dict(facecolor="white", edgecolor="none", alpha=.94, pad=3),
                arrowprops=dict(arrowstyle="->", lw=1.3))
fig.colorbar(image, ax=list(grid[1]), orientation="horizontal", pad=.04, shrink=.82,
             aspect=46, label="Minimum normalized margin over nine tests in each cell (dimensionless)",
             ticks=[-.2, -.1, 0, .05, .07, .09], extend="both")
fig.savefig(target, dpi=180)
