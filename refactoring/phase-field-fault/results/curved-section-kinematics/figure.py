"""The geometry, a zero-wall mode and independent Cartesian refinement."""
import csv
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

from geometry import Tube, width


def plot(folder):
    def read(table):
        with (folder / (table+".csv")).open() as stream:
            return list(csv.DictReader(stream))

    blue, red, teal = "#24629b", "#b4481d", "#007568"
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#90a3b1", "axes.titleweight": "bold",
                         "text.color": "#193946", "axes.labelcolor": "#193946"})
    fig, (strip, trace, mesh) = plt.subplots(1, 3, figsize=(12, 3.55), layout="constrained")
    tube = Tube("ellipse")
    u = np.linspace(0., 2*np.pi, 501)
    strip.set_title("A   Fixed normal sections", loc="left")
    strip.set_aspect("equal")
    for sign, color in ((1., "#a3d9d3"), (-1., "white")):
        strip.fill(*(100*tube.points(u, sign*width)).T, facecolor=color, edgecolor=teal)
    strip.plot(*(100*tube.points(u, 0.)).T, color=teal, lw=.9)
    for t in u[:-1:10]:
        strip.plot(*(100*tube.points(t, np.array([-width, width]))).T, lw=.7, color="#4c8b89")
    strip.plot(*(100*tube.points(u[:126], 0.)).T, lw=3, color=red)
    strip.text(0., 0., "Trace in B\nfirst quarter", color=red, ha="center", va="center")
    strip.set(xlabel="x  (cm)", ylabel="y  (cm)", xticks=[-10, 0, 10], yticks=[-8, 0, 8])

    trace.set_title("B   Stationary faces, finite shear", loc="left")
    rows = [r for r in read("trace") if r["shape"] == "ellipse" and float(r["s_m"]) <= tube.length/4]
    t = np.linspace(0., np.pi/2, 501)
    x, w = np.polynomial.legendre.leggauss(36)
    normal = tube.normal_rate(t[:, None], x*width, "stream")[0] @ w*width
    trace.plot(100*tube.arc(t), 1000*normal, color=red, lw=2, label="Normal correction N")
    trace.scatter([100*float(r["s_m"]) for r in rows], [1000*float(r["FE_total_m_s"]) for r in rows],
                  facecolor="white", edgecolor=blue, s=19, zorder=4, label="Q2 shear integral")
    trace.axhline(0, ls="--", color="#5b6975", label="Face term W")
    trace.set(xlabel="Arclength  (cm)", ylabel="Rate  (mm/s)", ylim=(-1.25, 2.25))
    trace.legend(frameon=False, loc="upper right", fontsize=8.5)

    mesh.set_title("C   Nonzero face velocity", loc="left")
    rows = [r for r in read("mesh") if r["case"] == "combined" and r["shape"] == "ellipse"]
    for key, label, color, marker in (("shear", "Shear integral", teal, "o"),
                                      ("normal", "Normal correction", red, "^"),
                                      ("wall", "Face term", blue, "s")):
        mesh.plot([int(r["cells_per_w"]) for r in rows], [1.e6*float(r[key+"_m_s"]) for r in rows],
                  marker=marker, ms=5, mfc="white", color=color, label=label)
    mesh.set(xscale="log", yscale="log", xlabel="Cells per half-width", ylabel="Max error  (µm/s)")
    mesh.set_xticks([1, 2, 4, 8, 16], labels=["1", "2", "4", "8", "16"])
    mesh.xaxis.set_minor_locator(plt.NullLocator())
    mesh.grid(axis="y", color="#d9e2e7", lw=.6)
    mesh.legend(frameon=False, fontsize=8.5)
    fig.savefig(folder/"kinematics.png", dpi=160)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
