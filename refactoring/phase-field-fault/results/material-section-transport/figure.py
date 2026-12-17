"""One flat transport cycle. The false clock is only a diagnostic."""
import csv
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

from characteristics import Reference, age0, period, tilt, width


def plot(folder):
    with (folder/"history.csv").open() as stream:
        history = [r for r in csv.DictReader(stream) if r["shape"] == "flat" and float(r["source"]) == 0]
    teal, red, blue = "#006e65", "#b54519", "#23639c"
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#97a9b4", "text.color": "#193744",
                         "axes.labelcolor": "#193744", "axes.titleweight": "bold"})
    fig, (geometry, cuts, age) = plt.subplots(1, 3, figsize=(12, 3.8),
                                             gridspec_kw={"width_ratios": [.85, 1.3, 1.1]},
                                             layout="constrained")
    geometry.set_title("A   Maximum forward tilt", loc="left")
    geometry.set(xlabel="Along trace  s  (mm)", ylabel="Offset  z  (mm)",
                 xlim=(-8, 8), ylim=(-10, 10), xticks=[-6, 0, 6])
    z = np.linspace(-width, width, 101)
    shift = tilt(period/4)*z*1000
    geometry.axhspan(-10, 10, color="#e7f1f2")
    for s in range(-10, 11, 2):
        geometry.plot(s+shift, 1000*z, color="#a8c7ca", lw=.8)
    geometry.axhline(0., color="#5f7988", lw=1)
    geometry.plot(shift, z*1000, color=teal, lw=2.5)
    geometry.plot([0, 0], [-10, 10], color=red, ls="--", lw=1.8)
    geometry.text(-.6, 6.4, "Current cut", ha="right", color=red)
    geometry.text(.3, -5.8, "Material\nline", color=teal)
    geometry.scatter([0], [0], color="#142f41", zorder=4, s=18)

    cuts.set_title("B   Opposite changes at s = 0", loc="left")
    cuts.set(xlabel="Elapsed time  (s)", ylabel="Inventory change  (µm)",
             xlim=(0, period), ylim=(-.46, .76))
    cuts.axhline(0., color=teal, lw=2, label="Material line, both signs")
    t = np.linspace(0, period, 301)
    for sign, color, label in [(1, blue, "Current cut, + field"), (-1, red, "Current cut, − field")]:
        ref = Reference("flat", sign, 0.)
        values = [ref.cut(0., tau)[0] for tau in t]
        cuts.plot(t, np.array(values)*1.e6, color=color, label=label)
        points = [r for r in history if int(r["sign"]) == sign]
        clock = [float(r["t_s"]) for r in points]
        cuts.scatter(clock, [float(r["numerical_M_m"])*1.e6 for r in points],
                     s=17, facecolor="white", edgecolor=color, zorder=4)
    cuts.legend(frameon=False, loc="upper right", fontsize=8.5)

    age.set_title("C   One physical clock", loc="left")
    age.set(xlabel="Elapsed time  (s)", ylabel="Age  (s)", xlim=(0, period), ylim=(1, 4.22))
    age.plot(t, age0(0.)+t, color=teal, lw=2.2, label="Material rate")
    age.plot(clock, [float(r["wrong_age_s"]) for r in points], color=red, lw=1.6,
             marker="o", ms=4, mfc="white", label="Cut derivative (incorrect)")
    age.text(.07, 3.9, "True travel  0 µm", color=teal)
    false_travel, _ = ref.false_clock()
    age.text(.07, 3.59, f"False travel  {false_travel*1.e6:.3f} µm", color=red)
    age.legend(frameon=False, loc="center", bbox_to_anchor=(.60, .45), fontsize=8.3)
    for ax in (cuts, age):
        ax.grid(axis="y", color="#d9e2e7", lw=.6)
        ax.set_axisbelow(True)
    fig.savefig(folder/"transport.png", dpi=165)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
