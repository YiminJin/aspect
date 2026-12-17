"""Render the review figure entirely from archived tables."""
import csv
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np


def series(path):
    result = {}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            case = row.pop("case")
            for key, entry in row.items():
                result.setdefault(case, {}).setdefault(key, []).append(float(entry or "nan"))
    return {name: {k: np.array(v) for k, v in table.items()} for name, table in result.items()}


def profile(ax, table, us, **style):
    cells = table["us"] == us
    t = np.linspace(0., 1., 51)[:, None]
    a, b, c = (table[k][cells] for k in "abc")
    v = (1-t)**2*a+2*t*(1-t)*b+t*t*c
    s = (table["cell"][cells]+t)*table["width"][cells]
    ax.plot(s.T.ravel(), v.T.ravel(), **style)


def plot(folder):
    data = series(folder/"samples.csv")
    profiles = series(folder/"profiles.csv")
    slip = series(folder/"sliding.csv")
    low, high = "4-0-6-30-64", "4-0-6-82-64"
    shifted = "4-2-6-82-64"
    ink, blue, orange, green, gold = "#183248", "#2167aa", "#c34623", "#047e70", "#976514"
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#acb9c3", "font.size": 10, "legend.fontsize": 9,
                         "legend.frameon": False, "axes.labelcolor": ink, "text.color": ink,
                         "ytick.color": ink, "xtick.color": ink, "mathtext.fontset": "dejavusans"})
    fig, panels = plt.subplots(2, 2, figsize=(12, 8.3))
    fig.subplots_adjust(left=.085, right=.976, top=.89, bottom=.085, wspace=.24, hspace=.39)
    fig.text(.085, .95, "Finite seed on a stationary plane", fontsize=17, weight="bold")
    fig.text(.975, .95, "N = 6 MPa     /     ℓ = 62.5 mm", fontsize=11, ha="right")
    A, B, C, D = panels.flat
    for ax, title in zip(panels.flat, ("A    Centerline damage", "B    Connected contours",
                                       "C    Slip beyond the initial tip", "D    Energy during the 82 MPa hold")):
        ax.set_title(title, loc="left", weight="bold", pad=10, fontsize=12)
        ax.grid(axis="y", color="#dde5eb", lw=.75)
        ax.set_axisbelow(True)
    profile(A, profiles[low], 16, label="30 MPa, 16 µs", color=blue, lw=2.6)
    profile(A, profiles[high], 0, label="relaxed seed", color=ink, ls="--", lw=1.6)
    profile(A, profiles[high], 8, label="82 MPa, 8 µs", color=gold, lw=1.6)
    profile(A, profiles[high], 16, label="82 MPa, 16 µs", color=orange, lw=2.3)
    profile(A, profiles[shifted], 16, label="82 MPa, shifted, 16 µs", color=ink, ls=":", lw=1.6)
    A.set_yscale("symlog", linthresh=.001)
    A.set_yticks([0., .001, .002, .02, .1], ["0", ".001", ".002", ".020", ".100"])
    for level in (.002, .02):
        A.axhline(level, color=ink, ls=":", lw=.85)
    A.axvline(data[low]["edge"][0], lw=1, color="#8395a3")
    A.set(xlim=(.8, 2.45), ylim=(-.00007, .15), xlabel="Distance from seed center  s/ℓ", ylabel="Phase  d")
    A.legend(loc="upper right", borderaxespad=.05, frameon=True, framealpha=1, edgecolor="none")
    for ax in (B, C):
        ax.axvspan(8, 16, color="#edf3f7", zorder=-2)
        ax.set_xlabel("Time  (µs)")
    for key, ls, level in (("outer", "-", ".002"), ("inner", "--", ".020")):
        for case, color, load in ((low, blue, 30), (high, orange, 82)):
            history = data[case]
            B.plot(history["us"], history[key], ls, color=color, lw=2.1,
                   label=f"{load} MPa, d = {level}")
        for case, marker in ((shifted, "x"), ("3-0-6-82-128", "o")):
            r = data[case]
            B.plot(r["us"], r[key], marker, ms=4, color=ink, mfc="none")
    B.set(xlim=(0, 16), ylim=(.95, 2.15), ylabel="Distance from seed center  s/ℓ")
    B.legend(loc="upper left")
    for j, color, offset in ((4, ink, "0"), (1, green, "0.25"), (2, orange, "0.5"), (3, blue, "1")):
        for case, ls in ((high, "-"), (shifted, "--")):
            r = slip[case]
            C.plot(r["us"], r[f"U{j}"]*1.e9, ls, color=color, lw=1.9,
                   label=f"+{offset} ℓ" if case == high else None)
    C.set_yscale("symlog", linthresh=5.)
    C.set_yticks([0., 10., 100., 1000., 10000.], ["0", "10", "100", "1,000", "10,000"])
    C.axhline(10., color=ink, ls=":", lw=1.)
    C.set(xlim=(2, 16), ylim=(-.5, 14000), ylabel="Section slip  U  (nm)")
    C.legend(loc="upper left", ncol=2)
    history = data[high]
    hold = history["us"] >= 8
    for k, sign, color, label in (("bulk", -1, ink, "bulk released"), ("spring", 1, green, "recoverable shear"),
                                  ("fracture", 1, orange, "AT1"), ("radiation", 1, gold, "radiation"),
                                  ("friction", 1, blue, "friction")):
        v = history[k][hold]
        D.plot(history["us"][hold], sign*(v-v[0]), "-o", color=color, ms=4, lw=2, label=label)
    D.set(xlim=(8, 16), ylim=(-3, 155), xlabel="Time  (µs)", ylabel="Change since 8 µs  (J/m)")
    D.legend(loc="upper left")
    fig.savefig(folder/"finite-seed.png", dpi=165)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
