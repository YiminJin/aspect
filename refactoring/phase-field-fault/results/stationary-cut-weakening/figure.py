"""Plot only physical locations shared by the compared spaces."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from collect import load, profile, subset

here = Path(__file__).resolve().parent
data = here/"data"
locked, fitted = load(data/"central.csv"), load(data/"fitted_cost.csv")
runs, probes = load(data/"runs.csv"), load(data/"probes.csv")
strong = load(data/"strengthening.csv")
ink, blue, orange, green = "#182e44", "#355d9d", "#c24c1b", "#007567"

plt.rcParams.update({"font.size": 10, "axes.labelcolor": ink, "text.color": ink,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#bccad2", "xtick.color": ink, "ytick.color": ink,
                     "legend.frameon": False, "axes.titleweight": "bold"})
fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.3), layout="constrained")
a, b, c, d = axes.ravel()
for ax in axes.ravel():
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce5ea", lw=.8)
    ax.tick_params(length=3)

a.set_title("A   Locked traction at 4D", loc="left", pad=10)
c.set_title("C   Final slip at a = 0.009", loc="left", pad=10)
s = 5*np.arange(-20, 21)
for ax, source, field, factor, ordinate, key in (
        (a, locked, "locked_MPa", 1000, "Difference from N = 64  (kPa)", {"n":32}),
        (c, probes, "slip_um", 1, "Difference from N = 64  (µm)", {"order":4})):
    fine = profile(source, field, space="uniform", **key)
    ax.axhline(0, lw=1, color=ink)
    for name, label, color, style in (("coarse", "N = 32", blue, "-"),
                                       ("interior", "Interior", orange, "--"),
                                       ("edge", "Long edges", green, "-")):
        signal = profile(source, field, space=name, **key)-fine
        ax.plot(s, factor*signal, style, color=color, lw=2, label=label)
    ax.set(xlim=(-100, 100), xticks=np.arange(-100, 101, 25), xlabel="Position along fault  (mm)",
           ylabel=ordinate)
    ax.margins(y=.1)
a.legend(loc="upper center", ncol=3, fontsize=9)
a.set_ylim(top=a.get_ylim()[1]*1.15)
c.set_ylim(top=c.get_ylim()[1]*1.15)
c.legend(loc="upper center", ncol=3, fontsize=9)

b.set_title("B   Mean over the central 200 mm", loc="left", pad=10)
mesh = [32, 40, 48, 64, 80, 96]
means = [np.mean(profile(locked, "locked_MPa", n=n if n<64 else n//2,
                         space="coarse" if n<64 else "uniform")) for n in mesh]
b.plot(mesh, means, "o-", color=blue, lw=2, label="Cartesian, fitted quadrature")
aligned = subset(fitted, order=8)
b.plot([int(r["n"]) for r in aligned], [float(r["mean_MPa"]) for r in aligned],
       "s-", color=green, lw=2, label="Faces aligned to band")
b.set(xticks=mesh, xlabel="Grid size N", ylabel="Locked traction  (MPa)", ylim=(51.21, 51.37))
b.legend(loc="upper right", fontsize=9)

d.set_title("D   Work increase from a = 0.0137 to 0.009", loc="left", pad=10)


def work(n, a):
    if n == 64:
        row, = subset(strong if a == .0137 else runs, space="uniform", order=4)
    else:
        row, = subset(runs, n=n, order=8, a=a, split=32)
    return float(row["work"])

sizes = [16, 32, 64]
change = [work(n, .009)-work(n, .0137) for n in sizes]
d.plot(sizes, change, "o-", color=orange, lw=2)
for n, value in zip(sizes, change):
    d.annotate(f"{value:.3f}", (n, value), xytext=(9 if n == 32 else 0, 11),
               textcoords="offset points", ha="center")
d.set(xticks=sizes, ylim=(17.55, 20.65), xlim=(11, 69), xlabel="Grid size N",
      ylabel="Additional work through 13D  (J/m)")
fig.savefig(here/"comparison.png", dpi=175, facecolor="white")
