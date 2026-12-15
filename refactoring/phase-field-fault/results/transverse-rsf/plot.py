"""Regenerate the figures from the reported measurements."""
import csv

import matplotlib.pyplot as plt
import numpy as np


def select(file, *keys, **criteria):
    with open(file+".csv") as handle:
        rows = csv.DictReader(handle)
        return np.array([[float(r[k]) for k in keys] for r in rows
                         if all(r[key] == str(value) for key, value in criteria.items())]).T


ink = "#173450"
blue = "#166a9f"
rust = "#b74320"
teal = "#007764"
plum = "#7b4595"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#b9c7d0", "text.color": ink, "axes.labelcolor": ink,
                     "axes.titleweight": "bold", "axes.titlepad": 11, "legend.frameon": False,
                     "xtick.color": ink, "ytick.color": ink, "lines.linewidth": 2.0,
                     "legend.fontsize": 9})


def grid(axes):
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e5ebef")


fig, axes = plt.subplots(2, 2, figsize=(11.3, 7.65), layout="constrained")
fig.get_layout_engine().set(w_pad=.12, h_pad=.13)
grid(axes)
left, right = axes[0]
left.set_title("A    Odd perturbation, exact normalization", loc="left")
for law, color, name, style in [("free", blue, "Independent, K = 0", "-"),
                                ("exact", rust, "Independent, K = G/I", "--")]:
    time, high, low = select("history", "year", "center_nm_s", "flank_nm_s",
                             test="odd", law=law, offset=.5)
    left.plot(time, high, style, color=color, label=name)
    left.plot(time, low, style, color=color)
left.axhline(1., color=ink, lw=1.3, label="Shared section")
left.set(xlabel="Time (yr)", ylabel="Local speed (nm/s)", xlim=(0, 8), ylim=(0, 2))
left.legend(loc="upper left")

right.set_title("B    Unperturbed loading, center sampled", loc="left")
for law, color, name in [("obstacle", teal, "Obstacle"), ("Fei", plum, "Fei, AT1")]:
    time, center, flank = select("history", "year", "center_nm_s", "flank_nm_s",
                                 test="long", law=law, offset=0)
    right.semilogy(time, center, color=color, label=name+" center")
    right.semilogy(time, flank, "--", color=color, label=name+" flank")
right.axhline(1., color=ink, lw=1.3)
right.set(xlabel="Time (yr)", ylabel="Local speed (nm/s)", xlim=(0, 32), ylim=(5.e-5, 300))
right.legend(ncol=2, loc="center right", bbox_to_anchor=(1, .47))

left, right = axes[1]
left.set_title("C    Where the inelastic slip accumulates", loc="left")
for law, name, color in [("Fei", "Fei, AT1", plum), ("obstacle", "Obstacle", teal)]:
    for offset, style, marker in [(0, "-", "o"), (.5, "--", "s")]:
        n, slip = select("stacks", "n", "center_slip_m", law=law, test="long", offset=offset)
        left.plot(n, slip, style, color=color, marker=marker,
                  label=name+(" on center" if not offset else " half shift"))
left.axhline(1.0098432, color=ink, lw=1.3)
left.set(xticks=[16, 32, 64], xlabel="Intervals per 800 m", ylabel="Near-center slip after 32 yr (m)")
left.legend(loc="upper left")

right.set_title("D    Obstacle measure on the shifted grid", loc="left")
n, ratio, missed, extended = select("normalization", "n", "diffusion_ratio",
                                     "missed_peak", "extended", half_extent_m=8000, offset=.5)
for keep, name, color, style in [(ratio == 1.e6, "Fixed diffusion ratio", teal, "o-"),
                                 (ratio == 1.e6*(n/32)**2, "Fixed extension length", blue, "s--")]:
    right.plot(n[keep], extended[keep], style, color=color, label=name)
right.plot(n[ratio == 1.e6], missed[ratio == 1.e6], ":", color=rust, label="Uniform sampled peak")
right.set_xscale("log", base=2)
right.set_xticks([16, 32, 64, 128, 256], labels=["16", "32", "64", "128", "256"])
right.set(xlabel="Intervals per 800 m", ylabel="Integrated weight W", ylim=(.99, 1.26))
right.legend()
fig.savefig("sliding.png", dpi=160)

fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.7), layout="constrained")
grid(axes)
left, right = axes
left.set_title("A    Rotated 23°, shifted grid", loc="left")
s, rate, exact = select("rate_64", "position_m", "rate_m_s", "exact_m_s")
left.axvspan(-.5, .5, color="#edf3f7")
left.plot(s, exact*1.e9, color=ink, lw=3, label="Analytical")
left.plot(s, rate*1.e9, "--", color=teal, label="h = 1/64 m")
s, rate = select("rate_4", "position_m", "rate_m_s")
left.scatter(s, rate*1.e9, color=rust, s=15, label="h = 1/4 m")
left.set(xlabel="Along-strike coordinate (m)", ylabel="Signed section rate (nm/s)")
left.legend(loc="upper left")
right.set_title("B    Error across angles and shifts", loc="left")
n, errors = select("sections", "n", "rms_U")
n = np.unique(n)
lo, hi = errors.reshape(-1, len(n)).min(axis=0), errors.reshape(-1, len(n)).max(axis=0)
right.fill_between(1/n, lo, hi, color=teal, alpha=.3, label="Range over 8 grids")
right.loglog(1/n, hi, "o-", color=teal, label="Maximum")
right.loglog(1/n, .25/n**2, "--", color=ink, label="Second order")
right.set_xticks(1/n, labels=["1/4", "1/8", "1/16", "1/32", "1/64"])
right.tick_params(axis="x", which="minor", labelbottom=False)
right.set(xlabel="Cell width h (m)", ylabel="RMS speed error (nm/s)")
right.legend(loc="upper left")
fig.savefig("rotation.png", dpi=160)
