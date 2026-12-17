"""Redraw the morning figures using only the portable tables and field samples."""
from pathlib import Path
import csv
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

mpl.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.labelcolor": "#20343d",
                     "text.color": "#172e3a", "figure.dpi": 140, "axes.axisbelow": True})
palette = {8: "#295499", 80: "#ce6113", 800: "#008276"}
times = (8, 80, 800)


def read(data, name, case=None):
    with (data/(name+".csv")).open() as stream:
        return [row for row in csv.DictReader(stream) if case is None or row["case"] == case]


def vector(rows, name):
    return np.array([float(row[name]) for row in rows])


def disk(T):
    return f"{T}-3-82-6-2-6-4-0-0-32"


def save(fig, out, file):
    fig.savefig(out/(file+".png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def curves(data, out):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.4), sharex="col", layout="constrained")
    for T in times:
        records = read(data, "history", disk(T))
        hold = [r for r in records if float(r["time"])*1.e6 >= T-1.e-8]
        for i, key in enumerate(("002", "020")):
            for j, rows in enumerate((hold, records)):
                x = vector(rows, "time")*1.e6-T if j == 0 else vector(rows, "U")*1.e6
                ax = axes[i, j]
                for dim, style in (("s", "-"), ("r", "--")):
                    y = vector(rows, dim+key)
                    ax.plot(x, y, style, color=palette[T], lw=2.2, alpha=.9)
                    if j:
                        ax.scatter(float(hold[0]["U"])*1.e6, float(hold[0][dim+key]),
                                   s=35, marker="o", color=palette[T], zorder=4, ec="white")
                    if T == 800:
                        ax.scatter(x[-1], y[-1], marker="x", s=44, lw=2., color=palette[T], zorder=5)
                ax.axhline(7/3, color="#7f8b8f", lw=.85, zorder=-1)
                ax.grid(alpha=.16)
    for i in range(2):
        axes[i, 0].set_ylabel(f"d = {(.002, .020)[i]:.3f}    half-extent  (ℓ)")
        lim = (min(ax.get_ylim()[0] for ax in axes[i]), max(ax.get_ylim()[1] for ax in axes[i]))
        for ax in axes[i]:
            ax.set_ylim(*lim)
    axes[0, 0].set_title("After the walls stop", loc="left")
    axes[0, 1].set_title("Full histories at matched slip", loc="left")
    axes[1, 0].set_xlabel("Elapsed hold  (µs)")
    axes[1, 1].set_xlabel("Near-center signed slip  (µm)")
    handles = [Line2D([], [], color=palette[t], label=f"{t} µs ramp", lw=2.5) for t in times]
    handles += [Line2D([], [], ls=ls, marker=m, color="#39484b", label=k)
                for ls, m, k in (("-", "", "strike"), ("--", "", "normal"),
                                 ("", "o", "ramp end"), ("", "x", "last admissible"))]
    fig.legend(handles=handles, ncol=7, loc="outside lower center", frameon=False,
               handlelength=1.6, columnspacing=1.4)
    save(fig, out, "contours")


def reflected(quarter):
    half = np.c_[quarter[:, ::-1], quarter]
    return np.r_[half[::-1], half]


def maps(data, out):
    with np.load(data/"fields.npz") as saved:
        initial = reflected(saved["initial"])
        phase = [reflected(saved[f"h{t}"]) for t in times]
        matched = [reflected(saved[f"u{t}"]) for t in times]
    fig, panels = plt.subplots(3, 3, figsize=(11.8, 8.65), layout="constrained")
    for i, (images, title) in enumerate(((phase, "Phase · hold +16 µs"),
                                        ([x-initial for x in phase], "Gain · hold +16 µs"),
                                        (matched, "Phase · slip 70 µm"))):
        limit = max(m.max() for m in (images if i == 1 else phase+matched))
        for j, (image, T) in enumerate(zip(images, times)):
            ax = panels[i, j]
            extent = (-6, 6, -4, 4)
            im = ax.imshow(image, extent=extent, origin="lower", cmap="magma", vmin=0, vmax=limit,
                           interpolation="nearest", aspect="equal")
            ax.contour(phase[j] if i < 2 else matched[j], levels=[.020], extent=extent,
                       origin="lower", colors=["#ace5fc"], linewidths=.9)
            if not i:
                ax.set_title(f"{T} µs ramp", color=palette[T])
            if not j:
                ax.set_ylabel(title+"\nnormal  (ℓ)")
            else:
                ax.set_yticklabels([])
            if i == 2:
                ax.set_xlabel("strike  (ℓ)")
            else:
                ax.set_xticklabels([])
            ax.set_xticks([-6, -3, 0, 3, 6])
            ax.set_yticks([-4, -2, 0, 2, 4])
        fig.colorbar(im, ax=panels[i, :], shrink=.81, pad=.015, label="Δd" if i == 1 else "d")
    save(fig, out, "fields")


def matched(data, out):
    """Resolve the small, spatially structured differences behind nearly coincident curves."""
    fig, panels = plt.subplots(2, 2, figsize=(10.8, 7.3), layout="constrained")
    with np.load(data/"fields.npz") as saved:
        gain = [1.e3*reflected(saved[f"u{t}"]-saved["u8"]) for t in (80, 800)]
    limit = max(abs(x).max() for x in gain)
    errors = read(data, "differences")
    for j, T in enumerate((80, 800)):
        ax = panels[0, j]
        im = ax.imshow(gain[j], extent=(-6, 6, -4, 4), origin="lower", interpolation="nearest",
                       cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="equal")
        ax.set(xlim=(-4, 4), ylim=(-2.7, 2.7), xlabel="strike  (ℓ)", ylabel="normal  (ℓ)")
        ax.set_title(f"{T} µs minus 8 µs  ·  slip 70 µm", color=palette[T])
        ax = panels[1, j]
        for field, region, description, color in (("d", "all", "phase", "#244f85"),
                                                  ("d", "new", "phase beyond end", "#c56524"),
                                                  ("U", "all", "slip", "#048578")):
            rows = [r for r in errors if r["first"] == disk(8) and r["second"] == disk(T)
                    and r["tag"].startswith("u") and r["field"] == field and r["region"] == region
                    and r["rel"]]
            x = [int(r["tag"][1:]) for r in rows]
            ax.semilogy(x, vector(rows, "rel")*100, color=color, label=description, marker=".",
                        linestyle="--" if field == "U" else "-", lw=1.9)
        ax.axhline(2., lw=.9, color="gray")
        corner, = [row for row in read(data, "clocks", disk(T)) if row["tag"] == "h0"]
        ax.axvspan(float(corner["coreU"])*1.e6, 70., color="#8dc2b7", alpha=.17)
        ax.grid(alpha=.15)
        ax.set_xlabel("Near-center slip  (µm)")
        ax.set_ylabel("Relative L² difference  (%)")
    bounds = (min(ax.get_ylim()[0] for ax in panels[1]), max(ax.get_ylim()[1] for ax in panels[1]))
    for ax in panels[1]:
        ax.set_ylim(bounds)
    fig.colorbar(im, ax=panels[0], shrink=.85, pad=.02, label="Phase difference  × 1000")
    fig.legend(*panels[1, 0].get_legend_handles_labels(), ncol=3,
               loc="outside lower center", frameon=False)
    save(fig, out, "matched")


def energy(data, out):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.7), layout="constrained", sharex="row")
    channels = [("bulk", "bulk release", "#1b4656", "-"), ("spring", "shear storage", "#a65214", "-"),
                ("AT1", "global AT1", "#3a8278", "-"), ("friction", "friction", "#a04568", "--"),
                ("radiation", "radiation", "#5661be", "--")]
    for j, T in enumerate(times):
        records = read(data, "history", disk(T))
        ramp = [r for r in records if float(r["time"])*1.e6 <= T+1.e-8]
        x = vector(ramp, "time")*1.e6/T
        ax = axes[0, j]
        ax.plot(x, vector(ramp, "shear")*1.e-6, ls=":", color="#64737c", lw=2.)
        ax.plot(x, vector(ramp, "U")*1.e6, color=palette[T], lw=2.4)
        ax.set_title(f"{T} µs ramp", color=palette[T])
        ax.set_xlabel("Fraction of ramp")
        ax.set_ylim(-2, 88)
        ax.text(.04, .94, f"Wall work  {float(ramp[-1]['wall'])*1.e-3:.2f} kJ/m",
                transform=ax.transAxes, va="top")
        ax.text(.04, .84, f"Slip  {float(ramp[-1]['U'])*1.e6:.2f} µm", transform=ax.transAxes, va="top")
        ax.grid(alpha=.18)
        rows = [r for r in read(data, "clocks", disk(T)) if r["tag"].startswith("h")]
        x = vector(rows, "time")*1.e6-T
        ax = axes[1, j]
        for key, label, color, style in channels:
            v = vector(rows, key)
            y = (v-v[0])*(-1 if key == "bulk" else 1)
            ax.plot(x, y, color=color, lw=2, ls=style, label=label, marker=".", markersize=6)
        ax.set_xlabel("Elapsed hold  (µs)")
        ax.grid(alpha=.18)
        ax.set_xticks([0, 8, 16, 24, 32])
    ceiling = max(ax.get_ylim()[1] for ax in axes[1])
    for ax in axes[1]:
        ax.set_ylim(-.03*ceiling, ceiling)
    axes[0, 0].set_ylabel("Slip (µm)  •  dotted load (MPa)")
    axes[1, 0].set_ylabel("Change from ramp end  (J/m)")
    fig.legend(*axes[1, 0].get_legend_handles_labels(), ncol=5,
               loc="outside lower center", frameon=False)
    save(fig, out, "work")


def limits(data, out):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for n, name, key, label, limit in ((0, "3-0", "margin", "Exterior row / mass scale", 0.),
                                       (1, "2-0", "weak", "Weakening measure", 1.)):
        rows = [r for r in read(data, "stops") if r["case"].startswith(name)]
        ax = axes[n]
        t = vector(rows, "time")*1.e6
        y = vector(rows, key)
        ax.plot(t, y, color="#344c60", lw=2., marker="o")
        ax.scatter(t[-1], y[-1], color="#b64528", zorder=3, s=36)
        ax.set_xticks(t, [f"{x:.5f}".rstrip("0") for x in t])
        ax.axhline(limit, color="#b64528", ls="--")
        ax.set_ylabel(label)
        ax.set_title(("8 × 6, grid 3", "14 × 8, grid 2")[n])
        ax.set_xlabel("Time since loading began  (µs)")
        ax.margins(x=.13)
        ax.grid(alpha=.14)
    ax = axes[2]
    for length, name, color in ((0, "disk", "#295499"), (2, "long", "#008276")):
        case = f"8-3-82-6-1-14-8-0-{length}-32"
        rows = read(data, "history", case)
        edge = float(read(data, "clocks", case)[0]["edge"])
        passage, = [r for r in read(data, "passages", case)
                    if r["site"] == "one" and r["event"] == "020"]
        x = vector(rows, "time")*1.e6
        y = vector(rows, "s020")-edge
        ax.plot(x, y, lw=2., color=color, label=name)
        ax.scatter(float(passage["right"])*1.e6, 1., color=color, ec="white", zorder=3)
    ax.axhline(1., color="#b64528", ls="--")
    ax.set_title("14 × 8, grid 3")
    ax.set_xlabel("Time since loading began  (µs)")
    ax.set_ylabel(".020 beyond relaxed end  (ℓ)")
    ax.grid(alpha=.14)
    ax.legend(frameon=False)
    save(fig, out, "limits")


if __name__ == "__main__":
    data, out = map(Path, sys.argv[1:])
    for plot in (maps, curves, matched, energy, limits):
        plot(data, out)
