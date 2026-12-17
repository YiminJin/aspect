"""Regenerate Stage 18E figures from CSV alone."""
from csv import DictReader
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def read(name):
    with (source/(name+".csv")).open() as f:
        return list(DictReader(f))


def finish(fig, name):
    fig.savefig(dest/(name+".png"), dpi=155, facecolor="white")
    plt.close(fig)


def setup(rows, cols, title, legend, **kwargs):
    fig, axes = plt.subplots(rows, cols, **kwargs)
    fig.subplots_adjust(top=.832, bottom=.095, left=.084, right=.975, hspace=.48, wspace=.26)
    fig.suptitle(title, fontweight="bold", fontsize=15, y=.984)
    fig.legend(handles=legend, loc="upper center", ncol=len(legend), frameon=False,
               bbox_to_anchor=(.5, .94), handlelength=2.2, columnspacing=1.35)
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e1e7ec", linewidth=.75)
        ax.spines[["right", "top"]].set_visible(False)
    return fig, axes


def walls():
    data = {(r["rectangle"], r["grid"], r["factor"], r["tag"]): r
            for r in read("effects") if r["T"] == "8" and r["field"] == "L225"}
    effects = [("W_low", "#095991", "W at low H"), ("W_high", "#53a0c0", "W at high H"),
               ("H_low", "#bd491f", "H at low W"), ("H_high", "#f8964c", "H at high W"),
               ("joint", "#195840", "Both"), ("interaction", "#75528e", "Interaction")]
    legend = [Line2D([], [], color=c, lw=6, label=s) for k, c, s in effects]
    fig, axes = setup(2, 2, "Change in absolute travel at 2.25 ℓ  ·  8 µs ramp", legend,
                      figsize=(11.9, 7.5))
    for row, (rect, title) in enumerate((("small", "6–8 × 4–6"), ("large", "9–12 × 6–8"))):
        for col, (match, values, xlabel) in enumerate((("h", (16, 24, 32), "Time into hold (µs)"),
                                                     ("u", (55, 65, 70), "Core slip (µm)"))):
            ax = axes[row, col]
            ax.axhline(0, color="#313e4d", lw=.9)
            for i, (key, color, _) in enumerate(effects):
                x = np.arange(3)+(i-2.5)*.132
                for grid, refinement in (("3", "1"), ("4", "1"), ("3", "2")):
                    if rect == "large" and refinement == "2":
                        continue
                    y = [1.e6*float(data[rect, grid, refinement, match+str(v)][key]) for v in values]
                    if grid == "4":
                        ax.scatter(x, y, color="#1d2832", marker="_", s=49, lw=1.55, zorder=4)
                    elif refinement == "2":
                        ax.scatter(x, y, marker="o", facecolor="white", edgecolor="#13212e",
                                   s=15, lw=.75, zorder=5)
                    else:
                        ax.bar(x, y, width=.116, color=color, zorder=2)
            ax.set_title("Half-box  "+title+" ℓ", loc="left")
            ax.set_xticks(np.arange(3), values)
            ax.set(xlabel=xlabel, ylabel="Δ travel (µm)")
            ax.margins(y=.12)
            if match == "h":
                ax.set_ylim(bottom=-.04*ax.get_ylim()[1])
    finish(fig, "walls")


def refinement():
    variants = [("3", "3", "1", "0", "#15608c", "o"), ("3 half step", "3", "2", "0", "#cc6434", "+"),
                ("4", "4", "1", "0", "#008871", "s"), ("4 half step", "4", "2", "0", "#b11852", "x"),
                ("4s", "4", "1", "2", "#9067ac", "D"), ("5", "5", "1", "0", "#1b273a", ".")]
    legend = [Line2D([], [], marker=m, color=c, label=label, mfc="none" if m in "osD" else c)
              for label, _, _, _, c, m in variants]
    fig, axes = setup(2, 2, "Finite front and wake  ·  6 × 4 ℓ half-box  ·  8 µs ramp", legend,
                      figsize=(11.3, 7.65))
    xy = {(r["case"], r["tag"]): r for r in read("snapshots")}
    wake = {(r["case"], r["tag"], r["s"]): r for r in read("wake")}
    u = [55, 60, 65, 70]
    for label, grid, factor, shift, color, marker in variants:
        case = f"8-{grid}-82-6-{factor}-6-4-{shift}-0-32"
        style = dict(color=color, marker=marker, lw=1.15, ms=6.2 if marker != "D" else 4.6,
                     mfc="none" if marker in "osD" else color)
        for ax, level in zip(axes[0], ("002", "020")):
            for direction, ls in (("s", "-"), ("r", "--")):
                ax.plot(u, [float(xy[case, "u"+str(x)][direction+level]) for x in u], ls=ls, **style)
            ax.set(title="."+level+" contour    ·    strike (solid), normal (dashed)",
                   ylabel="Connected half-length (ℓ)")
        for ax, site in zip(axes[1], ("1.5", "1.75")):
            for level, ls in (("050", "-"), ("100", "--")):
                values = []
                for x in u:
                    r = wake[case, "u"+str(x), site]
                    traces = [float(r[k+level]) for k in ("minus", "plus")]
                    values.append(min(traces) or np.nan)
                    if max(traces) != min(traces) and max(traces):
                        ax.vlines(x, min(traces), max(traces), color=color, lw=1.1)
                ax.plot(u, values, ls=ls, **style)
            ax.set(title="Wake at "+site+" ℓ    ·    .050 (solid), .100 (dashed)",
                   ylabel="Normal half-width (ℓ)")
            ax.set_ylim(0, 1.13)
    axes[1, 1].text(.95, .12, ".100 absent", transform=axes[1, 1].transAxes, ha="right")
    for ax in axes.flat:
        ax.set(xticks=u, xlabel="Core slip (µm)")
    finish(fig, "refinement")


def clocks():
    data = read("sections")
    colors = ("#135f8b", "#bb522a")
    legend = [Line2D([], [], color=c, label=ramp+" µs", lw=2) for c, ramp in zip(colors, ("8", "800"))]
    legend.extend([Line2D([], [], color="#253e54", marker=marker, ls=ls, label=label)
                   for label, marker, ls in (("Survival B", "o", "-"), ("Source Q", "s", "--"))])
    fig, axes = setup(1, 2, "Where does the age come from?   ·   6 × 4 ℓ, grid 3, 70 µm core slip",
                      legend, figsize=(11, 5.1))
    fig.subplots_adjust(bottom=.15, top=.79)
    for c, ramp in zip(colors, ("8", "800")):
        rows = [r for r in data if r["case"] == ramp+"-3-82-6-1-6-4-0-0-32" and r["tag"] == "u70"
                and r["x"] not in ("mean", "0.01")]
        x = [float(r["x"]) for r in rows]
        for key, marker, ls in (("B", "o", "-"), ("Q", "s", "--")):
            axes[0].semilogy(x, [float(r[key]) for r in rows], ls=ls, marker=marker, color=c, ms=4)
        axes[1].plot(x, [float(r["fraction"])*100 for r in rows], color=c, marker="o", ms=4)
    axes[0].set(ylabel="Age contribution (s)")
    axes[1].set(ylabel="Survival as share of age (%)", ylim=(-5, 105))
    for ax in axes:
        ax.set(xlabel="Strike coordinate (ℓ)", xticks=[1.5, 1.75, 2, 2.25, 2.5])
        ax.axvspan(2, 2.5, color="#eff4ee", zorder=-1)
    finish(fig, "clocks")


if __name__ == "__main__":
    source, dest = map(Path, sys.argv[1:])
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
                         "text.color": "#172d42", "axes.labelcolor": "#233b4c"})
    walls()
    refinement()
    clocks()
