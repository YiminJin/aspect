"""Render the figures from the archived tables, without FE scratch output."""
import csv
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

tables, out = map(Path, sys.argv[1:])
ink, muted, blue, rust, green = "#152f40", "#466374", "#0865a5", "#c34e0c", "#008473"
plt.rcParams.update({"font.size": 10, "text.color": ink, "axes.labelcolor": muted,
                     "xtick.color": muted, "ytick.color": muted, "axes.spines.right": False,
                     "axes.spines.top": False, "axes.edgecolor": "#a3b8bf",
                     "axes.titlesize": 12, "axes.titleweight": "bold"})


def read(name):
    with (tables/f"{name}.csv").open() as stream:
        return list(csv.DictReader(stream))


def field(rows, key):
    return np.array([float(row[key]) for row in rows])


def canvas(rows, cols, title, sub, width=12, height=7):
    fig, axes = plt.subplots(rows, cols, figsize=(width, height))
    fig.subplots_adjust(top=.80, left=.08, right=.97, bottom=.095, hspace=.48, wspace=.27)
    fig.text(.035, .937, title, fontsize=18, weight="bold")
    fig.text(.035, .885, sub, fontsize=11, color=muted)
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e2e9ec")
        ax.tick_params(length=0, pad=5)
    return fig, axes


def line(color, label, style="-"):
    return Line2D([], [], color=color, label=label, ls=style, lw=2.3)


def profiles():
    rows = [r for r in read("profile") if r["case"] == "wave" and float(r["x"]) == .01 and float(r["H"]) > 0]
    fig, axes = canvas(2, 3, "Through the band beneath the fastest wall region",
                       "Wave load at x = 0.01 m    /    Physical midpoint 0.984375 s    /    Half-width 0.5 m")
    fig.legend(handles=[line(blue, "Local"), line(rust, "Restricted", "--")],
               loc="upper right", bbox_to_anchor=(.98, .976), frameon=False, ncol=2)
    fields = [("q", "Slip shear rate  (s⁻¹)"), ("a", "Recoverable shear  (1)"),
              ("velocity", "Tangential velocity  (m/s)"), ("t", "Resolved shear  (Pa)"),
              ("cohesion", "Cohesive traction  (Pa)")]
    for ax, (key, title) in zip(axes.flat, fields):
        ax.set_title(title, pad=10)
        for law, color, style in (("L", blue, "-"), ("R", rust, "--")):
            group = [r for r in rows if r["law"] == law]
            ax.plot(field(group, "z"), field(group, key), style, color=color, lw=2.2)
    ax = axes[1, 2]
    ax.set_title("Local rate deviation  (s⁻¹)", pad=10)
    local = [r for r in rows if r["law"] == "L"]
    z = field(local, "z")
    ax.plot(z, field(local, "stress_term"), color=blue, label="Stress term")
    ax.plot(z, field(local, "parent_term"), color=green, label="Parent term")
    ax.plot(z, field(local, "q")-field(local, "prescribed"), color=ink, lw=2.4, label="Sum")
    ax.set_ylim(-1.85, 2.38)
    ax.legend(loc="upper center", fontsize=8, ncol=3, columnspacing=.8, handlelength=1.5, frameon=False)
    for ax in axes.flat:
        ax.set(xlim=(-.5, .5), xticks=[-.5, -.25, 0, .25, .5])
    for ax in axes[1]:
        ax.set_xlabel("Transverse position z (m)")
    fig.savefig(out/"section.png", dpi=155)


def histories():
    sections = read("sections")
    fig, axes = canvas(3, 2, "Response during loading and unloading",
                       "Local law, half-width 0.5 m    /    Same wall amplitude in time    /    Separate vertical scales",
                       11, 8.6)
    fig.subplots_adjust(top=.825, left=.105, hspace=.37, wspace=.26)
    fig.legend(handles=[line(blue, "Strong load gradient"), line(rust, "Away", "--")],
               frameon=False, loc="upper right", bbox_to_anchor=(.976, .973), ncol=2)
    for col, (case, title) in enumerate((("wave", "Wave   ·   x = 2.01 and 0.01 m"),
                                         ("spot", "Localized force   ·   x = 4.36 and 0.01 m"))):
        axes[0, col].set_title(title, pad=11)
        for away in (False, True):
            rows = [r for r in sections if r["case"] == case and r["law"] == "L"
                    and (float(r["x"]) == .01) == away]
            for ax, key, label in zip(axes[:, col], ("V", "shear_range", "excess_end"),
                                      ("Line speed (m/s)", "Shear range (Pa)", "Excess energy (J/m²)")):
                clock = "end" if key == "excess_end" else "mid"
                ax.plot(np.r_[0, field(rows, clock)], np.r_[0, field(rows, key)],
                        color=rust if away else blue, ls="--" if away else "-", lw=2.2)
                ax.set(xlim=(0, 2), xticks=[0, .5, 1, 1.5, 2], ylabel=label)
                ax.ticklabel_format(axis="y", scilimits=(-3, 3))
        axes[2, col].set_xlabel("Physical time (s)")
    fig.savefig(out/"loading.png", dpi=155)


def comparison():
    table = read("uncertainty")
    fig, axes = canvas(1, 2, "Which differences exceed the resolution changes?",
                       "Maximum gap at four matched times divided by summed resolution changes    /    Log scale",
                       11.5, 6.3)
    fig.subplots_adjust(top=.765, left=.17, right=.96, bottom=.135, wspace=.12)
    fields = {"V": "Line speed", "slip": "Accumulated slip", "U": "Recoverable slip",
              "t": "Resolved shear", "traction": "Cohesive traction", "q": "Slip shear rate",
              "a": "Recoverable shear", "velocity": "Tangential velocity", "Ec": "Cohesive energy",
              "Eb": "Bulk energy", "work": "External work", "friction": "Friction work"}
    y = np.arange(len(fields))
    for col, case in enumerate(("wave", "spot")):
        ax = axes[col]
        ax.set_title(("Wave", "Localized force")[col], pad=10)
        ax.axvspan(.0008, 1, color="#f0f4f6")
        ax.axvline(1, color=muted, lw=1)
        for width, offset, marker, color in ((.5, -.12, "o", blue), (.25, .12, "^", rust)):
            data = {r["quantity"]: float(r["ratio"]) for r in table
                    if r["case"] == case and float(r["width"]) == width}
            ax.scatter([data[k] for k in fields], y+offset, marker=marker, color=color,
                       s=42, label=f"w = {width:g} m", zorder=3)
        ax.set(xscale="log", xlim=(.0008, 100), ylim=(len(fields)-.5, -.5),
               yticks=y, yticklabels=list(fields.values()) if col == 0 else [],
               xlabel="Gap / summed changes")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="upper right",
               bbox_to_anchor=(.985, .98), ncol=2)
    fig.savefig(out/"resolution.png", dpi=155)


profiles()
histories()
comparison()
