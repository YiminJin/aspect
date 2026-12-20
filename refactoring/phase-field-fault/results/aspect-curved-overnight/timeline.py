"""Plot exact shared clocks and the interval observations of one reflected pair."""

import matplotlib.pyplot as plt
import numpy as np

from judgments import archive, bucket, rows

colors = ["#a54b2a", "#157670", "#37377b"]
palette = {"release":"#377eb8", "stop":"#a54527", "motion":"#087e71", "hold":"#9d5020"}
plt.rcParams.update({"font.size":10, "axes.spines.right":False, "axes.spines.top":False,
                     "axes.edgecolor":"#87909b", "axes.titleweight":"bold", "axes.titlepad":10,
                     "axes.labelcolor":"#18242e", "text.color":"#18242e", "legend.frameon":False})
fig, axes = plt.subplots(3, 2, figsize=(12.5, 11), gridspec_kw={"height_ratios":[1., 1.1, .9]})
fig.subplots_adjust(top=.915, bottom=.09, left=.095, right=.965, hspace=.52, wspace=.26)
fig.suptitle("Curved activation   /   What an endpoint alone misses", x=.095, y=.977, ha="left", fontsize=17)
for ax in axes.ravel():
    ax.set_axisbelow(True)
    ax.grid(axis="y", which="major", lw=.6, color="#e0e6ed")
samples = bucket("load_samples")
for ax, measure, limit, top, label in zip(axes[0], ("force", "mixed"), (822, 1.), (9000., 680.),
                                        ("Largest force gap (Pa)", "Local speed error / mixed allowance")):
    ax.set_yscale("log")
    ax.set_ylim(.003 if measure == "force" else .000004, top)
    for pair, color, legend in zip([("r16", "r32"), ("r64", "i128"), ("i256", "i512")],
                                   colors, ["16 vs 32", "64 vs 128*", "256* vs selective 512"]):
        region = [r for r in samples[pair] if r["time"] >= 4.e-6]
        ax.scatter([r["time"]*1.e6 for r in region], [r[measure] for r in region],
                   s=5, color=color, alpha=.86, label=legend, lw=0)
        last = region[-1]
        ax.scatter(last["time"]*1.e6, last[measure], marker="D", s=26, c=color, clip_on=False)
    ax.axhline(limit, color="#1d272b", ls="--", lw=.95)
    ax.set(xlim=(3.99, 5.77), ylabel=label, xlabel="Physical time (µs)")
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(.97, .98),
           ncols=3, fontsize=8.7, markerscale=2, columnspacing=1.3, handletextpad=.4)
axes[0, 0].set_title("A    Interior peaks and handoff", loc="left")
axes[0, 1].set_title("B    Established speed, ε = 10⁻⁴", loc="left")

events = {r["run"]:r for r in rows("events") if r["stop"] == 3689}
bounds = {r["source"]:r for r in rows("boxes") if r["n"] == 512}
for ax, source, title in zip(axes[1], ("pending", "r8"), ("C    Pending input", "D    Free input from r8")):
    h = bounds[source]
    zero = (h["s0"]+h["s1"])/2
    ax.set_title(title, loc="left")
    t = lambda v:(v-zero)*1.e12
    labels = ["Original 64", "Uniform 64", "Group 64", "Warning 32", "Warning 64",
              "Warning 128", "Warning 256", "Fine aligned", "Fine shifted"]
    suffix = ["old64a", "64a_u4", "64a_g4", "32a_p4", "64a_c4", "128a_c4", "256a_c4", "a512", "q512"]
    for q, tag in enumerate(suffix):
        e = events[source+"_"+tag]
        ax.plot([t(e["r1"]), t(e["s0"])], [q, q], color="#67717d", lw=1)
        for a, b, col in (("r0", "r1", "release"), ("s0", "s1", "stop")):
            x = [t(e[a]), t(e[b])]
            ax.plot(x, [q, q], color=palette[col], lw=4, solid_capstyle="butt")
        ax.scatter(t(e["last"]), q, s=25, lw=.65, ec="white", zorder=4, color=palette["motion"])
    for a, b, key in (("r0", "r1", "release"), ("s0", "s1", "stop")):
        ax.axvspan(t(h[a]), t(h[b]), color=palette[key], alpha=.19)
    ax.set_yticks(np.arange(len(labels)), labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel(f"Time from {zero*1.e6:.9f} µs (ps)")

linked = [r for r in rows("linked") if r["batch"] == "confirmed" and r["other"] == "r8_a512"
          and r["row"] == 3689]
ax = axes[2, 0]
ax.set_title("E    Final growth over matched spans", loc="left")
for i, (tag, label) in enumerate((("old64a", "Original"), ("64a_u4", "Uniform"),
                                  ("64a_g4", "Group"), ("64a_c4", "Warning"))):
    group = [r for r in linked if r["run"] == "r8_"+tag and r["net"] > 0]
    r = max(group, key=lambda v:v["time"])
    for j, (k, color) in enumerate(zip(("net", "growth"), (colors[2], colors[1]))):
        x = i-.145+j*.29
        if r[k] == 0:
            ax.text(x, 6.e-39, "0", ha="center", color=color, weight="bold")
        else:
            ax.bar(x, r[k], width=.27, color=color, label=("Fine span", "Candidate")[j] if i == 3 or i == 0 else "")
ax.set_yscale("log")
ax.set_ylim(4.e-39, 4.e-35)
ax.set_xticks(range(4), ["Original", "Uniform", "Group", "Warning"])
ax.set(xlabel="Nominal 64, row 3689", ylabel="Net phase increment (1)")
handles, labels = ax.get_legend_handles_labels()
ax.legend(handles[-2:], labels[-2:], ncols=2, fontsize=9, loc="upper center")

ax = axes[2, 1]
ax.set_title("F    Shortest pending replay", loc="left")
for shift, scale, label, color, marker in ((0., 1., "Aligned", colors[1], "o"),
                                          (.23, .01, "Shifted, tighter", colors[2], "s")):
    tests = sorted((r for r in rows("stop") if r["shift"] == shift and r["scale"] == scale
                    and r["row"] == 3689), key=lambda r:r["pieces"])
    ax.plot([np.log2(r["pieces"]) for r in tests], [r["net"]*1.e41 for r in tests],
            marker=marker, lw=1.55, color=color, label=label)
ax.set(ylim=(-.2, 3.45), xlabel="Subdivisions of one 0.249 ps pair", ylabel="Net phase increment (10⁻⁴¹)")
ax.set_xticks(range(6), 2**np.arange(6))
ax.legend(loc="upper left", fontsize=9)
fig.text(.095, .019, "C–D    Blue marks release, rust marks cessation, green dots mark the last positive increment. "
         "Shading uses the two fine paths only.", fontsize=9)
fig.savefig(archive.parent/"timeline.png", dpi=175)
