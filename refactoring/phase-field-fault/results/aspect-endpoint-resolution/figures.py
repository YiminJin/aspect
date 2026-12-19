"""Regenerate the review figures from the retained, independently checked tables."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, ScalarFormatter

from verify import here, read

blue, orange, teal, plum, grey = "#214e75", "#bb4819", "#087966", "#813c78", "#697784"
plt.rcParams.update({"font.size": 10, "axes.spines.right": False, "axes.spines.top": False,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 10,
                     "axes.grid": True, "axes.axisbelow": True, "grid.alpha": .19,
                     "legend.frameon": False, "legend.fontsize": 9, "lines.linewidth": 1.8})


def values(rows, key, scale=1.):
    return np.array([float(r[key])*scale for r in rows])


def draw_window(event, point, start, last, local, changes, decomposition, native):
    def series(items, family, n):
        return [r for r in items if int(r["event"]) == event and r["point"] == point
                and r["family"] == family and int(r["n"]) == n and float(r["time"])*1.e6 < last+1.e-6]

    fig, ax = plt.subplots(2, 2, figsize=(11.8, 7.4))
    fig.subplots_adjust(left=.09, right=.974, top=.84, bottom=.095, hspace=.48, wspace=.26)
    main, speed, terms, damage = ax.flat
    fig.text(.09, .944, f"First target at {start:g} µs     /     station {point[1:]}",
             fontsize=17, fontweight="bold", color="#192f41")
    fig.text(.09, .90, "Each series starts from the same accepted grant. Hollow centers in the resistance plot mark ASPECT checks.", color="#465968")
    for family, n, title, color in (("first", 1, "Nominal", blue), ("first", 2, "First ×2", orange),
                                    ("first", 32, "First ×32", plum), ("whole", 32, "Window ×32", teal)):
        rows = series(local, family, n)
        main.plot(values(rows, "time", 1.e6), values(rows, "f", 1.e-6), "o-", ms=4.5, label=title, color=color)
        if family == "first":
            actual = series(native, family, n)
            main.plot(values(actual, "time", 1.e6), values(actual, "f", 1.e-6),
                      "o", mec=color, mfc="white", ms=3, zorder=5)
    main.set(title="Endpoint resistance", xlabel="Time (µs)", ylabel="Signed resistance (MPa)")
    main.legend(ncol=2, loc="best")
    for us, color in ((start, blue), (start+.125, orange)):
        rows = sorted([r for r in local if int(r["event"]) == event and r["point"] == point
                       and r["family"] == "first" and abs(float(r["time"])*1.e6-us) < 1.e-7],
                      key=lambda r: int(r["n"]))
        n = values(rows, "n")
        speed.loglog(n, values(rows, "v", 1.e3), "o-", label=f"Endpoint at {us:g} µs", color=color)
        speed.loglog(n, values(rows, "vm", 1.e3), "s--", ms=4, color=color,
                     label=f"Last midpoint before {us:g} µs")
    speed.set_xticks(n, [str(int(k)) for k in n])
    speed.set(title="Endpoint and last midpoint speed", xlabel="Pieces of first interval",
              ylabel="Speed (mm/s)")
    speed.legend()
    rows = [r for r in decomposition if int(r["event"]) == event and r["station"] == point[1:]
            and r["first"] == f"w{event}-first-1" and r["second"] == f"w{event}-first-2"
            and float(r["time"])*1.e6 < last+1.e-6]
    terms.axhline(0, color=grey, lw=.8)
    for key, name, color in (("inventory", "Inventory", orange), ("drive", "Drive", teal),
                             ("compliance", "Compliance", plum), ("df", "Net", blue)):
        terms.plot(values(rows, "time", 1.e6), values(rows, key, 1.e-6), "o-", ms=4, label=name, color=color)
    terms.set(title="Two pieces minus one", xlabel="Time (µs)", ylabel="Contribution to Δf (MPa)")
    terms.legend(ncol=2)
    for family, name, color in (("first", "First interval", blue), ("whole", "Whole window", teal),
                                ("shifted", "Shifted vs whole", orange)):
        xs, ys = [], []
        for n in (2, 4, 8, 16, 32, 64, 128):
            p = f"w{event}-{family}-{n//2}" if n > 2 else f"w{event}-first-1"
            if family == "shifted":
                p = f"w{event}-whole-{n}"
            q = f"w{event}-{family}-{n}"
            diff = [abs(float(r["change"])) for r in changes if r["quantity"] == "d"
                    and r["first"] == p and r["second"] == q and float(r["time"])*1.e6 <= last+1.e-6]
            if diff:
                xs.append(n)
                ys.append(max(diff))
        damage.loglog(xs, ys, "o-", color=color, label=name)
    levels = sorted({int(r["n"]) for r in local if int(r["event"]) == event and int(r["n"]) > 1})
    damage.set_xticks(levels, list(map(str, levels)))
    damage.set(title="Largest phase change at shared targets", xlabel="Finer subdivision count",
               ylabel="Max |Δd| (dimensionless)")
    damage.legend()
    for axis in (main, terms):
        axis.xaxis.set_major_locator(MaxNLocator(6))
        axis.xaxis.set_major_formatter(ScalarFormatter(useOffset=False))
    fig.savefig(here/f"window-{event}.png", dpi=165)
    plt.close(fig)


def permission():
    rows = [r for r in read("decisions") if float(r["time"]) == 43.75e-6]
    fig, (sign, clock) = plt.subplots(1, 2, figsize=(11.4, 4.55), gridspec_kw={"width_ratios": (1, 1.55)})
    fig.subplots_adjust(left=.097, right=.968, top=.76, bottom=.16, wspace=.34)
    fig.text(.08, .92, "Permission moves across the 43.75 µs target", fontsize=17,
             fontweight="bold", color="#192f41")
    fig.text(.08, .85, "All histories start at 43.625 µs. The uniform and shifted partitions share both ends of the 125 ns interval.",
             color="#465968")
    faces = read("reactions")
    for j, solver in enumerate(("independent", "ASPECT")):
        marks = []
        for branch in ("original", "w399-incoming-1"):
            marks.append(1.e3*min(float(r["residual"]) for r in faces if r["solver"] == solver
                                  and r["branch"] == branch and float(r["time"]) == 43.75e-6))
        if not j:
            sign.bar([0, 1], marks, width=.54, color=[blue, orange])
            for i, amount in enumerate(marks):
                sign.text(i, .5*amount, f"{amount:+.4f}", color="white", weight="bold", ha="center")
        else:
            sign.plot([0, 1], marks, "o", mfc="white", mec="#132f48")
    sign.axhline(0, color=grey, lw=.8)
    sign.set_xticks([0, 1], ["One interval", "Two halves"])
    sign.set(title="Unformed proposal at 43.75 µs", ylabel="Minimum normalized reaction (×10⁻³)",
             ylim=(-1.9, 1.4), xlim=(-.55, 1.55))
    clock.axhline(0, color=grey, ls="--", lw=1.)
    for solver in ("independent", "ASPECT"):
        for shifted, color in ((False, blue), (True, orange)):
            points = []
            for row in rows:
                if row["solver"] != solver:
                    continue
                family = row["branch"].split("-")
                if (len(family) > 1 and family[1] == "incoming") != shifted:
                    continue
                n = int(family[-1]) if len(family) > 1 else 1
                points.append((n, (float(row["release"])-43.75e-6)*1.e9))
            x, y = zip(*sorted(points))
            if solver == "independent":
                clock.plot(x, y, "o-", color=color, label="Shifted" if shifted else "Uniform")
            else:
                clock.plot(x, y, "o", mfc="white", mec="#132f48", ms=5, zorder=5,
                           label="ASPECT" if not shifted else None)
    clock.set(xscale="log", title="Time of permission relative to 43.75 µs",
              xlabel="Nominal subdivisions of 125 ns", ylabel="Offset (ns)", ylim=(-20.5, 1.65))
    ticks = [2**k for k in range(8)]
    clock.set_xticks(ticks, list(map(str, ticks)))
    clock.legend(loc="lower right", ncol=3)
    fig.savefig(here/"permission.png", dpi=165)
    plt.close(fig)


def growth():
    traces = read("traces")
    passage = [r for r in read("passage") if r["event"] == "joint" and r["side"] == "1"]
    histories = read("history")
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.4))
    fig.subplots_adjust(left=.09, right=.964, top=.83, bottom=.09, hspace=.49, wspace=.29)
    fig.text(.09, .94, "Growth at fixed walls     /     36 × 24 mesh", fontsize=17,
             fontweight="bold", color="#192f41")
    fig.text(.09, .89, "The nominal time spacing changes across A, B and D. "
             "The grey points show the separate 48 × 32 spatial check.", color="#465968")
    along, variation, slip, tip = axes.flat
    for run, spacing, color, dx in (("A", 125, blue, -.18), ("B", 62.5, orange, 0), ("D", 31.25, teal, .18)):
        cut = [r for r in traces if r["run"] == run and r["side"] == "1" and float(r["us"]) >= 8]
        profile = [r for r in histories if r["run"] == run and float(r["us"]) >= 8]
        title = f"{run}   {spacing:g} ns"
        along.plot(values(cut, "us"), values(cut, "s020"), color=color, label=title)
        along.plot(values(cut, "us"), values(cut, "r020"), color=color, ls="--")
        variation.semilogy(values(profile, "us"), values(profile, "absolute")-float(profile[0]["absolute"]),
                           color=color, label=title)
        for j, x in enumerate((2.25, 2.5)):
            for obs in (1, 0):
                row, = [r for r in passage if r["run"] == run and float(r["x"]) == x
                        and int(r["interpolated"]) == obs]
                loc = j*2+1-obs+dx
                slip.plot(loc, float(row["final_slip"]), "o", ms=6, color=color)
                if row["upper"]:
                    lo, hi = float(row["lower"]), float(row["upper"])
                    tip.plot([lo, hi], [loc, loc], color=color, lw=3)
                    tip.plot(lo, loc, "o", mfc="white", mec=color, ms=5)
                    tip.plot(hi, loc, "o", color=color, ms=5)
    for j, x in enumerate((2.25, 2.5)):
        for obs in (1, 0):
            row, = [r for r in passage if r["run"] == "C" and float(r["x"]) == x
                    and int(r["interpolated"]) == obs]
            slip.plot(j*2+1-obs+.35, float(row["final_slip"]), "D", ms=5, color=grey)
    names = ["2.25 fixed", "2.25 out", "2.50 fixed", "2.50 out"]
    along.set(title="Connected phase ≥ 0.020", xlabel="Time (µs)", ylabel="Distance from center (ℓ)")
    along.legend(loc="upper left")
    along.text(.98, .08, "Transverse half-width (dashed)", transform=along.transAxes, ha="right")
    variation.set(title="Accumulated absolute work defect", xlabel="Time (µs)", ylabel="Hold defect (J/m)")
    variation.legend(loc="lower right")
    slip.set_xticks(range(4), names)
    slip.set(title="Final signed slip at 44 µs", xlabel="Marker distance (ℓ) and sampling rule",
             ylabel="Slip (µm)")
    tip.set_yticks(range(4), names)
    tip.set(title="Last fail and first sustained pass", xlabel="Time (µs)")
    tip.text(.98, .045, "2.75ℓ remains below joint passage", transform=tip.transAxes, ha="right")
    fig.savefig(here/"growth.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    series = [read("coupled/"+k) for k in ("local", "changes", "quotient")]+[read("native/local")]
    draw_window(351, "s231", 38., 39.25, *series)
    draw_window(399, "s64", 43.875, 44., *series)
    permission()
    growth()
