"""From the worktree root, run this file to measure signed first arrivals from production CSVs."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
import numpy as np


RESULTS = Path(__file__).resolve().parent / "results"
EARLY = Path("build-growing-friction/granite")
LATE = Path("build-granite-pulse/production/output")
LEVELS = (0.01, 0.1)
COLORS = ("#007580", "#98365b")
LINES = ("--", "-")
FIELDS = ("time_s", "section", "xi", "formed", "V", "slip", "age_s", "beta")


def read_profiles():
    frames = {}
    for directory in (EARLY / "newton-1250/output", EARLY / "parent-50/output",
                      EARLY / "accelerating-newton/output", LATE):
        files = sorted(directory.glob("granite-strips-*.csv"))
        if not files:
            raise ValueError(f"Missing production strip files in {directory}")
        for path in files:
            step = int(path.stem.rsplit("-", 1)[1])
            frame = np.genfromtxt(path, names=True, delimiter=",")
            if frame.dtype.names != FIELDS:
                raise ValueError(f"Unexpected strip columns in {path}")
            frame.sort(order="section")
            np.testing.assert_array_equal(frame["section"], np.arange(48))
            if any(not np.isfinite(frame[f]).all() for f in FIELDS):
                raise ValueError(f"Nonfinite strip data in {path}")
            np.testing.assert_array_equal(frame["time_s"], frame["time_s"][0])
            if step in frames:
                old = frames[step]
                for field in ("time_s", "section", "xi", "formed", "beta"):
                    np.testing.assert_array_equal(old[field], frame[field])
                for field in ("V", "age_s", "slip"):
                    np.testing.assert_allclose(old[field], frame[field], rtol=1e-12, atol=0)
                print(f"Overlap {step}: max |ΔV| {max(abs(frame['V'] - old['V'])):.4g} m/s")
            frames[step] = frame
        print(f"{directory}: {files[0].stem} to {files[-1].stem}")

    # Fail closed if a missing endpoint prevents a midpoint or crossing bracket.
    gaps = sorted(set(range(1563)) - frames.keys())
    if gaps or max(frames) != 1562:
        raise ValueError(f"Expected accepted steps 0–1562. Missing steps: {gaps}; last: {max(frames)}")
    for path in sorted(Path("build-granite-pulse/saves").glob("*/granite-strips-*.csv")):
        if path.read_bytes() != (LATE / path.name).read_bytes():
            raise ValueError(f"Saved restart strip table differs from production: {path}")

    a = np.stack([frames[i] for i in range(1563)])
    ends = a["time_s"][:, 0] * 1000
    x = a["xi"][0]
    if ends[0] != 0 or min(np.diff(ends)) <= 0 or np.any(a["xi"] != x):
        raise ValueError("Non-increasing clocks or moving material strip centres")
    np.testing.assert_array_equal(a["formed"][1:], np.broadcast_to(np.arange(48) < 36, (1562, 48)))
    times = 0.5 * (ends[:-1] + ends[1:])
    rates = a["V"][1:]
    # This export independently records selected stations and the accepted phase contours.
    selected = np.genfromtxt(RESULTS / "trajectory.csv", names=True, delimiter=",")
    steps = selected["step"].astype(int)
    np.testing.assert_array_equal(steps, np.arange(207, 1563))
    np.testing.assert_allclose(times[steps-1], selected["mid_s"] * 1000, rtol=0, atol=5e-14)
    for j in (19, 35):
        np.testing.assert_array_equal(rates[steps-1, j], selected[f"V{j}_m_s"])
    for field in ("dx001_m", "dx005_m", "ahead_phi_bound"):
        np.testing.assert_array_equal(selected[field], 0)
    return ends, times, x, rates, a["formed"][1:].astype(bool)


def first_arrivals(times, x, rates, formed):
    rows = []
    for level in LEVELS:
        active = formed & (rates >= level)
        for j, centre in enumerate(x):
            hits = np.flatnonzero(active[:, j])
            reverse = np.flatnonzero(formed[:, j] & (rates[:, j] <= -level))
            row = dict(strip_id=j, centre_m=centre, threshold_m_s=level,
                       status="never crossed" if formed[:, j].any() else "unformed",
                       below_mid_ms="", above_mid_ms="", arrival_ms="",
                       active_last=int(active[-1, j]), last_rate_m_s=rates[-1, j],
                       isolated_tipward_arrival=0, reverse_midpoints=len(reverse))
            if hits.size:
                i = hits[0]
                row["above_mid_ms"] = times[i]
                if i == 0 or not formed[i-1, j]:
                    row["status"] = "already above at first formed sample"
                else:
                    row["status"] = "bracketed"
                    row["below_mid_ms"] = times[i-1]
                    row["arrival_ms"] = np.interp(level, rates[i-1:i+1, j], times[i-1:i+1])
                # A tipward arrival must have an active neighbor toward nucleation
                # at the crossing. Do not require a still-active tail back to 19.
                if j > 19:
                    row["isolated_tipward_arrival"] = int(not active[i, j-1])
            rows.append(row)
    with (RESULTS / "pulse-crossings.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return rows


def plot(ends, times, x, rates, formed, rows):
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.3), layout="constrained")
    fig.suptitle("Granite slip pulse  |  48 strips under steady wall drive", fontsize=16)
    arrival = axes[0, 0]
    for level, color, style in zip(LEVELS, COLORS, LINES):
        hits = [r for r in rows if r["threshold_m_s"] == level and r["status"] == "bracketed"]
        arrival.plot([r["centre_m"] for r in hits], [r["arrival_ms"] for r in hits],
                     style, color=color, marker="o", ms=3, label=f"+{level:g} m/s")
    arrival.set(title="First upward crossings", ylabel="Midpoint time (ms)", xlim=(0, 1.5))
    arrival.legend(loc="upper left")
    arrival.axvspan(1.125, 1.5, color="0.94", zorder=-2)
    arrival.text(1.31, 99.85, "Unformed", ha="center", color="0.35", fontsize=9)
    dx = np.diff(x)
    np.testing.assert_array_equal(dx, dx[0])
    edges = np.r_[x - dx[0]/2, x[-1] + dx[-1]/2]
    data = np.ma.masked_where(~formed | (rates <= 0), rates)
    cmap = plt.get_cmap("inferno").copy()
    cmap.set_bad("0.93")
    for ax, title, xlim, ylim in (
        (axes[0, 1], "Full accepted record", (0, 1.5), (0, ends[-1])),
        (axes[1, 0], "Nucleation and propagation", (0.15, 1.18), (99.695, ends[-1])),
        (axes[1, 1], "Tipward edge at the end of the record", (.735, 1.16), (99.935, ends[-1])),
    ):
        mesh = ax.pcolormesh(edges, ends, data, norm=LogNorm(1e-6, 1), cmap=cmap, shading="flat")
        ax.contour(x, times, np.ma.masked_where(~formed, rates), levels=LEVELS,
                   colors=["#83edee", "white"], linestyles=LINES, linewidths=1.3)
        ax.set(title=title, xlim=xlim, ylim=ylim, ylabel="Time (ms)")
    axes[1, 0].legend(handles=[Line2D([], [], color=color, ls=ls, label=f"+{h:g} m/s")
                               for color, ls, h in zip(("#83edee", "white"), LINES, LEVELS)],
                      loc="lower left", facecolor="#332a34", labelcolor="white", framealpha=0.94)
    for ax in axes.flat:
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        ax.set_xlabel("Strip centre x (m)")
        for pos, label in ((x[19], "19"), (x[35], "35"), (1.125, "seed end")):
            if ax.get_xlim()[0] < pos < ax.get_xlim()[1]:
                color = "#414141" if ax is arrival else "#76a7bd"
                ax.axvline(pos, color=color, ls=":" if label != "seed end" else "-.", lw=.9)
                ax.text(pos, .015 if label != "35" else .13, label,
                        transform=ax.get_xaxis_transform(), rotation=90, ha="right", va="bottom",
                        fontsize=8, color=color, bbox=dict(facecolor="white", alpha=.82, edgecolor="none", pad=.5))
    fig.colorbar(mesh, ax=axes[:, 1], location="right", shrink=.84, label="Positive signed strip rate (m/s)")
    fig.savefig(RESULTS / "pulse-front.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    ends, times, x, rates, formed = read_profiles()
    rows = first_arrivals(times, x, rates, formed)
    plot(ends, times, x, rates, formed, rows)
    for h in LEVELS:
        crossed = [r for r in rows if r["threshold_m_s"] == h and r["status"] == "bracketed"]
        for row in crossed[-3:]:
            print(f"+{h} strip {row['strip_id']}: {row['arrival_ms']:.9f} ms")
        edge = max(r["strip_id"] for r in crossed if r["active_last"])
        print(f"Last active right edge {edge}; next strip {rates[-2, edge+1]:.9g} -> {rates[-1, edge+1]:.9g} m/s")
    print(f"Reverse samples {sum(r['reverse_midpoints'] for r in rows)}, isolated tipward arrivals "
          f"{sum(r['isolated_tipward_arrival'] for r in rows)}; last midpoint {times[-1]:.9f} ms")
