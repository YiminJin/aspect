"""Reconstruct first arrivals on the saved granite trajectory. Run from the worktree root."""
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "granite-pulse"))
from pulse_front import FIELDS, LATE, LEVELS, read_profiles

STAGE = Path("build-granite-pulse-front/stage1/output")
LAST = 2363
ORIGIN = 19


def profiles():
    # The existing reader checks the incoming Newton lineage, duplicate rows
    # and accepted endpoint clocks through 1562. Its time unit is ms.
    ends, _, x, rates, formed = read_profiles()
    extension = []
    for step in range(1560, LAST + 1):
        path = STAGE / f"granite-strips-{step:04d}.csv"
        if not path.is_file():
            raise ValueError(f"Missing data at step {step}: {path}")
        if step <= 1562:
            if path.read_bytes() != (LATE / path.name).read_bytes():
                raise ValueError(f"Restart overlap differs at {step}")
            continue
        with path.open() as stream:
            assert tuple(stream.readline().strip().split(",")) == FIELDS
            a = np.loadtxt(stream, delimiter=",")
        assert a.shape == (48, 8) and np.isfinite(a).all()
        np.testing.assert_array_equal(a[:, 1], np.arange(48))
        np.testing.assert_array_equal(a[:, 2], x)
        assert np.all(a[:, 0] == a[0, 0]) and np.isin(a[:, 3], [0, 1]).all()
        extension.append(a)
    a = np.stack(extension)
    ends = np.r_[ends, a[:, 0, 0] * 1000]
    assert len(ends) == LAST + 1 and np.all(np.diff(ends) > 0)
    return (ends[:-1] + ends[1:]) / 2, x, np.vstack((rates, a[:, :, 4])), np.vstack((formed, a[:, :, 3].astype(bool)))


def arrivals(mid, x, rate, formed):
    rows = {}
    for q in LEVELS:
        active = formed & (rate >= q)
        for j, centre in enumerate(x):
            hits = np.flatnonzero(active[:, j])
            row = dict(threshold_m_s=q, strip=j, x_m=centre,
                       status="never reached" if formed[:, j].any() else "unformed",
                       below_step=None, below_ms=None, below_m_s=None,
                       above_step=None, above_ms=None, above_m_s=None, arrival_ms=None,
                       connected=False, close_to_inner_in_time=False, active_at_cutoff=bool(active[-1, j]))
            rows[q, j] = row
            if not hits.size:
                continue
            k = hits[0]
            row.update(above_step=k + 1, above_ms=mid[k], above_m_s=rate[k, j])
            if k == 0 or not formed[k - 1, j]:
                row["status"] = "already above"
                continue
            assert rate[k - 1, j] < q <= rate[k, j]
            row.update(status="bracketed", below_step=k, below_ms=mid[k - 1],
                       below_m_s=rate[k - 1, j], arrival_ms=np.interp(q, rate[k - 1:k + 1, j], mid[k - 1:k + 1]))
        rows[q, ORIGIN]["connected"] = rows[q, ORIGIN]["status"] == "bracketed"
        for direction, stop in ((1, len(x)), (-1, -1)):
            for j in range(ORIGIN + direction, stop, direction):
                row, inner = rows[q, j], rows[q, j - direction]
                if row["arrival_ms"] is None or inner["arrival_ms"] is None:
                    continue
                lag = row["arrival_ms"] - inner["arrival_ms"]
                row["connected"] = bool(inner["connected"] and lag >= 0 and
                                        active[row["above_step"] - 1, j - direction])
                width = max(r["above_ms"] - r["below_ms"] for r in (row, inner))
                row["close_to_inner_in_time"] = abs(lag) <= 2 * width
    return rows


def windows(x, crossings):
    rows = []
    for q in LEVELS:
        for branch, d, stop in (("right", 1, 35), ("left", -1, 0)):
            for i in range(ORIGIN, stop - 2 * d, d):
                j = i + 3 * d
                centre = (x[i] + x[j]) / 2
                span = abs(x[j] - x[i])
                row = dict(branch=branch, threshold_m_s=q, start_strip=i, end_strip=j,
                           midpoint_x_m=centre, outward_distance_m=abs(centre - x[ORIGIN]),
                           span_m=span, status="incomplete", transit_us=None,
                           lower_us=None, upper_us=None, speed_m_s=None,
                           lower_speed_m_s=None, upper_speed_m_s=None)
                rows.append(row)
                segment = [crossings[q, n] for n in range(i, j + d, d)]
                if any(r["arrival_ms"] is None for r in segment):
                    continue
                if not all(r["connected"] for r in segment):
                    row["status"] = "disconnected"
                    continue
                first, last = segment[0], segment[-1]
                dt = 1000 * (last["arrival_ms"] - first["arrival_ms"])
                lo = 1000 * (last["below_ms"] - first["above_ms"])
                hi = 1000 * (last["above_ms"] - first["below_ms"])
                row.update(transit_us=dt, lower_us=lo, upper_us=hi, status="unresolved")
                if lo > 0:
                    row.update(status="resolved", speed_m_s=span * 1e6 / dt,
                               lower_speed_m_s=span * 1e6 / hi, upper_speed_m_s=span * 1e6 / lo)
    return rows


def write_csv(name, rows):
    rows = list(rows)
    with (OUT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def plot(x, arrivals_by_id, rolling):
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.6, 5.1), layout="constrained")
    for q, color in zip(LEVELS, ("#006666", "#b04c20")):
        hits = [r for r in arrivals_by_id.values() if r["threshold_m_s"] == q and r["connected"]]
        t = np.array([r["arrival_ms"] for r in hits])
        a.errorbar([r["x_m"] for r in hits], t,
                   yerr=[t - [r["below_ms"] for r in hits], [r["above_ms"] for r in hits] - t],
                   color=color, marker="o", ms=3.6, lw=1.6, capsize=2, label=f"{q:g} m/s")
        for branch, style, marker in (("right", "-", "o"), ("left", "--", "^")):
            points = [r for r in rolling if r["threshold_m_s"] == q and
                      r["branch"] == branch and r["status"] == "resolved"]
            v = np.array([r["speed_m_s"] for r in points])
            b.errorbar([r["outward_distance_m"] * 1000 for r in points], v,
                       yerr=[v - [r["lower_speed_m_s"] for r in points], [r["upper_speed_m_s"] for r in points] - v],
                       color=color, ls=style, marker=marker, lw=1.6, ms=4, capsize=2,
                       label=f"{branch.capitalize()} · {q:g} m/s")
    a.axvline(x[ORIGIN], color="0.65", ls=":", lw=1)
    a.text(x[ORIGIN], 0.955, "Strip 19", transform=a.get_xaxis_transform(), ha="center",
           va="top", backgroundcolor="white", fontsize=9)
    a.axvspan(1, x[35], color="#eee5d3", zorder=0)
    a.axvline(1, color="#9d8862", lw=1)
    a.axvline(x[35], color="#665c50", lw=1, ls="--")
    for pos, label in ((1, "Taper starts"), (x[35], "Last formed centre")):
        a.text(pos-.006, .46, label, transform=a.get_xaxis_transform(), rotation=90, ha="right", fontsize=9)
    a.set(title="First upward crossing", xlabel="Strip centre along fault (m)",
          ylabel="Arrival time (ms)", xlim=(.14, 1.15))
    a.ticklabel_format(axis="y", useOffset=False)
    b.set(title="Speed over three strip spacings", xlabel="Window midpoint distance from strip 19 (mm)",
          ylabel="Outward speed (m/s)")
    a.legend(loc="lower left")
    b.legend(loc="upper right")
    for ax in (a, b):
        ax.grid(axis="y", alpha=.2)
    fig.savefig(OUT / "front-speed.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    mid, x, rate, formed = profiles()
    measured = arrivals(mid, x, rate, formed)
    rolling = windows(x, measured)
    write_csv("arrivals.csv", measured.values())
    write_csv("windows.csv", rolling)
    plot(x, measured, rolling)
