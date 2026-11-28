"""Plot the accepted crop from the two BP3 solver-selection inputs."""

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "benchmarks/bp3_qd_thrust"))
from check_historical import profile
from history import read_statistics


def plot(old, new, output):
    fig, (clocks, fault) = plt.subplots(1, 2, figsize=(8.8, 3.55), layout="constrained")
    for directory, label, style in ((old, "Material selection", "-"), (new, "Global scheme", "o")):
        statistics = list(read_statistics(directory / "statistics"))
        time = [float(row["BP3 clock (s)"]) / 3600 for row in statistics]
        peak = [float(row["BP3 peak speed (m/s)"]) * 1e9 for row in statistics]
        endpoint, data = profile(directory / "fault-profile-0000004.txt")
        if abs(endpoint / 3600 - time[-1]) > 1e-12:
            raise ValueError("Profile and accepted statistics refer to different times")
        options = dict(label=label, color="#234f78" if directory == old else "#bb5424",
                       markerfacecolor="none", markersize=5)
        clocks.plot(time, peak, style, **options)
        fault.plot(data["s_m"], data["rate_m_s"] * 1e9, style, **options)
    for t, speed, row in zip(time, peak, statistics):
        clocks.annotate(row["Number of nonlinear iterations"], (t, speed), xytext=(0, 6),
                        textcoords="offset points", ha="center", fontsize=8)
    clocks.margins(y=0.19)
    clocks.set(xlabel="Accepted time (h)", ylabel="Peak slip rate (nm/s)", title="Corrections per accepted step")
    fault.set(xlabel="Distance down dip (m)", ylabel="Slip rate (nm/s)",
              title=f"Fault profile at {endpoint:,.2f} s")
    fault.legend(frameon=False, fontsize=9)
    for ax in (clocks, fault):
        ax.grid(axis="y", alpha=.22)
        ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(output, dpi=180)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference_output", "candidate_output", "figure"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    plot(args.reference_output, args.candidate_output, args.figure)
