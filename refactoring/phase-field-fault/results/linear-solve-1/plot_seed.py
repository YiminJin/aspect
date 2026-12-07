"""Plot accepted section rates. Pass --runs to refresh the table from ASPECT outputs."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def export_rates(runs, table):
    with table.open("w", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(["version", "backend", "time_s", "arclength_m", "slip_rate_m_per_s"])
        for version in ("baseline", "candidate"):
            for backend in ("direct", "distributed"):
                directory = runs / version / f"seed-{backend}" / "output"
                for step in (1, 2, 3):
                    with (directory / f"balance-{step:04}.csv").open() as balance:
                        time = next(csv.DictReader(balance))["time"]
                    with (directory / f"sections-{step:04}.csv").open() as sections:
                        for row in csv.DictReader(sections):
                            writer.writerow([version, backend, time, row["xi"], row["V"]])


def plot(table, destination):
    with table.open() as source:
        rows = list(csv.DictReader(source))
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), sharex=True, sharey=True)
    clocks = sorted({float(row["time_s"]) for row in rows})
    for ax, backend, title in zip(axes, ("direct", "distributed"), ("UMFPACK", "FGMRES")):
        for time, color in zip(clocks, ("#32668f", "#278067", "#b0492c")):
            for version in ("baseline", "candidate"):
                values = sorted((float(r["arclength_m"]), float(r["slip_rate_m_per_s"]))
                                for r in rows if r["version"] == version and r["backend"] == backend
                                and float(r["time_s"]) == time)
                x, y = zip(*values)
                if version == "baseline":
                    ax.plot(x, y, color=color, label=f"{time * 1000:g} ms")
                else:
                    ax.scatter(x, y, s=12, color=color)
        ax.set_yscale("log")
        ax.set_title(title)
        ax.set_xlabel("Section arclength (m)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Signed midpoint slip rate (m/s)")
    axes[0].legend(frameon=False)
    fig.text(0.5, 0.01, "Lines show the baseline. Dots show the extracted solver at the same accepted clocks.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(destination, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, help="directory containing baseline and candidate runs")
    parser.add_argument("--table", type=Path, default=directory / "seed-rates.csv")
    parser.add_argument("--output", type=Path, default=directory / "seed-rates.png")
    args = parser.parse_args()
    if args.runs:
        export_rates(args.runs, args.table)
    plot(args.table, args.output)
