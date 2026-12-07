"""Recover seed-connected contours and the last supported station from accepted FE fields."""
import argparse
import csv
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
repo = here.parents[3]
sys.path.insert(0, str(repo / "benchmarks/granite_fault_growth/amr"))


def measure(root, candidate, destination):
    from trajectory import Case, check_interval
    rows = []
    for build in ("baseline", "candidate"):
        for backend, suffix, dt in (("direct", "", .0025), ("krylov", "", .0025),
                                    ("direct", "-half", .00125), ("direct", "-quarter", .000625)):
            folder = root / (candidate if build == "candidate" else build) / ("uniform-" + backend + suffix) / "output"
            case = Case(folder)
            previous, old_time = None, 0.
            for table in sorted(folder.glob("sections-*.csv")):
                step = int(table.stem.split("-")[1])
                points, fields, strips, balance = case.load(step)
                clock = balance["time"][0] if step else 0.
                if previous is not None:
                    check_interval(case, previous, strips, clock - old_time)
                cells = case.phase_patches(points, fields)
                metrics = case.metrics(cells, strips, previous, 64)
                phase = case.trace(cells, [strips["xi"][9], .5])
                rows.append(dict(build=build, backend=backend, timestep_s=dt, step=step, endpoint_s=clock,
                                 contour_001_m=metrics["contour_001_s_m"], contour_005_m=metrics["contour_005_s_m"],
                                 supported_tip_x_m=metrics["tracked_x_m"], supported_tip_y_m=metrics["tracked_y_m"],
                                 last_formed_x_m=metrics["formed_tip_x_m"], formed_count=metrics["formed_strips"],
                                 station9_formed=int(strips["formed"][9]), station9_phase=phase,
                                 station9_rate_m_s=strips["V"][9],
                                 spatial_sampling_diagonal_m=metrics["pixel_diagonal_m"]))
                previous, old_time = strips, clock
    with destination.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot(source, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    with source.open() as stream:
        data = list(csv.DictReader(stream))
    colors = dict(contour_001_m="#376a8d", contour_005_m="#a64629", supported_tip_x_m="#347653")
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 6.2), sharex=True, sharey=True)
    panels = [("direct", "UMFPACK", .0025), ("krylov", "FGMRES", .0025),
              ("direct", "UMFPACK", .00125), ("direct", "UMFPACK", .000625)]
    for ax, (solver, title, dt) in zip(axes.flat, panels):
        for build in ("baseline", "candidate"):
            rows = [r for r in data if r["build"] == build and r["backend"] == solver and float(r["timestep_s"]) == dt]
            for name, color in colors.items():
                ax.plot([1.e3 * float(r["endpoint_s"]) for r in rows], [float(r[name]) for r in rows], color=color,
                        linestyle="-" if build == "baseline" else "none",
                        marker="D" if build == "candidate" else None, markersize=5)
        ax.set(title=f"{title}, Δt = {1.e3*dt:g} ms", xticks=[0, 2.5, 5])
        ax.spines[["right", "top"]].set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Distance along seed (m)")
    for ax in axes[-1]:
        ax.set_xlabel("Accepted time (ms)")
    labels = ("Connected 0.01 contour", "Connected 0.05 contour", "Supported tip")
    fig.legend([Line2D([], [], color=c, lw=2) for c in colors.values()], labels, frameon=False,
               ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.01))
    fig.text(.5, .015, "Lines show Increment 1. Diamonds show accepted combined-Newton endpoints.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .055, 1, .925))
    fig.savefig(destination, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-root", type=Path, help="Recompute the CSV from the baseline and candidate output directories.")
    p.add_argument("--candidate", default="final-hard", help="Combined-Newton run directory beneath --run-root.")
    p.add_argument("--csv", type=Path, default=here / "compact-front.csv")
    p.add_argument("--output", type=Path, default=here / "compact-front.png")
    a = p.parse_args()
    if a.run_root:
        measure(a.run_root.resolve(), a.candidate, a.csv)
    plot(a.csv, a.output)
