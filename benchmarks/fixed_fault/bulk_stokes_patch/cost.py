"""Compare the same growing ridge timestep in two builds, alternating their launch order."""
import argparse
import csv
from pathlib import Path
import re
from statistics import median
from types import SimpleNamespace

from run import run


def collect(directory, ranks):
    rank_times = []
    for rank in range(ranks):
        with (directory / f"assembly-{rank}.csv").open() as stream:
            rank_times.append(list(csv.DictReader(stream)))
    operations = [row["operation"] for row in rank_times[0]]
    for times in rank_times:
        if [row["operation"] for row in times] != operations:
            raise ValueError(f"Inconsistent assembly inventory in {directory}")
    samples = {}
    for i, name in enumerate(operations):
        samples.setdefault(name, []).append(max(float(times[i]["seconds"]) for times in rank_times))
    timings = {name: median(values) for name, values in samples.items()}
    log = (directory / "log").read_text()
    timings["timestep"] = float(re.search(r"\| Coupled midpoint fault\s+\|\s+1\s+\|\s*([\d.e+-]+)s", log)[1])
    work, = re.findall(r"Growing Newton work: (.+)", log)
    calls = re.findall(r"Growing (?:UMFPACK factorizations|FGMRES iterations) (\d+), prescribed solves (\d+),", log)
    solves = sum(int(solve_count) for _, solve_count in calls)
    linear_work = tuple(int(amount) for amount, _ in calls)
    return timings, (solves, linear_work, work)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "baseline_plugin", "candidate", "candidate_plugin", "work"):
        parser.add_argument(name, type=lambda value: Path(value).resolve())
    parser.add_argument("--pairs", type=int, default=5, help="Measured pairs after a discarded warmup pair")
    parser.add_argument("--ranks", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--mpiexec", default="mpiexec")
    parser.add_argument("--inspect", action="store_true")
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("At least one measured pair is required")
    for backend in ("direct", "distributed Krylov"):
        for ranks in args.ranks:
            results = {}
            counts = {}
            labels = ("baseline", "candidate")
            for pair in range(args.pairs + 1):
                for label in (labels if pair % 2 == 0 else reversed(labels)):
                    work = args.work / f"{backend.split()[0]}-{ranks}" / f"{pair}-{label}"
                    if not args.inspect:
                        prm = SimpleNamespace(work=work, aspect=getattr(args, label),
                                              plugin=getattr(args, label + "_plugin"), backend=backend,
                                              ridge_speed=1e-22, growing_nonlinear_tolerance=1e-15,
                                              mpiexec=args.mpiexec)
                        run(prm, "ridge", "growing", ranks)
                    if pair > 0:
                        times, counts_ = collect(work / f"ridge-growing-{ranks}", ranks)
                        counts.setdefault(label, set()).add(counts_)
                        for name, value in times.items():
                            results.setdefault((name, label), []).append(1000 * value)
            print(f"{backend}, {ranks} ranks, {args.pairs} pairs. Milliseconds median [min,max].")
            for name in ("setup", "linearization", "residual", "recovery", "timestep"):
                def summary(label):
                    t = results[name, label]
                    return f"{median(t):.3f} [{min(t):.3f},{max(t):.3f}]"
                print(f"  {name}: baseline {summary('baseline')}, candidate {summary('candidate')}")
            for label, work_counts in counts.items():
                print(f"  {label}: {sorted(work_counts)}", flush=True)
