"""Keep acceptance, checker failures and MPI differences separate."""
import csv
from pathlib import Path
import re
import sys

import numpy as np

from check import write
from records import check


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def measure(root, out):
    production = root/"prod"
    sharp = production/"sharp"
    assert (sharp/"check-status").read_text().splitlines() == ["moving 1 1", "moving 2 1"]
    runs, metrics = [], []
    for name in ("plus", "plus-2", "mirror", "retry", "moving-r1", "moving-r2"):
        moving = name.startswith("moving")
        folder = sharp if moving else production
        case = folder/name
        results = folder/"measures"/name
        gates = read(results/f"{name}-metrics.csv")
        failed = [r["quantity"] for r in gates if r["passed"] == "0"]
        expected = ["rigid stage maximum Pa", "recovered maximum Pa",
                    "rigid knot slip term Pa m", "rigid knot Maxwell term Pa m"]
        assert failed == (expected if moving else [])
        metrics.extend(dict(case=name, **r) for r in gates
                       if "maximum" in r["quantity"] or "support RMS" in r["quantity"]
                       or "knot" in r["quantity"] or "work" in r["quantity"])
        run, = read(results/f"{name}-run.csv")
        log = (case/"log").read_text()
        residuals = re.findall(r"maximum true relative residual (\S+)", log)
        rss = [int(f.read_text().split()[0]) for f in (case/"output").glob("memory-0001-r*.txt")]
        assert len(rss) in (1, 2)
        runs.append(dict(case=name, ranks=len(rss), threads=1, accepted=1, checker=int(moving),
                         physical_failures=len(failed), corrections=run["corrections"],
                         krylov=run["krylov_iterations"], max_true=max(map(float, residuals)),
                         retries=run["retries"], wall_s=run["wall_s"], rank_peak_KiB=max(rss),
                         sum_peaks_KiB=sum(rss), work=run["bulk_work_J_m"], refined=run["refined_line_work_J_m"]))
    ranks = read(sharp/"measures/moving-r2/rank-comparison.csv")
    outside = [r for r in ranks if int(r["violations"])]
    assert [r["column"] for r in outside] == ["tauzz", "tauxy"]
    write(out/"published-ranks.csv", outside)
    write(out/"gates.csv", metrics)
    write(out/"runs.csv", runs)
    fixture = read(root/"entry-run/crossing.csv")
    check([float(r["raw"]) for r in fixture], [.015, .0075, 0.])
    check([float(r["limited"]) for r in fixture], [.015]*3)
    write(out/"entry.csv", fixture)
    checks = []
    for name in ("clean", "veto"):
        attempts = (root/name/"log").read_text().split("*** Timestep ")[1:]
        for trial in attempts[1:]:
            number = int(trial.split(":")[0])
            if number != 1:
                continue
            duration = float(re.search(r"dt=(\S+)", trial)[1])
            iterations = re.findall(r"Growing FGMRES iterations (\d+)", trial)
            residual = re.findall(r"Midpoint iteration \d+, mechanics (\S+?),", trial)
            checks.append(dict(case=name, duration=duration, accepted=int(duration == .005),
                               corrections=len(iterations), krylov=sum(map(int, iterations)),
                               first=residual[0], last=residual[-1]))
    assert len(checks) == 3 and checks[0]["last"] == checks[-1]["last"]
    write(out/"retry.csv", checks)


if __name__ == "__main__":
    measure(*map(Path, sys.argv[1:]))
