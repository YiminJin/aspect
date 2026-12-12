"""Compare matched Newton runs and check the small curve and transient patch independently."""

from pathlib import Path
import re
import sys

import numpy as np

here = Path(__file__).resolve().parent
benchmarks = here.parents[3] / "benchmarks"
sys.path[:0] = [str(here.parent / "solver-ownership"), str(benchmarks / "fixed_fault"),
                str(benchmarks / "growing_fault/nodal_friction")]
from compare import compare
from midpoint_age import check as mature
from check import records, shards
from check_finite_slip import frame
from run import H, M
from signed_reference import integrate


def decisions(log):
    """Keep convergence, work and retry records, dropping only elapsed setup and solve times."""
    # The Simulator reports a failed solve once. Subsequent per-rank
    # exception traces on stderr can interleave with this message.
    rows = re.compile(r"Timestep \d+:|Growing (Newton work|FGMRES|UMFPACK)|Midpoint (iteration|continuity)|"
                      r"Coupled fault Newton|Relative nonlinear residual|Solving Stokes system|Fault Picard|"
                      r"Fault timestep at|Repeating the current|WARNING: The nonlinear solver|retrying cold")
    return [line.split(", setup ")[0] for line in log.read_text().splitlines() if rows.search(line)]


def check_small_curve(output):
    # Test the discrete equations on the coarse mesh by integrating at the
    # solved vertex rates. The resolved spline has separate accuracy checks.
    trial = shards(output, "trial-*.csv", ["cell", "q"])
    returned = shards(output, "returned-1-*.csv", ["cell", "q"])
    for key in ("cell", "q"):
        np.testing.assert_array_equal(returned[key], trial[key])
    nodes = records(output / "nodes-1.csv")
    rates, traction = nodes["V"], nodes["f"]
    _, _, basis = frame(trial["x"], trial["y"], 0.)
    shear = trial["area"] * returned["signed_shear"]
    np.testing.assert_allclose(basis.T @ shear / (2*H), M @ rates, rtol=1e-12, atol=2e-13)
    projected, work = integrate(rates, 8, 4)
    np.testing.assert_allclose(M @ traction, M @ projected, rtol=0, atol=1e-9*max(abs(M @ projected)))
    ledger = records(output / "balance-0001.csv")[0]
    np.testing.assert_allclose([ledger["Df"], shear @ (basis @ traction), work[0]],
                               2*H * traction @ M @ rates, atol=1e-10, rtol=0)
    np.testing.assert_allclose(nodes["slip"], 2*H * rates, rtol=1e-13, atol=1e-16)


def check_patch(run):
    patch = run / "midpoint-h5"
    summary, data = mature.history(patch, "midpoint", 5., mature.reference(.5))
    tangent = mature.tangent(patch, 5., data)
    print("Newton steps, retries, corrections", summary[2:5], "tangent errors", list(map(float, tangent[1:5])))
    picard = mature.table(run / "midpoint-picard", "age-patch.csv").reshape(data.shape)
    np.testing.assert_array_equal(picard["end_s"], data["end_s"])
    errors = [np.max(abs(picard[key]-data[key])) for key in mature.quantities]
    assert np.all(np.array(errors) < [1e-4, 2e-13, 1e-7]), errors
    print("Newton versus Picard (Pa, m/s, s)", list(map(float, errors)))

    # Only accepted steps contribute to the slip and age increments. The
    # discarded 5 s attempt must leave the parent at 55 s intact.
    retried = mature.table(run / "patch-retry", "age-patch.csv").reshape(-1, 3)
    np.testing.assert_array_equal(retried[:12], data[:12])
    np.testing.assert_array_equal(retried[12:]["end_s"][:, 0], [57.5, 60.])
    rates = retried[1:]["stage_rate_m_s"]
    durations = retried[1:]["dt_s"]
    np.testing.assert_array_equal(durations, np.diff(retried["end_s"], axis=0))
    expected_age = mature.advance(retried[:-1]["endpoint_age_s"], rates, durations)
    np.testing.assert_allclose(retried[1:]["endpoint_age_s"], expected_age, rtol=0, atol=2e-12)
    np.testing.assert_allclose(np.diff(retried["slip_m"], axis=0), rates*durations, rtol=0, atol=2e-17)


def main(before, after):
    compare(before, after)
    logs = {path.relative_to(before) for path in before.rglob("log")}
    assert logs == {path.relative_to(after) for path in after.rglob("log")}
    for name in sorted(logs):
        assert decisions(before/name) == decisions(after/name), name
    for name in ("midpoint-h5", "midpoint-picard", "patch-retry", "patch-clean"):
        # ASPECT records nonlinear, Stokes, velocity and Schur iterations here.
        statistics = Path(name) / "output/statistics"
        assert (before/statistics).read_bytes() == (after/statistics).read_bytes()
        print(name, "iteration totals", np.loadtxt(after/statistics)[:, [7, 13, 14, 15]].sum(axis=0))
    for run in (before, after):
        for solver in ("direct", "distributed"):
            for ranks in (1, 2):
                check_small_curve(run / f"small-{solver}-r{ranks}" / "output")
        check_patch(run)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
