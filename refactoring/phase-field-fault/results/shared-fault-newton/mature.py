"""Measure mature Newton work and compare the native section action with finite differences."""
import argparse
from pathlib import Path
import re
import sys

from numpy.testing import assert_allclose, assert_array_equal

checkout = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(checkout / "benchmarks/fixed_fault/coupled_newton"))
import check as coupled
import check_prescribed as prescribed


def trace(prefix, destination, plugins):
    # The positive prescribed compression keeps all trial contacts closed.
    # Every attempted fraction therefore goes through the ordinary Stokes assembly.
    settings = prescribed.SETTINGS + coupled.scheme(coupled.NEWTON) + """set Timing output frequency = 1
subsection Postprocess
  set List of postprocessors = moving fault samples, mature fault statistics, accepted section tractions, Stokes residual
end
"""
    output = coupled.run("trace", prefix / "benchmarks/fixed_fault/fixed_fault.prm", plugins,
                         root=destination, prefix=prefix, settings=settings)
    prescribed.check_frames(output, 1, [0, 1, 2])
    bodies = re.split(r"^\*\*\* Timestep \d+:.*$", (output.parent / "log").read_text(), flags=re.M)[1:]
    signals = {}
    for line in (output / "stokes_residuals.txt").read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            time, solve, _ = line.split()
            signals.setdefault(float(time), set()).add(int(solve))
    previous_assemblies = 0
    for i, (body, time) in enumerate(zip(bodies, (0., .0125, .025), strict=True)):
        rows = re.findall(r"Coupled fault Newton (\d+): bulk ([\de.+-]+) \(target ([\de.+-]+)\), "
                          r"section ([\de.+-]+) \(target ([\de.+-]+)\)", body)
        corrections = len(rows) - 1
        assert_array_equal([int(r[0]) for r in rows], range(corrections+1))
        assemblies = int(re.search(r"\| Assemble Stokes system\s*\|\s*(\d+)", body)[1])
        count = assemblies - previous_assemblies
        previous_assemblies = assemblies
        # One initial assembly plus a full trial per correction leaves zero halvings.
        assert count == 1 + corrections
        assert signals[time] == set(range(corrections))
        print(f"Step {i}, t={time} s, {count} physical assemblies, {corrections} full corrections,"
              f" {len(signals[time])} condensed solves, returned bulk and section {rows[-1][1:]}")
    return output


def action(prefix, destination, plugins, ranks, mpiexec):
    settings = """subsection Mesh refinement
  set Initial global refinement = 2
end
subsection Postprocess
  set List of postprocessors = moving fault samples, mature fault statistics, accepted section tractions
end
set End time = .025
subsection Material model
  set Model name = mature Newton probe
end
""" + coupled.scheme(coupled.NEWTON) + coupled.fault("""set Normal traction filter length = .2
set Record section tractions = true
set Initial slip rate = .02
set Minimum speed = .005""")
    output = coupled.run(f"jacobian-{ranks}", prefix / "benchmarks/fixed_fault/curved_mature/curved_mature.prm",
                         plugins, root=destination, prefix=prefix, settings=settings, ranks=ranks, mpiexec=mpiexec)
    return coupled.actions(output, prescribed=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prefix", "probe", "bp3", "layered", "destination"):
        parser.add_argument(name, type=lambda p: Path(p).resolve())
    parser.add_argument("--mpiexec", default="mpiexec")
    parser.add_argument("--baseline", type=lambda p: Path(p).resolve())
    args = parser.parse_args()
    args.destination.mkdir()
    output = trace(args.prefix, args.destination, [args.probe, args.bp3, args.layered])
    if args.baseline:
        previous = args.baseline / "trace/output"
        for step in range(3):
            prescribed.compare_outputs(previous, output, step, exact=True)
        assert (output / "stokes_residuals.txt").read_bytes() == (previous / "stokes_residuals.txt").read_bytes()
        retained = [line.strip() for line in (previous.parent / "log").read_text().splitlines()
                    if "Coupled fault Newton " in line]
        actual = [line.strip() for line in (output.parent / "log").read_text().splitlines()
                  if "Coupled fault Newton " in line]
        assert actual == retained

    serial = action(args.prefix, args.destination, [args.probe, args.layered], 1, args.mpiexec)
    parallel = action(args.prefix, args.destination, [args.probe, args.layered], 2, args.mpiexec)
    for key in serial:
        for column in ("bulk_action", "continuity_action", "section_action"):
            assert_allclose(float(parallel[key][column]), float(serial[key][column]), rtol=1e-9, atol=1e-11)
    if args.baseline:
        for ranks in (1, 2):
            table = Path(f"jacobian-{ranks}/output/coupled-actions.csv")
            assert (args.destination / table).read_bytes() == (args.baseline / table).read_bytes()
