"""Compare signed section rates and friction work across the ownership move."""
import argparse
import math
from pathlib import Path
import re
import subprocess
import sys


benchmarks = Path(__file__).resolve().parents[4] / "benchmarks/growing_fault"
sys.path.insert(0, str(benchmarks))
from check_section_publication import check as check_cold_creep
from compare import rows


def check_integrals(output):
    # The existing first-step check also resolves the sign in cold creep
    # against a conditioning-dependent roundoff budget.
    check_cold_creep(output, coefficient=.6)
    previous = rows(output.glob("points-0000-r*.csv"), ("cell", "q"))
    start = 0.
    max_rate_error = max_work_error = 0.
    for step in range(1, 4):
        tag = f"{step:04}"
        current = rows(output.glob(f"points-{tag}-r*.csv"), ("cell", "q"))
        assert current.keys() == previous.keys()
        sections = rows([output / f"sections-{tag}.csv"], ("section",))
        assert set(sections) == {(i,) for i in range(9)}
        ledger = rows([output / f"balance-{tag}.csv"], ("step",))[step,]
        time = float(ledger["time"])
        dt = time - start
        assert abs(dt - .005) < 1e-16
        increments = {k: [] for k in sections}
        point_work = []
        for point, row in current.items():
            k = (int(row["section"]),)
            assert k == (int(previous[point]["section"]),)
            delta = float(row["signed_shear"]) - float(previous[point]["signed_shear"])
            integral = float(row["weight"]) * delta
            increments[k].append(integral)
            point_work.append(integral * float(sections[k]["force"]))
        for k, section in sections.items():
            length = float(section["ds"])
            native_rate = math.fsum(increments[k]) / (dt * length)
            rate_error = abs(native_rate - float(section["V"]))
            assert math.isfinite(rate_error) and rate_error < 1e-11, (step, k, rate_error)
            max_rate_error = max(max_rate_error, rate_error)
        friction = float(ledger["Df"])
        length_rates = [float(s["ds"]) * float(s["V"]) for s in sections.values()]
        strip_work = dt * math.fsum(lv * float(s["force"]) for lv, s in zip(length_rates, sections.values()))
        work_error = max(abs(math.fsum(point_work) - friction), abs(strip_work - friction))
        assert math.isfinite(work_error) and work_error < 2e-12 and friction >= 0., (step, work_error)
        max_work_error = max(max_work_error, work_error)
        start, previous = time, current
    return max_rate_error, max_work_error, math.fsum(length_rates), friction


def compare_tables(output, reference, ranks):
    count = 0
    for step in range(4):
        for family in ("fields", "points", "sections", "balance", "friction-pressure"):
            if family in ("balance", "friction-pressure") and step == 0:
                continue
            prefix = f"{family}-{step:04}"
            if family in ("fields", "points"):
                names = {f"{prefix}-r{i}.csv" for i in range(ranks)}
            else:
                names = {prefix + ".csv"}
            for directory in (reference, output):
                assert {p.name for p in directory.glob(prefix + "*.csv")} == names, (directory, prefix)
            for name in names:
                assert (output / name).read_bytes() == (reference / name).read_bytes(), (name, output)
            count += len(names)
    return count


def decisions(case):
    text = (case / "log").read_text()
    attempts = re.findall(r"^\*\*\* Timestep (\d+):", text, re.MULTILINE)
    assert attempts == ["0", "1", "2", "3"], (case, attempts)
    summaries = re.findall(r"^ *Growing Newton work:.*$", text, re.MULTILINE)
    assert len(summaries) == 3, case
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("launcher")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--ranks", nargs="+", type=int, default=[1, 2])
    args = parser.parse_args()
    executable = args.executable.resolve()
    args.output.mkdir(parents=True)
    for ranks in args.ranks:
        for direction, sign in (("forward", 1), ("reverse", -1)):
            case = args.output / f"{direction}-{ranks}"
            case.mkdir()
            (case / "input.prm").write_text(f"""include {benchmarks / 'growing_seed.prm'}
set End time = .015
set Output directory = output
subsection Solver parameters
 set Growing fault linear solver = distributed Krylov
end
subsection Boundary velocity model
 subsection Function
  set Function constants = xc=1, yc=.5, tx=0.86602540378443871, ty=0.49999999999999994, extension={sign*.003}, shear={sign*.020}
 end
end
""")
            argv = [args.launcher, "-np", str(ranks)] if ranks > 1 else []
            with (case / "log").open("w") as log:
                subprocess.run(argv + [executable, "input.prm"], cwd=case, stdout=log, stderr=subprocess.STDOUT, check=True)
            max_rate, max_work, signed, friction = check_integrals(case / "output")
            assert sign*signed > 1e-5 and friction > 1e-5, (sign, signed, friction)
            work = decisions(case)
            count = 0
            if args.baseline:
                previous = args.baseline / case.name
                count = compare_tables(case / "output", previous / "output", ranks)
                assert work == decisions(previous), case
            print(f"{case.name}, max rate error {max_rate:.12g} m/s, max work error {max_work:.12g} J/m, "
                  f"final signed flow {signed:.12g} m²/s, final friction {friction:.12g} J/m, "
                  f"{count} byte-identical tables", flush=True)


if __name__ == "__main__":
    main()
