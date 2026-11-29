"""Replay or compare the pre-turn diagnostic on an old or current ASPECT SDK."""
import argparse
import csv
from pathlib import Path
import math
import os
import subprocess
import sys

HERE = Path(__file__).resolve().parent
BENCH = HERE.parents[4] / "benchmarks/growing_fault"
sys.path.insert(0, str(BENCH))
from check_midpoint_solvers import parameter_text


def capture(args):
    if args.api == "legacy" and args.solver != "direct":
        raise ValueError("The legacy writer only supplies the direct solver.")
    work = args.destination.resolve()
    work.mkdir(parents=True, exist_ok=False)
    subprocess.run(["cmake", "-S", HERE, "-B", work/"plugin",
                    f"-DAspect_DIR={args.sdk.resolve()}",
                    "-DCURRENT_API=" + ("ON" if args.api == "distributed" else "OFF")], check=True)
    subprocess.run(["cmake", "--build", work/"plugin", "-j1"], check=True)
    source = parameter_text(BENCH / "loaded_remesh.prm")
    prm = work / "trace.prm"
    prm.write_text(source + f"""
set Additional shared libraries = {work/"plugin/libpreturn.release.so"}, {args.growing_plugin.resolve()}
set Output directory = {work/"output"}
set End time = .005
subsection Postprocess
  set List of postprocessors = preturn comparison
end
""" + (f"""
subsection Solver parameters
  set Growing fault linear solver = {args.solver}
end
""" if args.api == "distributed" else ""))
    env = os.environ | dict(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", DEAL_II_NUM_THREADS="1")
    with (work/"log").open("w") as log:
        subprocess.run([args.mpiexec, "-np", "2", args.aspect.resolve(), prm], env=env,
                       cwd=work, stdout=log, stderr=subprocess.STDOUT, check=True)


def compare(args):
    first, second = (path.resolve()/"output" for path in (args.first, args.second))
    writer = csv.writer(sys.stdout)
    writer.writerow(("capture", "number of rows", "different rows", "worst index", "max difference"))
    def captures(path):
        return {p.name for p in path.glob("r*-*.csv") if "FMA-" not in p.name}
    first_keys, second_keys = captures(first), captures(second)
    if not first_keys or not second_keys:
        raise ValueError("No named capture frames")
    if first_keys != second_keys:
        print(f"Capture differences: first only {sorted(first_keys-second_keys)}, "
              f"second only {sorted(second_keys-first_keys)}", file=sys.stderr)
        if args.identical:
            raise ValueError("Capture keys differ")
    if not (first/"r0-s03-after-angle.csv").is_file():
        raise ValueError("Missing first turn of the direct control")
    changed = False
    for name in sorted(first_keys & second_keys):
        a, b = (list(csv.reader((folder/name).read_text().splitlines())) for folder in (first,second))
        count, largest, worst = 0, 0., ""
        for left,right in zip(a,b,strict=True):
            keys = 2 if 'geometry' in name or name.endswith('-J.csv') else 1
            if left[:keys] != right[:keys]:
                raise ValueError(f"Row identities differ in {name}")
            differences = [abs(float(x)-float(y)) for x,y in zip(left[keys:],right[keys:],strict=True)]
            if not all(math.isfinite(x) for x in differences):
                raise ValueError(f"Nonfinite capture in {name}, row {left[:keys]}")
            error = max(differences)
            if error:
                count += 1
                if error > largest:
                    largest, worst = error, ":".join(left[:keys])
        changed |= count > 0
        writer.writerow((name,len(a),count,worst,largest))
    if args.identical and changed:
        raise SystemExit("Pre-turn direct traces differ")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action",required=True)
    run = sub.add_parser("capture")
    for key in ("aspect","sdk","growing_plugin","destination"):
        run.add_argument(key,type=Path)
    run.add_argument("--api",choices=("legacy","distributed"),required=True)
    run.add_argument("--mpiexec",default="mpirun")
    run.add_argument("--solver", choices=("direct", "distributed Krylov"), default="direct")
    diff = sub.add_parser("compare")
    diff.add_argument("first",type=Path)
    diff.add_argument("second",type=Path)
    diff.add_argument("--identical",action="store_true")
    args = parser.parse_args()
    (capture if args.action == "capture" else compare)(args)


if __name__ == "__main__":
    main()
