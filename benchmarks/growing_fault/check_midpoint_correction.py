"""Check both growing-fault correction solvers and both tangents on the same manufactured bounded problem."""
from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess

from parameter_file import subsection


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("aspect", "plugin", "destination"):
        parser.add_argument(name, type=lambda path: Path(path).resolve())
    parser.add_argument("--ranks", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--mpiexec", default="mpirun")
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=False)
    env = os.environ | dict(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", DEAL_II_NUM_THREADS="1")
    base = Path(__file__).with_name("growing_seed.prm").read_text()
    failures = []
    for ranks in args.ranks:
        for solver in ("direct", "distributed Krylov"):
            work = args.destination / f'{solver.split()[0]}-{ranks}'
            work.mkdir()
            inputs = (base + f'\nset Output directory = {work/"output"}\nset Additional shared libraries = {args.plugin}\n'
                      + subsection("Postprocess", "set List of postprocessors = midpoint correction check, growing fault samples")
                      + subsection("Solver parameters", f'set Growing fault linear solver = {solver}')
                      + subsection("Termination criteria", 'set Termination criteria = end step\nset End step = 1'))
            prm = work / 'input.prm'
            prm.write_text(inputs)
            command = ([args.mpiexec, "-np", str(ranks)] if ranks > 1 else []) + [args.aspect, prm]
            log = work / 'log'
            with log.open("w") as stream:
                result = subprocess.run(command, cwd=work, env=env, stdout=stream, stderr=subprocess.STDOUT)
            if result.returncode:
                failures.append(f'{solver} on {ranks} rank(s) exited {result.returncode}. See {log}')
                continue
            recorded = [line.strip() for line in log.read_text().splitlines() if "Correction oracle " in line]
            if len(recorded) != 2:
                failures.append(f'{log}: expected both physical and positive matrix checks')
                continue
            print(solver, ranks, *recorded, sep='\n', flush=True)
    if failures:
        raise SystemExit('\n'.join(failures))


if __name__ == "__main__":
    main()
