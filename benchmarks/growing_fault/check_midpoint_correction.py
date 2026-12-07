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
            lines = [line.strip() for line in log.read_text().splitlines()]
            recorded = [line for line in lines if "Correction oracle " in line]
            supplied = [line for line in lines if "Prescribed oracle " in line]
            cases = {line.split(":")[0] for line in supplied}
            expected = {f"Prescribed oracle {matrix} {fixture}"
                        for matrix in ("physical", "positive")
                        for fixture in ("provisional", "all-phase-fixed", "zero-load")}
            if len(supplied) != len(expected) or cases != expected:
                failures.append(f'{log}: missing or duplicate prescribed-set checks')
                continue
            # Between the full obstacle result and each fixture result there
            # must be exactly one linear solve, even for a provisional mask.
            solves = []
            one_solve = ("UMFPACK factorizations 1, active-set passes 0," if solver == "direct"
                         else ", prescribed solves 1,")
            for line in lines:
                if line.startswith(("Growing UMFPACK factorizations ", "Growing FGMRES iterations ")):
                    solves.append(line)
                elif line.startswith("Correction oracle "):
                    solves.clear()
                elif line.startswith("Prescribed oracle "):
                    if len(solves) != 1 or one_solve not in solves[0]:
                        failures.append(f'{log}: {line.partition(":")[0]} used unexpected solves {solves}')
                    solves.clear()
            if len(recorded) != 2:
                failures.append(f'{log}: expected both physical and positive matrix checks')
                continue
            print(solver, ranks, *recorded, *supplied, sep='\n', flush=True)
    if failures:
        raise SystemExit('\n'.join(failures))


if __name__ == "__main__":
    main()
