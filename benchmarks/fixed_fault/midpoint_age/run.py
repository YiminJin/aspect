"""Run one mature section on a fresh directory, with its matching plugin build."""
import argparse
import os
from pathlib import Path
import subprocess

here = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
for name in ("exe", "observer", "directory"):
    parser.add_argument(name, type=lambda p: Path(p).resolve())
parser.add_argument("--dt", type=float, default=5)
parser.add_argument("--balanced", type=lambda p: Path(p).resolve(), metavar="BP3_PLUGIN")
parser.add_argument("--mixed-ages", action="store_true", help="Use a transient with unequal ages on the inclined BP3 trace")
parser.add_argument("--picard", action="store_true")
parser.add_argument("--ranks", type=int, default=1)
parser.add_argument("--refinements", type=int, default=0)
args = parser.parse_args()
if args.mixed_ages and not args.balanced:
    parser.error("--mixed-ages needs the BP3_PLUGIN supplied with --balanced")
args.directory.mkdir(parents=True)
plugins = [args.observer]
if args.balanced:
    plugins.append(args.balanced)
deck = "balanced.prm" if args.balanced else "accelerating.prm"
prm = args.directory / "case.prm"
options = [f"include {here/deck}", f"set Output directory = {args.directory}/output",
           "set Additional shared libraries = " + ", ".join(map(str, plugins))]
if args.mixed_ages:
    vertices = args.directory/"vertices.txt"
    lines = (here/"balanced-vertices.txt").read_text().splitlines()
    vertices.write_text(lines[0]+"\n"+"".join(f"{line.rsplit(maxsplit=1)[0]} {age}\n"
                                               for line, age in zip(lines[1:], (240, 180, 360), strict=True)))
    options += ["set End time = 10", "subsection Material model", "  subsection Phase field fault",
                f"    set Fault vertex file = {vertices}", "    set Initial slip rate = 1e-4",
                "    set Background shear traction = 29673129.114004057", "  end", "end"]
if args.refinements:
    options += ["subsection Mesh refinement", f"  set Initial global refinement = {args.refinements}", "end"]
if args.picard:
    options.append("set Nonlinear solver scheme = single Advection, iterated Stokes")
if not args.balanced or args.mixed_ages:
    options += ["subsection Time stepping", "  subsection Function",
                f"    set Function expression = {args.dt:.17g}", "  end", "end"]
prm.write_text("\n".join(options) + "\n")
cmd = [str(args.exe), str(prm)]
if args.ranks > 1:
    cmd = ["mpiexec", "-np", str(args.ranks), *cmd]
env = os.environ | {"ASPECT_SOURCE_DIR": str(here.parents[2]), "OMP_NUM_THREADS": "1",
                    "DEAL_II_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
with (args.directory / "log").open("w") as log:
    subprocess.run(cmd, cwd=args.directory, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
