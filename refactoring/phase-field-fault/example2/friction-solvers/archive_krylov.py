#!/usr/bin/env python3
"""Relink the local Release build with the granite reference's spatial acceptance test."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("build", type=Path, help="existing CMake Release unity build")
parser.add_argument("destination", type=Path, help="new scratch directory")
args = parser.parse_args()
build = args.build.resolve()
dest = args.destination.resolve()
dest.mkdir(parents=True, exist_ok=False)

src = Path(__file__).resolve().parents[4] / "source/simulator/solver/midpoint_krylov.cc"
text = src.read_text()
# Keep the Arnoldi solve target fixed. Only acceptance of the explicitly recomputed
# true free-row residual differed in the archived 25 ms physical comparison.
for old, new in [("constexpr double relative_tolerance = 8.e-13;",
                  "constexpr double relative_tolerance = 1.e-11;"),
                 ("SolverControl control(700,relative_tolerance * .2);",
                  "SolverControl control(700,8.e-13 * .2);")]:
    if text.count(old) != 1:
        raise ValueError(f"Cannot identify reference Krylov setting: {old}")
    text = text.replace(old, new)
if hashlib.sha256(text.encode()).hexdigest() != "0d7bae740a350f2500642920119dfdb072e159c94f59b7b2df7f625cbed38fee":
    raise ValueError("The resulting spatial solver differs from the archived granite solver.")
copy = dest / src.name
copy.write_text(text)
entries = json.loads((build / "compile_commands.json").read_text())
entry, = (e for e in entries if "aspect.exe.release.dir/Unity/" in e["file"] and
          str(src) in Path(e["file"]).read_text())
unity = dest / Path(entry["file"]).name
unity.write_text(Path(entry["file"]).read_text().replace(str(src), str(copy)))
obj = str(dest / "reference_krylov.o")
compile_args = shlex.split(entry["command"])
compile_args[compile_args.index(entry["file"])] = str(unity)
compile_args[compile_args.index("-o") + 1] = obj
subprocess.run(compile_args, cwd=build, check=True)
link_args = shlex.split((build / "CMakeFiles/aspect.exe.release.dir/link.txt").read_text())
link_args[link_args.index(entry["output"])] = obj
link_args[link_args.index("-o") + 1] = str(dest / "aspect-release")
link_args = [arg for arg in link_args if not arg.startswith("-Wl,--dependency-file=")]
subprocess.run(link_args, cwd=build, check=True)
