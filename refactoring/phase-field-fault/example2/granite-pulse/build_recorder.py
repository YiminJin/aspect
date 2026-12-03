#!/usr/bin/env python3
"""Relink a private measurement binary against the unchanged repaired Release solver."""
import argparse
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

src = Path(__file__).resolve().parents[4] / "source/simulator/solver/midpoint_fault.cc"
anchor = "    finish_assembly(evaluation.residual);"
text = src.read_text()
assert text.count(anchor) == 1
text = text.replace(anchor, anchor+'\n#include "'+str(Path(__file__).resolve().with_name("returned_stage.inc"))+'"')
copy = dest / src.name
copy.write_text(text)
entries = json.loads((build / "compile_commands.json").read_text())
entry, = (e for e in entries if "aspect.exe.release.dir/Unity/" in e["file"] and
          str(src) in Path(e["file"]).read_text())
unity = dest / Path(entry["file"]).name
unity.write_text(Path(entry["file"]).read_text().replace(str(src), str(copy)))
obj = str(dest / "recorded_stage.o")
compile_args = shlex.split(entry["command"])
compile_args[compile_args.index(entry["file"])] = str(unity)
compile_args[compile_args.index("-o") + 1] = obj
subprocess.run(compile_args, cwd=build, check=True)
link_args = shlex.split((build / "CMakeFiles/aspect.exe.release.dir/link.txt").read_text())
link_args[link_args.index(entry["output"])] = obj
link_args[link_args.index("-o") + 1] = str(dest / "aspect-release")
link_args = [arg for arg in link_args if not arg.startswith("-Wl,--dependency-file=")]
subprocess.run(link_args, cwd=build, check=True)
