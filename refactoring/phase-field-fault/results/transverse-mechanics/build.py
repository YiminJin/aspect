"""Add a private Catch2 probe and the existing dashpot to a Release link."""
import json
from pathlib import Path
import shlex
import subprocess
import sys

build, out = (Path(p).resolve() for p in sys.argv[1:])
out.mkdir(parents=True)
unit = Path("unit_tests/fixed_fault.cc").resolve()
entry, = [e for e in json.loads((build/"compile_commands.json").read_text())
          if "aspect.exe.release.dir/Unity/" in e["file"] and str(unit) in Path(e["file"]).read_text()]
link = shlex.split((build/"CMakeFiles/aspect.exe.release.dir/link.txt").read_text())
assert link[link.index("-o")+1] == "aspect-release"
link[link.index("-o")+1] = str(out/"probe")
for i, arg in enumerate(link):
    if "--dependency-file=" in arg:
        link[i] = "-Wl,--dependency-file="+str(out/"link.d")

for src in (Path(__file__).with_name("probe.cc"), Path("benchmarks/growing_fault/linear_resistance.cc")):
    obj = str(out/src.with_suffix(".o").name)
    command = shlex.split(entry["command"])
    command[command.index(entry["file"])] = str(src.resolve())
    command[command.index(entry["output"])] = obj
    subprocess.run(command, cwd=build, check=True)
    link.insert(link.index("-o"), obj)

subprocess.run(link, cwd=build, check=True)
