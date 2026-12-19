"""Link one private diagnostic object against unchanged Release objects."""
from pathlib import Path
import os
import shlex
import subprocess
import sys

repo = Path.cwd()
build = Path(os.environ["a"])
diagnostic = build.parent/"interior"
diagnostic.mkdir(exist_ok=True)
here = Path(__file__).resolve().parent
owner = repo/"source/simulator/solver/stationary_growth.cc"
target = Path("CMakeFiles/aspect.exe.release.dir")
unit, = [p for p in (build/target/"Unity").glob("*.cxx") if str(owner) in p.read_text()]
obj = str(unit.relative_to(build))+".o"
# Reuse the example writer so all probe files have the normal physical layout.
example = (repo/"benchmarks/growing_fault/finite_seed/loading.cc").read_text()
writer = example[example.index("    void write_pair"):].split("\n    }\n", 1)[0]+"\n    }\n"
code = owner.read_text()
marker = "    std::shared_ptr<StationaryGrowth> attempt("
retry = "trial->retry_duration=left-start;"
assert code.count(marker) == code.count(retry) == 1
code = code.replace(marker, writer+(here/"interior.cc").read_text()+"\n"+marker)
code = code.replace(retry, "trial->retry_duration=interior_low(p,time,low,high)-start;")
(diagnostic/owner.name).write_text("#include <fstream>\n"+code)
new_unit = diagnostic/unit.name
new_unit.write_text(unit.read_text().replace(str(owner), str(diagnostic/owner.name)))

if sys.argv[1] == "compile":
    # Use the generated flags, include paths and precompiled header unchanged.
    flags = {}
    for line in (build/target/"flags.make").read_text().splitlines():
        if line.startswith("CXX_"):
            key, values = line.split(" = ", 1)
            flags[key] = shlex.split(values)
    command = ["/opt/gcc/12.4.0/bin/g++", *flags["CXX_DEFINES"], *flags["CXX_INCLUDES"],
               *flags["CXX_FLAGS"], "-include", str(build/target/"cmake_pch.hxx"),
               "-c", str(new_unit), "-o", str(diagnostic/"search.o")]
else:
    assert sys.argv[1] == "link"
    command = shlex.split((build/target/"link.txt").read_text())
    assert command.count(obj) == 1
    command[command.index(obj)] = str(diagnostic/"search.o")
    command[command.index("-o")+1] = str(diagnostic/"aspect")
    command = [s for s in command if not s.startswith("-Wl,--dependency-file=")]
print(shlex.join(command), flush=True)
subprocess.run(command, cwd=build, check=True)
