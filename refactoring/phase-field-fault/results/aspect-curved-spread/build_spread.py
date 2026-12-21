"""Reuse the 20C.8 Release build. Change only the private replay bounds and output."""
from pathlib import Path
import os
import subprocess
import sys

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent/"aspect-curved-entry"))
import build

control = here.parent/"aspect-curved-replay"
work = Path(os.environ["t"])/"replay"
work.mkdir(exist_ok=True)
unit = Path("source/simulator/solver/stationary_growth.cc")
original = build.out/"replay"
assert work.resolve()!=original.resolve()
source = work/unit
source.parent.mkdir(exist_ok=True, parents=True)
source.write_bytes((build.private/unit).read_bytes())
subprocess.run(["patch", "-d", work, "-p1", "-i", control/"replay.patch"], check=True)
assert source.read_bytes()==(original/unit).read_bytes()
header = source.parent/"replay.h"
header.write_bytes((control/"replay.h").read_bytes())
subprocess.run(["patch","-d",header.parent,"-p1","-i",here/"records.patch"],check=True)

build.flags["CXX_INCLUDES"].append("-I"+str(control))
replacements = {}
for file, body in build.units():
    path = build.obj/file.name
    assert path.read_text()==body
    if str(build.private/unit) in body:
        path = original/file.name
        assert path.read_text()==body.replace(f'#include "{build.private/unit}"',"")
    replacements[str(file.relative_to(build.build))+".o"] = str(path)+".o"
build.compile_unit(source, work/"replay.o")
build.link.insert(1,str(work/"replay.o"))
build.executable(work/"aspect",replacements)
