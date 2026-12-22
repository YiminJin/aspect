"""Relink the 20C.9 experiment with the interval velocity in the wall power."""
from pathlib import Path
import os
import shutil
import subprocess
import sys

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/"aspect-curved-entry"))
import build

root = Path(os.environ["t"])
original = root/"replay"
work = root/"fixed/replay"
unit = Path("source/simulator/solver/stationary_growth.cc")
source = work/unit
source.parent.mkdir(exist_ok=True,parents=True)
assert original.resolve()!=work.resolve() and build.out!=root
shutil.copyfile(original/unit,source)
shutil.copyfile(original/unit.parent/"replay.h",source.parent/"replay.h")
control = here.parent/"aspect-curved-replay"
shutil.copyfile(control/"trbdf2.h",source.parent/"trbdf2.h")
subprocess.run(["patch","-d",source.parent,"-p1","-i",here/"wall.patch"],check=True)

build.flags["CXX_INCLUDES"].append("-I"+str(control))
replacements = {}
for file,body in build.units():
    path = build.obj/file.name
    assert path.read_text()==body
    if str(build.private/unit) in body:
        path = build.out/"replay"/file.name
        assert path.read_text()==body.replace(f'#include "{build.private/unit}"',"")
    replacements[str(file.relative_to(build.build))+".o"] = str(path)+".o"
build.compile_unit(source,work/"replay.o")
build.link.insert(1,str(work/"replay.o"))
build.executable(work/"aspect",replacements)
seed = work.parent/"seed"
if not seed.is_symlink():
    seed.symlink_to(root/"seed",target_is_directory=True)
assert seed.samefile(root/"seed")
