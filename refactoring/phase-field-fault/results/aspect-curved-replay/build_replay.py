"""Overlay one private translation unit on the verified 20C.2 build."""
from pathlib import Path
import shutil
import subprocess
import sys

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent/"aspect-curved-entry"))
import build

name = Path("source/simulator/solver/stationary_growth.cc")
work = build.out/"replay"
work.mkdir(exist_ok=True)
source = work/name
source.parent.mkdir(exist_ok=True, parents=True)
shutil.copyfile(build.private/name, source)
subprocess.run(["patch", "-d", work, "-p1", "-i", here/"replay.patch"], check=True)
build.flags["CXX_INCLUDES"].append("-I"+str(here))
# Compile remaining unity sources once. Keep original objects and executable.
replacements = {}
for unit, text in build.units():
    path = build.obj/unit.name
    assert path.read_text() == text
    if str(build.private/name) in text:
        path = work/unit.name
        other = text.replace(f'#include "{build.private/name}"', "")
        assert other != text
        if not path.exists() or other != path.read_text() or not Path(str(path)+".o").exists():
            path.write_text(other)
            build.compile_unit(path, str(path)+".o")
    replacements[str(unit.relative_to(build.build))+".o"] = str(path)+".o"
build.compile_unit(source, work/"replay.o")
build.link.insert(1, str(work/"replay.o"))
build.executable(work/"aspect", replacements)
