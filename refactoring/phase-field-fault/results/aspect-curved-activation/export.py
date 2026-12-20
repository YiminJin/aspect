"""Recompile only the geometry observer. Reuse the private 20C.2 solver objects."""
import os
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
entry = here.parent/"aspect-curved-entry"
sys.path.insert(0,str(entry))
import build

copy = Path(os.environ["t"])/"entry"
copy.mkdir(exist_ok=True)
old = build.obj
build.obj = copy
marker = "    rule.cuts.clear();"
text = (entry/"geometry.cc").read_text()
assert text.count(marker)==1
source = copy/"observation.cc"
source.write_text(text.replace(marker,'#include "' + str(here/"export.h") + '"\n'+marker))
build.compile_unit(source, "geometry.o")
objects = {str(unit.relative_to(build.build))+".o":str(old/(unit.name+".o")) for unit,_ in build.units()}
build.executable("aspect",objects)
