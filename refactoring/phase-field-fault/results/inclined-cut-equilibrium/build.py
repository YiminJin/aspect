"""Recompile the dispatch in scratch and retain the private 12D aligned branch."""
import json
from pathlib import Path
import shlex
import subprocess
import sys

here = Path(__file__).resolve().parent
sdk = Path("build-handoff/build").resolve()
cache,work = [Path(s).resolve() for s in sys.argv[1:]]
out = work/"experiment"
out.mkdir(exist_ok=True)
source = Path("source/simulator/solver_schemes.cc").resolve()
original = source.read_text()
marker = "    if constexpr (dim == 2)\n      if (coupled_newton_material)"
assert original.count(marker)==1
hook = """    if constexpr (dim == 2)
      if (auto *pilot = dynamic_cast<Inclined::MechanicalStep *>(material_model.get()))
        {
          const auto control = pilot->solve(solution);
          current_linearization_point = solution;
          nonlinear_iteration = control.last_step();
          signals.post_nonlinear_solver(control);
          return;
        }

"""
changed = out/source.name
changed.write_text(f'#include "{here}/dispatch.h"\n'+original.replace(marker,hook+marker))
target = sdk/"CMakeFiles/aspect.exe.release.dir"
link = (target/"link.txt").read_text()
objects = {i:cache/("experiment" if i in (18,22,53) else "base")/f"unity_{i}_cxx.o"
           for i in (0,18,22,52,53)}
for item in json.loads((sdk/"compile_commands.json").read_text()):
    unit = Path(item["file"])
    if unit.parent!=target/"Unity":
        continue
    number = int(unit.name.split("_")[1])
    if str(source) in unit.read_text():
        assert number==54
        copy = out/unit.name
        copy.write_text(unit.read_text().replace(str(source),str(changed)))
        objects[number] = copy.with_suffix(".o")
        cmd = item["command"].replace(str(unit),str(copy)).replace(item["output"],str(objects[number]))
        subprocess.run(shlex.split(cmd),cwd=sdk,check=True)
    if number in objects:
        assert objects[number].exists() and item["output"] in link
        link = link.replace(item["output"],str(objects[number]))
assert len(objects)==6
link = link.replace(" -o aspect-release ",f" -o {out}/aspect-release ")
link = link.replace("CMakeFiles/aspect.exe.release.dir/link.d",str(out/"link.d"))
subprocess.run(shlex.split(link)+["-lquadmath"],cwd=sdk,check=True)
subprocess.run(["sha256sum",*objects.values(),out/"aspect-release"],check=True)
