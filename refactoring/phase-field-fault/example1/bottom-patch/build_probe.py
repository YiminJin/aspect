"""Relink a private accepted-Q8 recorder and point perturbation for contact qualification."""
import json
from pathlib import Path
import shlex
import subprocess
import sys

here = Path(__file__).resolve().parent
root = here.parents[3]
build, work = (Path(p).resolve() for p in sys.argv[1:])
work.mkdir(exist_ok=False, parents=True)
source = root / "source/simulator/solver/fault_stokes_coupling.cc"
text = source.read_text()
capture = "const auto points = sample_bulk(solution,nullptr,true);"
raw = "const double compression = material.normal_compression(position,pressure[q],frame.normal*(stress*frame.normal));"
if text.count(capture) != 1 or text.count(raw) != 1:
    raise ValueError("Expected the accepted sampler and the raw traction before filtering")
# Archive the previous contact study's exact recorder in the measurement directory.
observer = here / "accepted_samples.inc"
text = text.replace(capture, capture + '\n#include "' + str(observer) + '"')
text = text.replace(raw, raw.replace("const double", "double") + """
              // Test build only. Change a single resolved pressure sample, on its owner.
              static const char *target_cell = std::getenv("CONTACT_TEST_CELL");
              if (target_cell && q == std::stoul(std::getenv("CONTACT_TEST_Q")) &&
                  cell->id().to_string() == target_cell)
                {
                  const double desired = std::stod(std::getenv("CONTACT_TEST_RAW"));
                  pressure[q] += desired - compression;
                  compression = desired;
                }
""")
copy = work / source.name
copy.write_text(text)
entries = json.loads((build / "compile_commands.json").read_text())
entry, = (e for e in entries if "aspect.exe.release.dir/Unity" in e["file"] and str(source) in Path(e["file"]).read_text())
unit = Path(entry["file"])
(work / unit.name).write_text(unit.read_text().replace(str(source), str(copy)))
args = shlex.split(entry["command"])
args[args.index("-o")+1] = str(work/"observer.o")
args[args.index("-c")+1] = str(work/unit.name)
subprocess.run(args, cwd=build, check=True)
args = shlex.split((build/"CMakeFiles/aspect.exe.release.dir/link.txt").read_text())
args[args.index(entry["output"])] = str(work/"observer.o")
args[args.index("-o")+1] = str(work/"aspect-release")
subprocess.run([a for a in args if not a.startswith("-Wl,--dependency-file=")], cwd=build, check=True)
