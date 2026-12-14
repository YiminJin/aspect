"""Fresh 60-degree BP3 local controls using the checked-in input and plugin."""
import argparse
import math
from pathlib import Path
import subprocess
import sys
import time

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("exe", type=Path)
parser.add_argument("case", type=Path)
parser.add_argument("--ranks", type=int, default=2)
parser.add_argument("--end", type=int, default=4)
parser.add_argument("--creep", type=int, default=16, help="first prescribed ID (16 leaves all free)")
parser.add_argument("--ceiling", type=float, default=4e7)
parser.add_argument("--resume", action="store_true")
args = parser.parse_args()
case = args.case.resolve()
bp = Path("benchmarks/bp3_qd_thrust")
plugin = Path("build-handoff/final/bp/libbp3_qd.release.so").resolve()
vertices = case/"historical-vertices.txt"
tag = "resume" if args.resume else "fresh"
if not args.resume:
    case.mkdir(parents=True)
    with vertices.open("x") as data:
        subprocess.run([sys.executable, bp/"make_historical_vertices.py", "--height", "125"], stdout=data, check=True)
points = [list(map(float, row.split()[1:3])) for row in vertices.read_text().splitlines()[2:]]
assert len(points) == 16
start = 40000 if args.creep == len(points) else math.dist(points[0], points[args.creep])
text = (bp/"production.prm").read_text().replace("include bp3-common.prm", (bp/"bp3-common.prm").read_text())
text = text.replace("./libbp3_qd.so", str(plugin)).replace("BP3 integrated loading", "BP3 balanced loading")
text += f"""
set Output directory = output
set Maximum time step = {args.ceiling}
set Maximum first time step = {min(4e6, args.ceiling)}
set Resume computation = {str(args.resume).lower()}
subsection Geometry model
  subsection Box
    set Box origin X coordinate = -62.5
    set X extent = 250
    set Y extent = 125
    set X repetitions = 4
    set Y repetitions = 2
  end
end
subsection Mesh refinement
  set Minimum refinement level = 0
  set Initial global refinement = 5
  subsection BP3 historical footprint
    set Refine bottom contact = true
  end
end
subsection Material model
  subsection Phase field fault
    set Deep creep start arclength = {start:.17g}
  end
end
subsection Postprocess
  subsection BP3 profiles
    set Time interval = 0
  end
end
subsection Termination criteria
  set Termination criteria = end step
  set End step = {args.end}
end
"""
with (case/(tag+".prm")).open("x") as prm:
    prm.write(text)
with (case/(tag+".log")).open("x") as log:
    start = time.monotonic()
    result = subprocess.run(["mpirun", "-np", str(args.ranks), args.exe.resolve(), tag+".prm"],
                            cwd=case, stdout=log, stderr=subprocess.STDOUT, timeout=480)
    (case/(tag+".cost")).write_text(f"{args.ranks} {time.monotonic()-start:.6f} {result.returncode}\n")
    result.check_returncode()
