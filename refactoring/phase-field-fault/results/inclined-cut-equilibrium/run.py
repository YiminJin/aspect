"""Launch one private Simulator case in a new directory."""
import argparse
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import time

if sys.argv[1]=="rank":
    code = subprocess.call(sys.argv[2:])
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    print("13B-rank",os.environ["OMPI_COMM_WORLD_RANK"],usage.ru_utime,usage.ru_stime,usage.ru_maxrss,flush=True)
    sys.exit(code)

parser = argparse.ArgumentParser()
parser.add_argument("scratch",type=Path)
parser.add_argument("name")
parser.add_argument("ranks",type=int)
parser.add_argument("--resume")
parser.add_argument("--clean")
parser.add_argument("--corrupt",action="store_true")
args = parser.parse_args()
w = args.scratch.resolve()
directory = w/args.name
directory.mkdir()
source = Path(__file__).resolve()
deck = f"set Additional shared libraries = {w}/build/libinclined.release.so\n"
deck += source.with_name("band.prm").read_text()
if args.clean:
    proposals = (w/args.clean/"decisions.txt").read_text().splitlines()
    dt, = [line.split()[-2] for line in proposals if line.endswith(" 1")]
    (directory/"clean-duration").write_text(dt+"\n")
if args.corrupt:
    (directory/"corrupt").touch()
if args.resume:
    checkpoint = Path("output/restart/01")
    shutil.copytree(w/args.resume/checkpoint,directory/checkpoint)
    deck += """set Resume computation = true
subsection Checkpointing
  set Resume checkpoint = 1
end
"""
elif not args.clean and not args.corrupt:
    deck += """subsection Checkpointing
  set Steps between checkpoint = 9
  set Number of checkpoints to keep = 4
end
"""
(directory/"case.prm").write_text(deck)
command = ["mpirun","--bind-to","none","-np",str(args.ranks),sys.executable,source,"rank",
           w/"experiment/aspect-release","case.prm"]
start = time.monotonic()
with (directory/"run.log").open("w") as out:
    code = subprocess.call(command,cwd=directory,stdout=out,stderr=subprocess.STDOUT,timeout=600)
wall = time.monotonic()-start
(directory/"cost").write_text(f"{args.ranks} {wall} {code}\n")
print(args.name,code,wall,flush=True)
if args.corrupt:
    assert code and "Signed area and line work differ" in (directory/"run.log").read_text()
else:
    sys.exit(code)
