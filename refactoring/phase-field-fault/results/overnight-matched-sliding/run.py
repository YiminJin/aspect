"""Generate private ordered sections and run ordinary ASPECT in new directories."""
import argparse
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import time

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent/"matched-stationary-transfer"))
D = 1/1024


def fixtures(root):
    from fixtures import donor, emit
    folder = root/"input"
    folder.mkdir()
    for n in [4,8]:
        s, data = donor(n,4,"Q2")
        emit(folder,str(n),s,data)
        lines = (folder/f"{n}.in").read_text().splitlines()
        for i in range(s.cells):
            for q in range(4):
                k = 7+5*i+q
                lines[k] = f"{i} {q} "+lines[k]
        (folder/f"{n}.strip").write_text("\n".join(lines)+"\n")


def change(text, key, value):
    line, = [line for line in text.splitlines() if line.strip().startswith("set "+key+" =")]
    return text.replace(line, line.split("=")[0]+"= "+str(value))


def launch(root, args):
    folder = root/args.name
    folder.mkdir()
    prm = (here/"strip.prm").read_text()
    for key, value in [("X repetitions",args.nx),("Y repetitions",8*args.n),
                       ("Maximum first time step",D/args.split),("Maximum time step",D/args.split),
                       ("Direct effect",args.a),("End time",args.end*D),
                       ("Steps between checkpoint",8*args.split+1 if args.save else 0)]:
        prm = change(prm,key,value)
    for key, option in [("Hold",args.hold),("Test retry",args.retry),("Half steps",args.clean)]:
        if option:
            prm = change(prm,key,"true")
    if args.restart:
        shutil.copytree(root/args.restart/"out/restart/01",folder/"out/restart/01")
        prm += "\nset Resume computation = true\nsubsection Checkpointing\n set Resume checkpoint = 1\nend\n"
    if args.exports:
        prm = change(prm,"List of postprocessors","phase field fault history")
    if args.split_after is not None:
        # A second ordinary run can explicitly resolve a flagged interval.
        # Keep all acceptance decisions with ASPECT's original plugins.
        prm = prm.replace("fault RSF, strip clock","fault RSF, strip clock, function")
        prm += f"""
subsection Time stepping
  subsection Function
    set Function expression = if(time>={args.split_after*D},{D/2},{D})
  end
end
"""
    section = (root/"input"/f"{args.n}.strip").read_text().splitlines()
    if args.invalid:
        corrupt(args.invalid,section)
    if args.invalid=="calibration":
        prm = change(prm,"Cohesion",84.e6)
    if args.invalid=="geometry":
        prm = change(prm,"X extent",1.1)
    if args.invalid=="bound":
        prm = change(prm,"Prescribed fault compression",140.e6)
    (folder/"section.in").write_text("\n".join(section)+"\n")
    (folder/"strip.prm").write_text(prm)
    (folder/"libsection_strip.release.so").symlink_to(root/"plugin/libsection_strip.release.so")
    exe = str(root/"build/aspect-release")
    prefix = ["mpirun","--bind-to","none","-np",str(args.ranks)] if args.ranks>1 else []
    with (folder/"validate.log").open("w") as f:
        subprocess.run([exe,"--validate","strip.prm"],cwd=folder,stdout=f,stderr=subprocess.STDOUT,check=True)
    start = time.monotonic()
    with (folder/"run.log").open("w") as f:
        result = subprocess.run(prefix+[exe,"strip.prm"],cwd=folder,stdout=f,stderr=subprocess.STDOUT,timeout=9000)
    duration = time.monotonic()-start
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    (folder/"cost").write_text(f"{duration} {usage.ru_utime+usage.ru_stime} {usage.ru_maxrss}\n")
    if args.invalid:
        log = " ".join((folder/"run.log").read_text().split())
        assert result.returncode and failures[args.invalid] in log, (args.name, log[-1200:])
    elif result.returncode:
        raise RuntimeError(folder/"run.log")
    print(args.name, result.returncode, round(duration,2), flush=True)


failures = dict(phase="checkpoint layout", previous="checkpoint layout", rule="ordered Q4",
                bound="integrated compliance bound",
                weights="ordered Q4", order="missing or out of order", missing="missing or out of order",
                calibration="phase calibration differ",geometry="two horizontal contacts")


def corrupt(case, lines):
    from decimal import Decimal, localcontext
    if case in ("previous","phase"):
        count = int(lines[0].split()[0])
        row = 6+5*(count//2)
        values = lines[row].split()
        index = 1 if case=="previous" else 4
        with localcontext() as ctx:
            ctx.prec = 45
            values[index] = str(Decimal(values[index])+Decimal("1e-24"))
        lines[row] = " ".join(values)
    if case=="rule":
        lines[2],lines[3] = lines[3],lines[2]
    if case=="weights":
        lines[2] = lines[2].split()[0]+" 1.e-5"
    if case=="order":
        lines[7],lines[8] = lines[8],lines[7]
    if case=="missing":
        del lines[9]


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("name")
    parser.add_argument("--nx",type=int,default=8)
    parser.add_argument("--n",type=int,default=4)
    parser.add_argument("--a",type=float,default=.0137)
    parser.add_argument("--split",type=int,default=4)
    parser.add_argument("--split-after",type=float,help="Time in D after which to cap the replay at D/2")
    parser.add_argument("--end",type=float,default=13)
    parser.add_argument("--ranks",type=int,default=1)
    parser.add_argument("--restart")
    parser.add_argument("--invalid",choices=failures)
    for option in ("hold","save","retry","clean","exports"):
        parser.add_argument("--"+option,action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.name=="fixtures":
        fixtures(root)
    else:
        launch(root,args)
