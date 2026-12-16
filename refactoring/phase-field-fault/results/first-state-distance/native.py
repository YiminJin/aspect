"""Supply clocks only. Every continuation in ASPECT restores a native parent."""
import argparse
from pathlib import Path
import shutil
import sys

import numpy as np

from resolve import branches, schedule, start
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"first-finite-slip-damage"))
from run import launch


def restore(source,job,name):
    assert (source/"section.in").read_bytes()==(job/"section.in").read_bytes()
    for extension in (".bin",".state"):
        shutil.copy(source/(name+extension),job)


def ramp(root,job,n,law,controls):
    events = np.loadtxt(root/"r1"/job.name/"events.csv",delimiter=",",skiprows=1)
    stop = int(events[-1,0])
    for mode in (branches[1:] if controls else branches[:1]):
        parent = mode+"-245760"
        restore(root/"baseline/main"/job.name,job,parent)
        left = start
        for i,q in enumerate(schedule(law,1),1):
            for j,event in enumerate(events,1):
                if event[0]!=i:
                    continue
                assert left==event[2]
                if mode=="coupled" and (n==8 or j==4):
                    for side,time in zip(("lo","hi"),event[3:5]):
                        yield parent,f"bound{j}-{side}","trial",left,time,-1,0
                yield parent,f"event{j}-{mode}",mode,left,event[-1],-1,0
            if i==stop:
                break
            name = f"{mode}{i}"
            yield parent,name,mode,left,q,-1,0
            parent,left = name,q


def replay(root,job,source,hold):
    """Restart into another process. Reject a singular endpoint before replay."""
    folder = root/source/job.name
    records = [line.split() for line in (folder/"task").read_text().splitlines()[1:]]
    coupled = [row for row in records if row[2]=="coupled"]
    last = coupled[-1]
    previous = next(row for row in coupled if row[1]==last[0])
    assert (float(last[5])>=0)==hold
    parent = previous[0]
    restore(folder,job,parent)
    yield parent,"bad","reject",previous[3],last[4],last[5],0
    yield *previous[:-1],int(not hold)
    yield last


def hold_steps(root,job,parts):
    origin = "event4-coupled"
    restore(root/"ramp"/job.name,job,origin)
    q = float((job/(origin+".state")).open("rb").readline().split()[2])
    for mode in ("coupled","frozen"):
        parent,left = origin,q
        for i in range(1,parts+1):
            name = f"{mode}{i}"
            right = q+i/(64*parts)
            yield parent,name,mode,left,right,q,0
            parent,left = name,right


def run(root,n,law,group,parts):
    def tasks(job):
        if group in ("controls-ramp","ramp"):
            rows = ramp(root,job,n,law,group=="controls-ramp")
        elif group=="hold":
            rows = hold_steps(root,job,parts)
        else:
            rows = replay(root,job,group.split("-")[1],group=="restart-hold")
        return "resolved\n"+"\n".join(" ".join(map(str,row)) for row in rows)
    launch(root,group,n,law,tasks)
    if group.startswith("restart"):
        job = root/group/f"{n}-{law}"
        first = root/group.split("-")[1]/job.name
        assert (job/"rejected").is_file() and not (job/"bad.state").exists()
        for line in (job/"task").read_text().splitlines()[-2:]:
            for extension in (".bin",".state"):
                name = line.split()[1]+extension
                assert (job/name).read_bytes()==(first/name).read_bytes()


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("n",type=int)
    cli.add_argument("law",choices=["strength","weak"])
    cli.add_argument("groups",nargs="+",choices=["ramp","controls-ramp","restart-ramp","hold","restart-hold"])
    cli.add_argument("--parts",type=int,default=16)
    args = cli.parse_args()
    for group in args.groups:
        run(args.root.resolve(),args.n,args.law,group,args.parts)
