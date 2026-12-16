"""Launch one private continuation inside the ordinary 15F control."""
import argparse
from pathlib import Path
import resource
import shutil
import subprocess
import time

from mixed_path import Snapshot, approach, fork, label


def schedule(parts):
    parent,left = "donor",0.
    for right in [*(i/128 for i in range(1,9)),*approach(1)]:
        step = "coupled-"+label(right)
        yield parent,step,"coupled",left,right
        parent,left = step,right
    for mode in ["coupled","frozen","locked"]:
        start,q = parent,left
        last = 8 if mode=="coupled" else 3.75
        for i in range(1,round((last-fork)*parts)+1):
            right = fork+i/parts
            step = mode+"-"+label(right)
            yield start,step,mode,q,right
            start,q = step,right
    before = 3.75-2/parts
    start = "coupled-"+label(before)
    yield start,"bad","reject",before,3.75
    yield start,"again-m","retry",before,before+1/parts
    yield "again-m","again-e","retry",before+1/parts,3.75


def event_trials(folder):
    """Only the times come from the mixed calculation. Restore C++ parents."""
    for event in ["speed","travel"]:
        left = Snapshot.read(folder/f"{event}-left.npz").q
        for side in ["lo","hi"]:
            q = Snapshot.read(folder/f"{event}-{side}.npz").q
            assert q>left
            yield "coupled-"+label(left),event+"-"+side,"trial",left,q


def retain_prefix(source,job,tasks):
    """Keep only complete coupled pairs. Rebuild controls from the fork."""
    def records(name):
        for prefix in ["prefix-",""]:
            path = source/(prefix+name)
            if path.exists():
                yield from path.read_text().splitlines()
    progress = iter(records("progress"))
    stages = iter(records("iterations.csv"))
    with (job/"prefix-progress").open("w") as history, (job/"prefix-iterations.csv").open("w") as costs:
        for task in tasks:
            _,step,mode,left,right = task
            if mode!="coupled" or not (source/(step+".state")).exists():
                yield task
                yield from tasks
                return
            row = next(progress)
            name,start,end = row.split()[:3]
            assert name==step and float(start)==left and float(end)==right
            print(row,file=history)
            for tag in ["m","e"]:
                stage = next(stages)
                assert stage.startswith(step+"-"+tag+",")
                print(stage,file=costs)
            for ext in [".bin",".state"]:
                shutil.copy(source/(step+ext),job)
            if right==3.75:
                for filename in ["derivatives.csv","subtraction.csv"]:
                    shutil.copy(source/filename,job)


def prepare(job,command,source):
    if command=="check":
        return command
    lines = ["advance"]
    if command=="events":
        tasks = event_trials(job.parents[1]/job.name/"pre1/n32/coupled")
    elif command=="tangent":
        left = 3.75-1/32
        tasks = [("coupled-"+label(left),"probe","coupled",left,3.75)]
    else:
        tasks = schedule(int(command))
        if source:
            tasks = retain_prefix(source,job,tasks)
    if source:
        assert (source/"section.in").read_bytes()==(job/"section.in").read_bytes()
    for parent,step,mode,left,right in tasks:
        if source and not command.isdigit():
            shutil.copy(source/(parent+".state"),job)
        lines.append(f"{parent} {step} {mode} {left} {right}")
    return "\n".join(lines)


def launch(root,folder,n,law,command,restart=None):
    base = root/"controls"
    control = base/("fine" if n==16 else "frozen")
    job = root/folder/f"{n}-{law}"
    job.mkdir(parents=True)
    for path in [control/"section.in",control/"libsection_strip.release.so",root/"cpp/libfinite_slip.release.so"]:
        shutil.copy(path,job)
    text = (control/"strip.prm").read_text()
    text = text.replace("libsection_strip.release.so","libsection_strip.release.so, ./libfinite_slip.release.so")
    text = text.replace("set List of postprocessors =","set List of postprocessors = finite slip")
    if law=="weak":
        text = text.replace("Direct effect = 0.0137","Direct effect = 0.009")
    (job/"strip.prm").write_text(text)
    tasks = command(job) if callable(command) else prepare(job,command,root/restart/job.name if restart else None)
    (job/"task").write_text(tasks+"\n")
    for name,options in [("validate",["--validate"]),("run",[])]:
        start = time.perf_counter()
        with (job/f"{name}.log").open("w") as log:
            subprocess.run([base/"build/aspect-release",*options,"strip.prm"],cwd=job,stdout=log,
                           stderr=subprocess.STDOUT,check=True)
    rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    (job/"cost").write_text(f"{time.perf_counter()-start:.6f} {rss}\n")
    assert (job/"inversion.csv").is_file()
    print(job.name,(job/"cost").read_text().strip(),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("folder")
    parser.add_argument("n",type=int,choices=[8,16])
    parser.add_argument("law",choices=["strength","weak"])
    parser.add_argument("command",default="check",nargs="?")
    parser.add_argument("--restart",help="read completed checkpoints in this prior job group")
    args = parser.parse_args()
    launch(args.root.resolve(),args.folder,args.n,args.law,args.command,args.restart)
