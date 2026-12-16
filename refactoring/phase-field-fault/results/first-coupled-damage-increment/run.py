"""Launch the test library inside fresh 15F frozen controls, one rank."""
import argparse
import filecmp
import resource
import shutil
import subprocess
import time
from pathlib import Path


def run(root, folder, nx, group, parts):
    name = f"{nx}-{group}"
    directory = root/folder/name
    directory.mkdir(parents=True)
    base = root/"controls"
    control = base/("fine" if nx==16 else "frozen")
    shutil.copy(control/"section.in",directory)
    for path in (base/"plugin/libsection_strip.release.so",root/"plugin/libfirst_damage.release.so"):
        shutil.copy(path,directory)
    config = (control/"strip.prm").read_text()
    config = config.replace("libsection_strip.release.so","libsection_strip.release.so, ./libfirst_damage.release.so")
    config = config.replace("set List of postprocessors =","set List of postprocessors = first damage")
    if group in ("weak","hold"):
        config = config.replace("Direct effect = 0.0137","Direct effect = 0.009")
    if group.startswith("hold"):
        config = config.replace("Hold = false","Hold = true")
        jobs = [(group,1)]
    elif group=="strength":
        jobs = [("frozen",1)]+[(mode,n) for mode in ("locked","strength") for n in parts]
    else:
        jobs = [("weak",n) for n in parts]
        if 2 in parts:
            jobs.append(("retry",2))
    (directory/"strip.prm").write_text(config)
    (directory/"jobs.txt").write_text("".join(f"{law} {n}\n" for law,n in jobs))
    for kind,args in (("validate",["--validate"]),("run",[])):
        with (directory/f"{kind}.log").open("w") as log:
            start = time.perf_counter()
            subprocess.run([base/"build/aspect-release",*args,"strip.prm"],
                           cwd=directory,timeout=7200,stdout=log,stderr=subprocess.STDOUT,
                           check=True)
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    (directory/"cost").write_text(f"{time.perf_counter()-start:.4f} {peak}\n")
    for law,n in jobs:
        assert (directory/f"{nx}-{law}-{n}.bin").stat().st_size>0
    if ("retry",2) in jobs:
        assert "Rejected private trial" in (directory/"run.log").read_text()
        assert filecmp.cmp(directory/f"{nx}-weak-2.bin",directory/f"{nx}-retry-2.bin",shallow=False)
    if group=="strength" or (group=="hold_strength" and nx==8):
        baseline = control if group=="strength" else base/"held"
        for file in ["cuts.bin","fields-0.bin","points-0.bin","steps.txt"]:
            assert filecmp.cmp(directory/"out"/file,baseline/"out"/file,shallow=False), file
    print(name,(directory/"cost").read_text().strip(),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("folder")
    parser.add_argument("nx",type=int,choices=(8,16))
    groups = ["strength","weak","hold","hold_strength"]
    parser.add_argument("--groups",nargs="+",choices=groups,default=groups)
    parser.add_argument("--parts",nargs="+",type=int,default=[1,2,4,8])
    args = parser.parse_args()
    for group in args.groups:
        run(args.root.resolve(),args.folder,args.nx,group,args.parts)
