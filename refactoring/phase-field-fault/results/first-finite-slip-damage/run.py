"""Launch one private continuation inside the ordinary 15F control."""
import argparse
from pathlib import Path
import resource
import shutil
import subprocess
import time


def launch(root,folder,n,law,command):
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
    (job/"task").write_text(command+"\n")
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
    args = parser.parse_args()
    launch(args.root.resolve(),args.folder,args.n,args.law,args.command)
