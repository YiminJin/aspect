"""Bounded local queue. Save physical stops and continue independent cases."""
from pathlib import Path
import argparse
import datetime
import subprocess
import sys

from history19c import History
from steering import here
from evolve import key
from walls import inspect
from chart import save, table
from parents import generated

jobs = {
    "first":[("3_p_0",-2),("3_m_0",2),("3_m_0",-2)],
    "dose":[("3_f_0_split",1),("3_f_0_split",-1),("3_p_0",1),("3_p_0",-1)],
}
for mesh in ("4","3h"):
    for dose in (2,1):
        jobs[f"{mesh}x{dose}"] = [(mesh+"_"+name,dose*sign)
                                  for name in ("f_0_split","p_0") for sign in (1,-1)]


def run(root,name,dose):
    tag = key(name,dose)
    folder = root/"work"/tag
    assert not folder.exists(),folder
    if name in generated and not (root/"parent"/(name+".json")).exists():
        with (root/"logs"/(name+"-neutral")).open("x") as log:
            subprocess.run([sys.executable,here/"parents.py",root,name],stdout=log,
                           stderr=subprocess.STDOUT,check=True)
    print(datetime.datetime.now().isoformat(),tag,flush=True)
    with (root/"logs"/(tag+".log")).open("x") as log:
        result = subprocess.run([sys.executable,here/"evolve.py",root,name,str(dose)],
                                stdout=log,stderr=subprocess.STDOUT)
    if result.returncode:
        if not (folder/"failed.npz").exists():
            return False
        rows = list(inspect(History(root,name,dose)))
        save(root/"data"/f"stop-{tag}.csv",rows)
        if min(r["exterior"] for r in rows)>=0:
            return False
        print("Censored at exterior loss",flush=True)
    last = table(folder/"cost.csv")[-1]
    print(tag,last["step"],last["time"],last["cpu"],flush=True)
    return True


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("groups",nargs="+")
    args = parser.parse_args()
    failures = []
    for group in args.groups:
        if group in jobs:
            queue = jobs[group]
        else:
            name,dose = group.split("@")
            queue = [(name,int(dose))]
        for name,dose in queue:
            if not run(args.root,name,dose):
                failures.append(key(name,dose))
                print("Inspect failure",failures[-1],flush=True)
    if failures:
        raise SystemExit(str(failures))
