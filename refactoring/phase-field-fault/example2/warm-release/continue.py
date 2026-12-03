"""Prepare and run the installed granite case; record accepted observations separately."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[4]
WORK = ROOT/"build-granite-warm-release"
ARCHIVE = ROOT/"build-granite-pulse-front/stage2-from-2511"
PRODUCTION = ARCHIVE.parent/"stage3-warm-from-2583"
EXE = (WORK/"install/bin/aspect-release").resolve()
PLUGIN = WORK/"observer/libgranite_history.release.so"
OPTION = "Reuse growing fault free phase coefficients"
CASES = {"warm":(WORK/"warm",2567,"03",2575),
         "four":(WORK/"four",2567,"03",2575),
         "rollback":(WORK/"rollback",2567,"03",2570),
         "default":(WORK/"default",2567,"03",2569),
         "production":(PRODUCTION,2583,"02",None)}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(label, ranks):
    dest,parent,gen,last = CASES[label]
    restart = ARCHIVE/"output/restart"
    if last is None:
        assert int((restart/"last_good_checkpoint.txt").read_text())==int(gen)
    source = restart/gen
    metadata = dict(line.split(maxsplit=1) for line in (source/"metadata.txt").read_text().splitlines())
    assert int(metadata["timestep_number"])==parent+1
    assert all((source/f).stat().st_size for f in ("mesh","mesh.info","mesh_fixed.data","resume.z","metadata.txt"))
    dest.mkdir(exist_ok=False)
    output = dest/"output"
    shutil.copytree(source,output/"restart"/gen)
    (output/"restart/last_good_checkpoint.txt").write_text(str(int(gen)))
    for f in source.iterdir():
        assert digest(f)==digest(output/"restart"/gen/f.name)
    for name in ("base.prm","to100.prm"):
        shutil.copy2(ARCHIVE/name,dest)
    for f in (ARCHIVE/"output").glob(f"granite-*-{parent}*.csv"):
        shutil.copy2(f,output)
    prm = (ARCHIVE/"run.prm").read_text()+f"\nset Additional shared libraries = {PLUGIN}\n"
    if label=="rollback":
        prm+=f"set Additional shared libraries = {PLUGIN}, {WORK}/reject/libreject.release.so\n"
        prm+="subsection Time stepping\n  set List of model names = fault RSF, growing fault refinement, function, reject granite trial\nend\n"
    if label!="default":
        prm+=f"subsection Solver parameters\n  set {OPTION} = true\nend\n"
    if last:
        prm+=f"subsection Termination criteria\n  set Termination criteria = end step\n  set End step = {last}\nend\n"
    (dest/"run.prm").write_text(prm)
    (dest/"identities.json").write_text(json.dumps(dict(executable=str(EXE),exe_sha256=digest(EXE),
        observer=str(PLUGIN),observer_sha256=digest(PLUGIN),parent=parent,generation=gen,ranks=ranks,
        checkpoint={f.name:digest(f) for f in source.iterdir()}),indent=2)+"\n")


def observe(folder,step,ranks):
    from granite_history import Case, compact, phase_summary
    t,s,cells = compact(folder,step,ranks)
    with (folder/f"granite-strips-{step-1:04}.csv").open() as f:
        prev = float(next(csv.DictReader(f))["time_s"])
    x,v = s["xi"],s["V"]
    r=dict(step=step,midpoint_s=(prev+t)/2,endpoint_s=t,strip35_signed_m_s=v[35],strip36_formed=int(s["formed"][36]))
    for threshold in (.01,.1):
        ids=[i for i in range(len(v)) if s["formed"][i] and v[i]>=threshold]
        for side,offset in (("left",-1),("right",1)):
            coord=""
            if ids:
                i=ids[0] if offset==-1 else ids[-1]
                j=i+offset
                coord=x[i]
                if 0<=j<len(x) and s["formed"][j] and v[j]<threshold:
                    coord+=(threshold-v[i])/(v[j]-v[i])*(x[j]-x[i])
            r[f"{side}_{threshold:g}_m"]=coord
    r.update(phase_summary(Case(folder),cells,16))
    return r


def launch(label):
    dest,parent,_,_ = CASES[label]
    sys.path.insert(0,str(ROOT/"benchmarks/granite_fault_growth/amr"))
    env = dict(os.environ,PATH="/opt/openmpi/5.0.6/bin:"+os.environ["PATH"])
    for k in ("DEAL_II_NUM_THREADS","OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
        env[k]="1"
    ranks=json.loads((dest/"identities.json").read_text())["ranks"]
    cmd=["/opt/openmpi/5.0.6/bin/mpiexec","--mca","accelerator","null","--bind-to","none","-n",str(ranks),"bash","-c",
         'cores=(0 1 3 6); exec taskset -c "${cores[OMPI_COMM_WORLD_LOCAL_RANK]}" "$@"',"rank",str(EXE),"run.prm"]
    start=time.monotonic()
    with (dest/"launcher.stdout").open("x",buffering=1) as log,(dest/"events.csv").open("x") as events, (dest/"observations.csv").open("x") as obs:
        ew=csv.writer(events)
        ew.writerow(("wall_s","event"))
        ow=None
        with subprocess.Popen(cmd,cwd=dest,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True) as proc:
            (dest/"launcher.pid").write_text(f"{os.getpid()} {proc.pid}\n")
            step=parent
            for line in proc.stdout:
                log.write(line)
                if line.startswith("*** Timestep"):
                    step=int(re.search(r"Timestep (\d+)",line)[1])
                if line.startswith("***") or any(t in line for t in ("Granite history accepted","First midpoint phase","Repeating","retrying cold")):
                    ew.writerow((time.monotonic()-start,line.strip()))
                    events.flush()
                if "Granite history accepted" in line:
                    try:
                        row=observe(dest/"output",step,ranks)
                        if ow is None:
                            ow=csv.DictWriter(obs,fieldnames=list(row))
                            ow.writeheader()
                        ow.writerow(row)
                        obs.flush()
                    except Exception as exc:
                        # A diagnostic failure must not kill the MPI job.
                        print(f"Observation {step}: {exc}",file=sys.stderr,flush=True)
            rc=proc.wait()
        ew.writerow((time.monotonic()-start,"process exit"))
    (dest/"launcher.exit").write_text(f"{rc}\n")
    return rc


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","run"))
    parser.add_argument("case",choices=CASES)
    parser.add_argument("--ranks",type=int,choices=(2,4))
    args=parser.parse_args()
    if args.action=="prepare":
        prepare(args.case,args.ranks or (4 if args.case=="four" else 2))
    else:
        raise SystemExit(launch(args.case))
