"""Drive ordinary ASPECT jobs. A separate time plugin observes provisional states."""
from pathlib import Path
import argparse
import gzip
import os
import re
import resource
import shutil
import sys
import subprocess
import time

here = Path(__file__).resolve().parent
out = "output-stationary-cuts"
restart = {"same": "serial", "split": "serial", "joined": "parallel", "incompatible": "serial"}
failures = {"incompatible": "checkpoint layout, loading or physical parameters differ",
            "relax": "no finite Viscosity", "amr": "fixed mesh without adaptation",
            "growth": "Fix cohesive phase = true", "boundary": "strictly inside the mesh",
            "moving": "require homogeneous walls", "noquad": "build with binary128"}
jobs = ("serial", "parallel", "clean", "same", "split", "joined", "incompatible",
        "fixed", "horizontal", "changed", "relax", "growth", "amr", "moving", "boundary",
        "krylov", "export", "plain", "plain-two")


def run(build, root, name):
    case = root/name
    case.mkdir(parents=True)
    benchmark = build/"plugin"
    prm = (benchmark/"stationary.prm").read_text()
    lib = benchmark/"libstationary_cuts.release.so"
    (case/lib.name).symlink_to(lib)
    ranks = 2 if name in ("parallel", "krylov", "split", "plain-two") else 1
    executable = [str(build/"build/aspect-release")]
    if name == "serial" or name.startswith("plain"):
        with (case/"validate.log").open("w") as log:
            subprocess.run(executable+["--validate", "stationary.prm"], cwd=benchmark, stdout=log,
                           stderr=subprocess.STDOUT, check=True)
    if name not in failures and not name.startswith("plain"):
        prm = prm.replace(str(lib.name), f'{lib.name}, {build}/audit/libcut_audit.release.so')
        prm = prm.replace("fault RSF, shear band loading", "fault RSF, shear band loading, cut audit")
    if name == "serial":
        fixture = here.parent/"normal-cut-signed-work/frozen.txt.gz"
        (case/"frozen.txt").write_bytes(gzip.decompress(fixture.read_bytes()))
    if name in restart:
        saved = root/restart[name]/out/"restart/01"
        shutil.copytree(saved, case/out/"restart/01")
        prm += "\nset Resume computation = true\nsubsection Checkpointing\n set Resume checkpoint = 1\nend\n"
    if name == "fixed":
        endpoints = ", ".join((here/"data/fixed.txt").read_text().split())
        prm = prm.replace("fault RSF, shear band loading", "shear band loading")
        prm = prm.replace("increase in time step = 35", "increase in time step = 1000")
        prm += f"\nsubsection Stationary shear band\n set Comparison endpoints = {endpoints}\nend\n"
    if name == "clean":
        dt = re.search(r"retry_dt=(\S+)", (root/"serial/log").read_text())[1]
        prm += f"\nsubsection Stationary shear band\n set First hold duration = {dt}\nend\n"
    if name in ("changed", "incompatible"):
        prm = prm.replace("Direct effect = 0.0137", "Direct effect = 0.014")
    if name == "horizontal":
        prm = prm.replace("Angle = 30", "Angle = 0")
    if name in ("krylov", "plain-two"):
        prm = prm.replace("linear solver = direct", "linear solver = distributed Krylov")
    if name == "export":
        prm = prm.replace("List of postprocessors =", "List of postprocessors = phase field fault history")
    if name == "boundary":
        prm = prm.replace("Half width = 0.0625", "Half width = 0.4")
    if name == "moving":
        prm = prm.replace("set Function expression = 0;0\n", "set Function expression = 0.1;0\n")
        assert "set Function expression = 0.1;0\n" in prm
    if name == "relax":
        prm = prm.replace("set Cohesion", "set Viscosity = 1e15\n  set Cohesion")
    if name == "growth":
        prm = prm.replace("Fix cohesive phase = true", "Fix cohesive phase = false")
    if name == "amr":
        prm = prm.replace("between mesh refinement = 0", "between mesh refinement = 1")
    (case/"stationary.prm").write_text(prm)
    command = [sys.executable, str(here/"run.py"), "--measure", *executable, "stationary.prm"]
    if ranks > 1:
        command = ["mpirun", "--bind-to", "none", "-np", str(ranks), *command]
    t0 = time.monotonic()
    with (case/"log").open("w") as log:
        code = subprocess.run(command, cwd=case, stdout=log, stderr=subprocess.STDOUT, timeout=360).returncode
    elapsed = time.monotonic()-t0
    (case/"elapsed").write_text(f"{elapsed}\n")
    log = (case/"log").read_text()
    if (code and name not in failures) or (name in failures and (not code or failures[name] not in log)):
        raise RuntimeError(name+"\n"+log[-2200:])
    print(name, ranks, code, round(elapsed, 2), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--measure":
        start = time.monotonic()
        status = subprocess.run(sys.argv[2:]).returncode
        usage = resource.getrusage(resource.RUSAGE_CHILDREN)
        rank = os.environ.get("OMPI_COMM_WORLD_RANK", "0")
        Path("cost-"+rank).write_text(f"{time.monotonic()-start} {usage.ru_utime} {usage.ru_stime} {usage.ru_maxrss}\n")
        sys.exit(status)
    parser = argparse.ArgumentParser()
    parser.add_argument("build", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("cases", nargs="*")
    args = parser.parse_args()
    for variable in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "DEAL_II_NUM_THREADS"]:
        os.environ[variable] = "1"
    for job in args.cases or jobs:
        run(args.build.resolve(), args.output.resolve(), job)
