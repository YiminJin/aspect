"""Run the three-step granite replays consecutively on physical cores 0 and 1."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parents[4]
WORK = ROOT / os.environ.get("GRANITE_REPLAY_DIR", "build-granite-active-set")
STAGE = ROOT / "build-granite-pulse-front/stage1"
FIRST, LAST = 1943, 1946
PULSE = ROOT / "build-granite-pulse-front/stage2-from-2511"
WINDOWS = {
    "1943": (FIRST, STAGE/"output", STAGE/"stopped-1943/restart", "02"),
    "2567": (2567, PULSE/"output", PULSE/"output/restart", "03"),
}


def run(label, window, *, last=None, dest=None, executable=None, extra_env=None):
    first, parent, restart, generation = WINDOWS[window]
    last = first + 3 if last is None else last
    dest = dest or (WORK if window == "1943" else WORK/window) / label
    dest.mkdir(exist_ok=False,parents=True)
    out = dest / "output"
    metadata = dict(line.split(maxsplit=1) for line in (restart/generation/"metadata.txt").read_text().splitlines())
    assert int(metadata["timestep_number"]) == first+1
    shutil.copytree(restart / generation, out / "restart" / generation)
    (out / "restart/last_good_checkpoint.txt").write_text(str(int(generation)))
    shutil.copy2(parent / f"granite-strips-{first}.csv", out)
    for name in ("base.prm", "to100.prm"):
        shutil.copy2(STAGE / name, dest)
    prm = ROOT / "build-granite-pulse-front/stage2-from-2511/run.prm"
    (dest / "run.prm").write_text(prm.read_text() + f"""
subsection Termination criteria
  set Termination criteria = end step
  set End step = {last}
end
""")
    env = dict(os.environ, PATH="/opt/openmpi/5.0.6/bin:"+os.environ["PATH"],
               GRANITE_REPLAY_WARM=str(int(label.startswith("warm"))))
    env.update(extra_env or {})
    for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","DEAL_II_NUM_THREADS"):
        env[key] = "1"
    command = ["mpiexec","--bind-to","none","-n","2","bash","-c",
               'exec taskset -c "$OMPI_COMM_WORLD_LOCAL_RANK" "$@"',"rank",str(executable or WORK/"aspect-release"),"run.prm"]
    start = time.monotonic()
    with (dest/"solver.log").open("w") as log, (dest/"events.csv").open("w") as events:
        writer = csv.writer(events)
        writer.writerow(("wall_s","event"))
        with subprocess.Popen(command,env=env,cwd=dest,stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT,text=True) as proc:
            for line in proc.stdout:
                log.write(line)
                if line.startswith("*** Timestep") or any(key in line for key in (
                        "Granite history accepted","Repeating the current time step","Replay ",
                        "Snapshot output/","Termination requested")):
                    writer.writerow((time.monotonic()-start,line.strip()))
                    log.flush()
                    events.flush()
            code = proc.wait()
        writer.writerow((time.monotonic()-start,"process exit"))
    (dest/"timing.json").write_text(json.dumps(dict(exit_code=code,elapsed_s=time.monotonic()-start),indent=2)+"\n")
    if code:
        raise SystemExit(code)
    assert sorted(int(p.stem.split("-")[-1]) for p in out.glob("granite-strips-*.csv")) == list(range(first,last+1))
    print(label, round(time.monotonic()-start,2), "seconds",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels",nargs="+",choices=["cold","warm","cold-repeat","warm-repeat"])
    parser.add_argument("--parent", choices=WINDOWS, default="1943")
    args = parser.parse_args()
    for label in args.labels:
        run(label,args.parent)
