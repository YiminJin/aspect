"""Run one private, timed two-rank checkpoint replay from the worktree root."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parents[4]
WORK = ROOT / "build-granite-event-timesteps"
PULSE = ROOT / "build-granite-pulse"
STAGE = ROOT / "build-granite-pulse-front/stage1"
CASES = {
    "interior": (607, 704, PULSE / "saves/00607", PULSE / "production",
                 ROOT / "build-6b/release/aspect-release"),
    "late": (1943, 1949, STAGE / "stopped-1943", STAGE, PULSE / "recorder/aspect-release"),
}


def clock(path):
    with path.open() as stream:
        return next(csv.DictReader(stream))["time_s"]


def launch(window, label, factor, slip):
    first, last, saved, source, exe = CASES[window]
    dest = WORK / window / label
    dest.mkdir(parents=True, exist_ok=False)
    output = dest / "output"
    archive = source / "output"
    restart = saved / "restart"
    gen = f"{int((restart / 'last_good_checkpoint.txt').read_text()):02d}"
    shutil.copytree(restart / gen, output / "restart" / gen)
    shutil.copy2(restart / "last_good_checkpoint.txt", output / "restart")
    meta = dict(line.split(maxsplit=1) for line in (restart / gen / "metadata.txt").read_text().splitlines())
    assert int(meta["timestep_number"]) == first + 1
    for name in ["base.prm", "to100.prm"]:
        shutil.copy2(source / name, dest)
    tag = f"granite-strips-{first:04d}.csv"
    shutil.copy2(archive / tag, output)
    stop = clock(archive / f"granite-strips-{last:04d}.csv")
    (dest / "run.prm").write_text(f"""include to100.prm
set End time = {stop}
subsection Time stepping
  subsection Fault RSF
    set Proposal safety factor = {factor}
    set Maximum slip fraction = {slip}
  end
end
""")
    env = dict(os.environ, PATH="/opt/openmpi/5.0.6/bin:" + os.environ["PATH"])
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "DEAL_II_NUM_THREADS"):
        env[key] = "1"
    # One Linux logical CPU per rank; CPUs 0 and 1 are different physical cores.
    command = ["mpiexec", "--bind-to", "none", "-n", "2", "bash", "-c",
               'exec taskset -c "$OMPI_COMM_WORLD_LOCAL_RANK" "$@"', "rank", str(exe), "run.prm"]
    start = time.monotonic()
    with (dest / "solver.log").open("w") as log, (dest / "events.csv").open("w") as events:
        writer = csv.writer(events)
        writer.writerow(("wall_s", "event"))
        with subprocess.Popen(command, env=env, cwd=dest, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True) as proc:
            for line in proc.stdout:
                log.write(line)
                if line.startswith("*** Timestep") or any(s in line for s in (
                        "*** Resuming", "Repeating the current time step", "Granite history accepted",
                        "Snapshot output/", "Termination requested")):
                    writer.writerow((time.monotonic() - start, line.strip()))
                    log.flush()
                    events.flush()
            rc = proc.wait()
    elapsed = time.monotonic() - start
    (dest / "timing.json").write_text(json.dumps(dict(elapsed_s=elapsed, exit_code=rc, window=window,
        factor=factor, slip=slip, inherited_clock_s=float(meta["time"]), end_s=float(stop)), indent=2)+"\n")
    if rc:
        raise SystemExit(rc)
    files = sorted(output.glob("granite-strips-*.csv"))
    if abs(float(clock(files[-1])) - float(stop)) > 1e-14:
        raise ValueError(f"Wrong terminal clock in {files[-1]}")
    print(dest, len(files)-1, "accepted steps,", round(elapsed, 2), "wall seconds", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("window", choices=CASES)
    p.add_argument("label", type=lambda s: s if re.fullmatch("[a-z0-9-]+", s) else p.error("Invalid label"))
    p.add_argument("factor", type=float, choices=(0.9, 1.0))
    p.add_argument("slip", type=float, choices=(0.1, 0.2))
    args = p.parse_args()
    launch(args.window, args.label, args.factor, args.slip)
