"""Evaluate the accepted 100.10 ms endpoint and continue a still-advancing pulse.

Run from the worktree root after stage1 exits. The historical replay runs on
its own two ranks between production segments. No two MPI jobs overlap.
"""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np

from prepare import HERE, OLD, WORK, setup


def launch(stage):
    return subprocess.run(["bash",HERE/"launch.sh",WORK/stage]).returncode


def analyze(stage):
    directory=WORK/stage
    last=max(int(p.stem.split("-")[-1]) for p in (directory/"output").glob("granite-strips-*.csv"))
    dest=WORK/f"{stage}-report"
    dest.mkdir(exist_ok=True)
    with (dest/"measurement.log").open("w") as log:
        subprocess.run([sys.executable,HERE/"measure.py","--through",str(last),"--dest",dest],
                       stdout=log,check=True)
    subprocess.run([sys.executable,HERE/"plot.py",dest],check=True)
    return dest


def advancing(report):
    # Distinguish the active edge from a historical maximum or a fast tail.
    # Expose the transit times and next-station trend for human inspection.
    with (report/"arrivals.csv").open() as f: crossings=list(csv.DictReader(f))
    with (report/"trajectory.csv").open() as f: track=list(csv.DictReader(f))
    step=int(track[-1]["step"])
    out=WORK/"stage1/output"
    rate=[np.loadtxt(out/f"granite-strips-{s:04}.csv",skiprows=1,delimiter=",")[:,4] for s in (step-1,step)]
    results=[]
    for threshold,old in ((.001,32),(.01,29)):
        crossed=[c for c in crossings if float(c["threshold_m_s"])==threshold and c["step"]]
        edge=max(int(c["strip"]) for c in crossed)
        current=int(track[-1][f"rightmost_{int(threshold*1000)}mm_s"])
        recent={int(c["strip"]):float(c["interpolated_s"]) for c in crossed if c["interpolated_s"]}
        next_rising=edge+1<len(rate[-1]) and abs(rate[-1][edge+1])>abs(rate[0][edge+1])
        since=(float(track[-1]["mid_s"])-recent[edge])*1e6
        transit=(recent[edge]-recent[edge-1])*1e6
        # A just-arrived edge at strip 35 also qualifies: strip 36 is
        # initially unformed and cannot supply a precursor slip-rate trend.
        moving=(edge>old and edge==current and since<2*transit and (next_rising or edge>=35))
        results.append(dict(threshold_m_s=threshold,ever=edge,active=current,since_us=since,
                            last_transit_us=transit,next_rising=bool(next_rising),advancing=bool(moving)))
    (report/"edge-decision.json").write_text(json.dumps(results,indent=2)+"\n")
    return any(r["advancing"] for r in results) or int(track[-1]["formed36"])>0


def historical():
    d=WORK/"taper1"
    if not d.exists(): setup("taper1")
    if not (d/"launcher.exit").exists() and launch("taper1")!=0:
        raise RuntimeError("Historical taper-entry replay failed. Inspect taper1/launcher.stderr.")
    if (d/"launcher.exit").read_text().strip()!="0": raise RuntimeError("Historical replay did not exit cleanly")
    for s in range(1432,1438):
        name=f"granite-strips-{s}.csv"
        observed, saved=(np.loadtxt(f/name,skiprows=1,delimiter=",") for f in (d/"output", OLD/"production/output"))
        np.testing.assert_array_equal(observed[:,:4],saved[:,:4])
        np.testing.assert_allclose(observed[:,4:],saved[:,4:],rtol=1e-11,atol=1e-14)
        for rank in (0,1):
            name=f"granite-phase-{s}-r{rank}.csv"
            if (d/"output"/name).read_bytes()!=(OLD/"production/output"/name).read_bytes():
                raise ValueError(f"Historical phase differs for {name}")
    (d/"verified").write_text("Both rank phase files and all 48 strip histories checked for 1432–1437.\n")


def main():
    os.environ.update(OPENBLAS_NUM_THREADS="1",MPLCONFIGDIR="/tmp/granite-front-plot")
    first=WORK/"stage1"
    rc=int((first/"launcher.exit").read_text())
    try:
        historical()
    except (ValueError,RuntimeError,AssertionError) as e:
        # Preserve the independent production decision and its data.
        print(f"Taper replay needs review: {e}", file=sys.stderr,flush=True)
    report=analyze("stage1")
    if rc: raise SystemExit(rc)
    if advancing(report):
        setup("stage2")
        rc=launch("stage2")
        analyze("stage2")
        raise SystemExit(rc)
    print("Check stage1-report/edge-decision.json before extending.")


if __name__=="__main__":
    main()
