"""Read accepted and failed attempts, including the proposals from the previous acceptance."""
from collections import Counter
import csv
from pathlib import Path
import re

import numpy as np

from replay import STAGE

HERE = Path(__file__).resolve().parent


def write(name, rows):
    with (HERE / name).open("w") as f:
        out = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def attempts(path):
    rows = []
    prior = {}
    for block in re.split(r"(?=^\*\*\* Timestep \d+:)", path.read_text(), flags=re.M):
        heading = re.match(r"\*\*\* Timestep (\d+):.*?dt=(\S+)", block)
        if not heading:
            continue
        def match(pattern):
            m = re.search(pattern, block)
            return m[1] if m else ""
        policy = re.search(r"^Fault timestep at (\S+) s: (.+)$", block, re.M)
        fields = dict(re.findall(r"(\w+)=(\S+)", policy[2])) if policy else {}
        cause = "interrupted"
        if "Granite history accepted strip rates" in block:
            cause = "accepted"
        elif "Repeating the current time step" in block:
            if "Midpoint friction rejected strip" in block and "endpoint.residual > 0." in block:
                cause = "friction upper bound"
            elif "Fault slip/state budget exceeded" in block:
                cause = "completed " + fields["retry_reason"]
            else:
                cause = "global or other failure"
        solves = [float(v) for v in re.findall(r", solve ([0-9.e+-]+) s", block)]
        row = dict(step=int(heading[1]), outcome=cause, dt_s=float(fields.get("dt", heading[2])),
                   previous_raw_s=prior.get("raw_limit",""), previous_proposal_s=prior.get("proposal",""),
                   previous_limiter=prior.get("limiter",""), previous_selected_s=prior.get("selected",""),
                   raw_limit_s=fields.get("raw_limit",""), proposal_s=fields.get("proposal",""),
                   criterion=fields.get("criterion",""), limiting_strip=fields.get("id",""),
                   rejected_strip=match(r"Midpoint friction rejected strip (\d+)") or fields.get("retry_id",""),
                   max_slip_fraction=fields.get("slip_fraction",""), max_log_age=fields.get("abs_log_age",""),
                   linear_solves=len(solves), linear_solve_s=sum(solves),
                   transport_s=sum(map(float,re.findall(r"SSPRK3 substeps, wall time ([\d.e+-]+) s",block))),
                   checkpoint="Snapshot output/" in block, log=str(path.relative_to(STAGE.parents[1])))
        rows.append(row)
        if cause == "accepted":
            prior = dict(fields, limiter=match(r"Fault next dt=\S+ limiter=(\w+)"), selected=match(r"Fault next dt=(\S+)"))
    return rows


def report():
    logs = [STAGE / "stopped-2423/launcher.stdout", STAGE / "launcher.stdout",
            STAGE.parent / "stage2/launcher.stdout"]
    rows = [row for path in logs for row in attempts(path)]
    # The pending first trial in a new launch inherits the duration from the saved generation.
    prev = {}
    for row in rows:
        if not row["previous_raw_s"] and row["step"]-1 in prev:
            p = prev[row["step"]-1]
            row.update(previous_raw_s=p["raw_limit_s"],previous_proposal_s=p["proposal_s"],
                       previous_limiter="checkpoint",previous_selected_s=row["dt_s"])
        if row["outcome"]=="accepted":
            prev[row["step"]]=row
    last = max(int(p.stem.split("-")[-1]) for p in (STAGE.parent/"stage2/output").glob("granite-strips-*.csv"))
    write("production-attempts.csv",[r for r in rows if min(2363,last)-249<=r["step"]<=last])
    for end in (2363,last):
        sl=[r for r in rows if end-249<=r["step"]<=end]
        ac=[r for r in sl if r["outcome"]=="accepted"]
        rejs=[r for r in sl if r["outcome"] not in ("interrupted","accepted")]
        assert [r["step"] for r in ac] == list(range(end-249,end+1))
        print(end,Counter(r["outcome"] for r in sl),Counter((r["criterion"],r["limiting_strip"]) for r in ac))
        print("duration us",np.percentile([r["dt_s"]*1e6 for r in ac],[0,10,25,50,75,90,100]),
              "mean",np.mean([r["dt_s"]*1e6 for r in ac]))
        print("rejections",Counter((r["previous_limiter"],r["rejected_strip"]) for r in rejs),
              "fraction of previous raw limit",np.percentile([r["dt_s"]/float(r["previous_raw_s"]) for r in rejs],[0,50,100]))
        print("linear solve seconds A/R",sum(r["linear_solve_s"] for r in ac),sum(r["linear_solve_s"] for r in rejs),
              "rejected transport seconds",sum(r["transport_s"] for r in rejs))
        print("peak slip and log age",max(float(r["max_slip_fraction"]) for r in ac),
              max(float(r["max_log_age"]) for r in ac))


if __name__ == "__main__":
    report()
