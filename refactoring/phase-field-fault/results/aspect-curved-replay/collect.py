"""Collect raw measurements and actual solve counts into a disposable export."""
import re
import shutil

import numpy as np

from states import runs, small, large
from cases import root, data, native, base, starts, write, read, wide, loading
from matched_stages import results

destination = root/"series"
text = destination/"control"


def combine(name, rows):
    write(destination/(name+".csv.gz"), rows)


def tables():
    text.mkdir(exist_ok=True)
    for name in ("geometry", "seed"):
        shutil.copyfile(root/(name+".csv"), destination/(name+".csv"))
    xy = np.loadtxt(root/"sections.txt")
    write(destination/"sections.csv",
          [dict(key=k, x_m=x, y_m=y, ds_m=ds) for k, (x,y,ds) in enumerate(xy)])
    for name in ("baseline", "control"):
        shutil.copyfile(root/"logs"/name, text/(name+".txt"))
    for name in ("slope", "tangent"):
        shutil.copyfile(native/"alias"/(name+".txt"), text/(name+".txt"))
    for name in ("fixed", "tangent"):
        shutil.copyfile(root/"fixed_one/stage"/(name+".txt"), text/("entry_"+name+".txt"))
    for name in ("retry", "birth32_retry", "confirmation"):
        shutil.copyfile(results/(name+".csv"), text/(name+".csv"))
    combine("imports", [r for path in sorted(starts.glob("*-checked.csv")) for r in read(path)])
    combine("prior", [dict(r, run=path.stem) for path in sorted(starts.glob("*.csv"))
                      if "-checked" not in path.name for r in read(path)])
    combine("formation", [r for name in large for r in read(results/(name+"_formation.csv"))])
    combine("groups", [dict(r, run=name) for name in ("active32","active64")
                       for r in read(base/name/"groups.csv")])
    for label in ("audit", "matched", "reference", "forecast", "declining", "warnings"):
        output = []
        for name in runs:
            path = results/f"{name}_{label}.csv.gz"
            if path.exists():
                for r in read(path):
                    if "forces" in r:
                        r["solves"] = r.pop("forces")
                    output.append(r)
        combine(label, output)


def measured():
    powers = "wall friction radiation".split()
    fields = ["step", "internal", "end", "pairs", "corrections", "solves", "bulk", "kkt"]
    fields += [label+"_"+kind for label in ("power_g", "power_e", "partial", "ledger") for kind in powers]
    fields += ["elastic", "spring", "surface"]
    costs, history, trials = [], [], []
    for path in sorted(native.iterdir()):
        name = path.name
        raw = (path/"run.log").read_text()
        assert "Private TR-BDF2 replay complete" in raw
        elapsed, cpu, memory = re.findall(r"Process 0 seconds ([\d.]+) cpu ([\d.]+) KiB (\d+)", raw)[-1]
        before = raw.split("Private TR-BDF2 replay complete")[0]
        residuals = [float(v) for v in re.findall(r"maximum true relative residual ([\d.e+-]+)", before)]
        solves = [int(v) for v in re.findall(r"Growing UMFPACK factorizations (\d+)", before)]
        for j,(end,g,e) in enumerate(re.findall(r"Stationary pair (\S+) virgin minima (\S+) (\S+)", before),1):
            trials.append(dict(run=name, index=j, end=end, minimum_g=g, minimum_e=e))
        steps = [dict(zip(fields, line.split(), strict=True))
                 for line in (path/"accepted.txt").read_text().splitlines()]
        final = steps[-1] if steps else dict(pairs=0, corrections=0, solves=0)
        assert sum(solves) == int(final["solves"]), (name, sum(solves), final)
        history.extend(dict(run=name, **step) for step in steps)
        costs.append(dict(solver="native", run=name, elapsed=elapsed, cpu=cpu, KiB=memory,
                          accepted=len(steps), attempts=final["pairs"], factors=sum(solves),
                          corrections=final["corrections"], true_residual=max(residuals, default=0)))
    for name in (*small, "active32", "active64"):
        record, = read(base/name/"done.csv")
        record.update(run=name, solver="python", accepted=len(list((base/name).glob("pair*.npz"))))
        costs.append(record)
    combine("ledger", history)
    combine("native_trials", trials)
    write(destination/"cost.csv", costs)


def provenance():
    # Bind the retained parent pairs (and their immediate predecessors)
    # to the previously committed accepted-trial records.
    entries = read(loading/"data/trials.csv.gz")
    stages = read(loading/"data/stages.csv.gz")
    mapping = (("alias","iAll",84), ("parent","iScreen",85), ("iAll","iAll",85),
               ("iDeep","iDeep",85), ("handoff","iAll",100))
    rows = []
    for key, name, knot in mapping:
        source = data/"inputs" if key == "handoff" else loading/"data/replay"
        with np.load(source/(key+".npz")) as z, np.load(data/"inputs"/(key+"-prior.npz")) as previous:
            time = float(z["etime"])
            def selected(r):
                return r["run"] == name and int(r["knot"]) == knot
            trial, = [r for r in entries if selected(r) and int(r["accepted"]) and float(r["end"]) == time]
            assert float(trial["start"]) == float(previous["etime"])
            for k, label in enumerate("me"):
                stage, = [r for r in stages if selected(r) and r["index"] == trial["index"]
                          and int(r["stage"]) == k]
                assert float(z[label+"time"]) == float(stage["time"])
                rate = max(abs(z[label+"V"]))
                assert abs(rate-wide(stage["max_rate"])) < 1.e-14
                rows.append(dict(input=key, run=name, knot=knot, index=trial["index"],
                                 prior=trial["parent"], start=trial["start"], stage=k,
                                 time=stage["time"], max_rate=rate))
    write(destination/"provenance.csv", rows)


if __name__ == "__main__":
    tables()
    measured()
    provenance()
