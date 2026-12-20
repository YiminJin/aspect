"""Reduce checked stages to audit maxima, decisions and native-sample extremes."""
import sys
import numpy as np

from fe_stream import (base, edge, read, root, tips,
                       wide, work, write)
from signals import all_keys
from activation_trace import trace
from entry_limits import limits


def physical(name, rows):
    checks = [k for k in limits if k in rows[0]]
    result = dict(run=name, stages=len(rows))
    for k in (*checks, "excursion", "wall_probe", "bdf_U", "bdf_age", "symmetry", "paired"):
        result[k] = max(abs(r[k]) for r in rows if k in r)
    for k in ("min_C", "slope", "friction", "radiation", "minimum", "wall_margin"):
        result["minimum_"+k] = min(r[k] for r in rows)
    for k in checks:
        assert result[k] < limits[k]
    assert result["excursion"] <= .43 and result["minimum_slope"] > 0 and result["minimum_min_C"] > 0
    assert result["wall_probe"] < 1.e-9 and result["bdf_U"] < 1.e-15 and result["bdf_age"] < 1.e-13
    return result


def receipts(folder):
    rows = []
    for path in sorted(folder.glob("rows*.csv.gz")):
        for r in read(path):
            rows.append({k:wide(v) for k, v in r.items() if k not in ("run", "source", "kind") and v})
    return rows


def stages(name):
    a = trace(name)
    for i, r in enumerate(a.rows):
        yield dict(run=name, time=a.t[i], index=i, stage=i%2, dt=r["dt"], count=r["count"],
                   depth=r["depth"], peak=r["max_rate"], key=r["dominant"], ratio=r["ratio"],
                   old_rate=a.x[i, 6, 161], slip=a.x[i, 2, 161], age=a.x[i, 3, 161],
                   local=r["local"], signed=r["signed"], distance=r["distance"],
                   **{k:r[k] for k in (*work, "bulk", "fracture", "spring")},
                   **{k+str(t):r[k+str(t)] for t in tips+edge for k in ("inc", "r", "d")})


def extrema(name):
    a = trace(name)
    for j, key in enumerate(all_keys):
        for i in (0, 1):
            x = a.x[i::2, :, j]
            m, n = abs(x[:, 5]).argmax(), abs(x[:, 6]).argmax()
            yield dict(run=name, key=key, stage=i, rate=x[n, 6], rate_time=a.t[2*n+i],
                       force=x[m, 5], force_time=a.t[2*m+i], final=x[-1, 6], theta=x[-1, 3],
                       slip=x[-1, 2], travel=x[-1, 4])


def events(name):
    a = trace(name)
    for i, j in zip(*np.nonzero(a.x[1:, -1]*a.x[:-1, -1] < 0)):
        yield dict(run=name, key=all_keys[j], previous=a.t[i], time=a.t[i+1],
                   left=a.x[i, -1, j], right=a.x[i+1, -1, j], f0=a.x[i, 5, j], f1=a.x[i+1, 5, j])


def record(name):
    a = trace(name)
    summary = a.summary()
    result = physical(name, a.rows)
    done, = read(base/name/"done.csv")
    count = len(a.t)//2
    summary.update({k:wide(v) for k, v in done.items() if k not in ("run", "step", "time", "birth")})
    summary["retry"] = int(summary["attempts"])-count
    if (base/name/"event.csv").exists():
        formation, = read(base/name/"event.csv")
        summary.update(high=formation["high_time"], entry_margin=formation["low"],
                       error=formation["spread"], entry_width=formation["width"])
    signal = list(a.events())
    switches = []
    for r in a.changes:
        i = a.t.searchsorted(r["time"])
        switches.append(dict(r, index=i, start=a.t[i-1] if i else a.start))
    return summary, result, signal, switches


def paths(names, label):
    subsets = {k:[] for k in ("paths", "audits", "events", "switches", "stage", "extrema", "reversals")}
    for name in names:
        r, f, events_, switches = record(name)
        subsets["paths"].append(r)
        subsets["audits"].append(f)
        subsets["events"].extend(events_)
        subsets["switches"].extend(switches)
        subsets["stage"].extend(stages(name))
        subsets["extrema"].extend(extrema(name))
        subsets["reversals"].extend(events(name))
        print(name, r["steps"], int(r["attempts"]), float(events_[0]["low"]*1.e12),
              float(events_[0]["high"]*1.e12), r["others"], float(f["ratio"]), flush=True)
    for k, rows in subsets.items():
        if rows:
            write(root/f"{label}_{k}.csv.gz", rows)


if __name__ == "__main__":
    paths(sys.argv[2:], sys.argv[1])
