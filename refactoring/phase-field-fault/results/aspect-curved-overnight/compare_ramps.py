"""Shared-clock loading histories with per-key extrema and full sign scans."""
import sys

import numpy as np

from fe_stream import data, established, fields, peak, read, root, work, write
from signals import (block, ceiling, clocks, compare_rows, mismatch, peak_values, phase_changes)


def old_screen():
    sample = [r for r in read(data/"ramp.csv.gz") if (r["run"], r["other"]) == ("r4", "r8")]
    original = [r for r in sample if int(r["stage"]) and float(r["common"])]
    assert len(original) == 100 and len(sample) == 331
    assert sum(float(r["f"]) > 822 for r in original) == 1
    large = [r for r in sample if float(r["f"]) > 822]
    assert len(large) == 10
    worst = max(large, key=lambda r: float(r["f"]))
    assert int(worst["f_key"]) == 1156 and abs(float(worst["f"])-4818.76) < .01
    assert abs(float(original[-1]["f"])-153.22) < .01
    return large


def compare(name, other, stop=100):
    A = B = None
    maxima, summary = [], []
    for k in range(1, stop+1):
        a = block(name, k, True, A)
        b = block(other, k, True, B)
        p, q = clocks(a.t, b.t)
        assert p[-1] == len(a.t)-1 and q[-1] == len(b.t)-1
        A, B = a.ledger[-1], b.ledger[-1]
        for i, j in zip(p, q):
            result = dict(run=name, other=other, time=a.t[i], knot=k, stage=i%2, peer_stage=j%2,
                          dt=a.rows[i]["dt"], dt2=b.rows[j]["dt"], common=int(i == len(a.t)-1),
                          **mismatch(a.x[i], b.x[j]), **compare_rows(a, b, i, j),
                          **dict(zip(work, a.ledger[i]-b.ledger[j])))
            summary.append(result)
        for which, vals in enumerate((a, b)):
            if k == 1:
                maxima.append(peak_values(vals.x))
            else:
                maxima[which] = np.maximum(maxima[which], peak_values(vals.x))
    for a, b in zip([*maxima[0], maxima[0].max(axis=0)], [*maxima[1], maxima[1].max(axis=0)]):
        assert np.isfinite([a, b]).all()
    peaks = [dict(run=name, other=other, stage=label, **mismatch(x, y))
             for label, x, y in zip(("g", "e", "both"), [*maxima[0], maxima[0].max(axis=0)],
                                    [*maxima[1], maxima[1].max(axis=0)])]
    return summary, peaks


def collect(name):
    changes, costs, signal = [], [], []
    start = None
    previous = np.zeros(972, np.uint8)
    last = np.zeros(64)
    maxima = {}
    for k in range(1, 101):
        a = block(name, k, True, start)
        start = a.ledger[-1]
        changes.extend(phase_changes(k, previous, a, name))
        previous = a.signs[-1, 0]
        costs.append(dict(a.rows[-1], run=name))
        for stage in (0, 1):
            for j, key in enumerate(established):
                v = a.x[stage::2, :, j]
                h = maxima.setdefault((stage, key), dict(run=name, stage=stage, key=key))
                for z, field in ((5, "force"), (6, "rate")):
                    at = abs(v[:, z]).argmax()
                    if abs(v[at, z]) > abs(h.get(field, -0.)):
                        h[field] = v[at, z]
                        h["t_"+field] = a.t[2*at+stage]
                h.update(final=v[-1, -1], age=v[-1, 3], travel=v[-1, 4], slip=v[-1, 2])
        reversal = np.sum(a.x[:, -1]*np.r_[last[None, :], a.x[:-1, -1]] < 0)
        last = a.x[-1, -1]
        dv = np.diff(a.x[:, -1], axis=0)
        ages = np.diff(a.x[:, 3], axis=0)
        signal.append(dict(run=name, knot=k, time=a.t[-1], parts=len(a.t)//2,
                           reversal=reversal, dv=peak(dv), dtheta=peak(ages),
                           peak=peak(a.x[:, -1]), ceiling=ceiling(peak(a.x[:, -1])),
                           minimum=np.min(np.abs(a.x[:, -1])), spread=peak(last)-abs(last[31]),
                           rate=peak(last), key=established[abs(last).argmax()],
                           slip=a.x[-1, 2, -1], age=a.x[-1, 3, -1],
                           **dict(zip(work, a.ledger[-1]))))
    return costs, changes, signal, list(maxima.values())


def digest(sample, peaks):
    out = []
    for scope, records in (("all", sample), ("knots", [r for r in sample if r["common"]]),
                           ("prefix", [r for r in sample if r["knot"] <= 23]),
                           ("handoff", sample[-1:]), ("peak", peaks[-1:])):
        if not records:
            continue
        row = dict(run=sample[0]["run"], other=sample[0]["other"], scope=scope, n=len(records))
        for k in (*fields, "mixed", "tight", "slow", "damage", "reaction", "ratio", *work):
            if k not in records[0]:
                continue
            r = max(records, key=lambda x:abs(x[k]))
            row[k] = r[k]
            if k+"_key" in r:
                row[k+"_key"] = r[k+"_key"]
                row[k+"_time"] = r.get("time", "")
                row[k+"_scale"] = r.get(k+"_scale", "")
        row.update(force_excess=sum(r["force"] > 822 for r in records),
                   mismatches=sum(r.get("status", 0) for r in records),
                   different_sign=sum(r["opposite"] for r in records))
        out.append(row)
    return out


if __name__ == "__main__":
    write(root/"old_peaks.csv", old_screen())
    for arg in sys.argv[1:]:
        if ":" not in arg:
            for suffix, rows in zip(("cost", "changes", "signals", "peaks"), collect(arg)):
                write(root/f"{arg}_{suffix}.csv.gz", rows)
            continue
        a, b, *parts = arg.split(":")
        sample, extreme = compare(a, b, int(parts[0]) if parts else 100)
        label = a+"-"+b+("-partial" if parts else "")
        sums = digest(sample, extreme)
        for suffix, rows in (("samples", sample), ("extrema", extreme), ("digest", sums)):
            write(root/f"{label}_{suffix}.csv.gz", rows)
        for r in sums:
            print(label, r["scope"], r["n"], *(float(r[k]) for k in ("force", "speed", "mixed", "tight")),
                  r["mismatches"], flush=True)
