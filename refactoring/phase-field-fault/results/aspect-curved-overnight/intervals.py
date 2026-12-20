"""Sample and matched-span tests. Compare actual equilibria separately from fixed-field swaps."""
from functools import lru_cache
import sys

import numpy as np

from fe_stream import peak, root, tips, work, write
from signals import (all_keys, block, clocks, compare_rows, mismatch, new, peak_values)
from activation_trace import boxes, region, trace


@lru_cache(4)
def probes(name, tag="at"):
    path = root/tag/name
    result = {}
    for j in range(1, len(list(path.glob("rows*.csv.gz")))+1):
        a = block(path, j)
        for i in range(1, len(a.t), 2):
            result[a.t[i]] = (a, i)
    return result


def matches(a, b):
    i, j = clocks(a.t, b.t)
    actual = dict(zip(i, j))
    tested = probes(b.name)
    for m, t in enumerate(a.t):
        if m in actual:
            yield m, *b.sample(actual[m]), 0
        elif t in tested:
            yield m, *tested[t], 1


def hybrid(a, i, df):
    L, Q = a.z[i]
    assert not L[:, ~new].any() and not Q[:, ~new].any()
    change = ((L+Q*df)*df).sum(axis=1)
    f = peak(df[new])
    r = a.rows[i]
    return change, f*(r["linear"]+f*r["quadratic"])


def neighbors(a, i, b, j):
    """Include every untouched held row via an upper bound from the two log bins."""
    active = np.unpackbits(a.signs[i, 0]).astype(bool)
    other = np.unpackbits(b.signs[j, 0]).astype(bool)
    valid = np.ones(len(active), bool)
    valid[tips] = False
    held = valid & ~active & ~other
    intersection, p, q = np.intersect1d(a.indices, b.indices, return_indices=True)
    both = held[intersection]
    small = np.minimum(a.R[i, p], b.R[j, q])
    use = both & (small > 0)
    ratio = np.divide(abs(a.R[i, p]-b.R[j, q]), small, out=np.zeros_like(small), where=use)
    held[intersection] = False
    far = -1.
    if hasattr(a, "bins") and hasattr(b, "bins"):
        x, y = a.bins[i, held], b.bins[j, held]
        if min(x.min(), y.min()) > -240:
            # Round the two log2 endpoints outwards for a conservative certificate.
            far = np.exp2((abs(x-y).max()+1+1.e-12)/8)-1
    return dict(status=((active != other) & valid).sum(),
                near_other=(both & (small <= 2.4e-12)).sum(), neighbor=ratio.max(),
                neighbor_row=intersection[ratio.argmax()], remote=far, remote_rows=held.sum())


def held_effect(held, reaction, delta):
    return abs(delta/reaction) if held and reaction > 0 else 0.


def timing_rows(a, b, envelope, target_indices=None):
    """Return all physical probes, tip tests and separate same-span measurements."""
    samples, records = [], []
    previous = {}
    for i, v, j, probe in matches(a, b):
        if target_indices is not None and i not in target_indices:
            continue
        t = a.t[i]
        assert abs(t-v.t[j]) <= 4*np.spacing(t)
        u, k = a.sample(i)
        r, s = u.rows[k], v.rows[j]
        x, y = a.x[i], v.x[j]
        identity = dict(run=a.name, other=b.name, time=t, index=i, step=i//2+1, stage=i%2, probe=probe)
        support = np.count_nonzero((x[3] > 0) != (y[3] > 0))
        if probe:
            first = int(s["step"])*2
            total = (b.ledger[first-1] if first else 0.)+np.array([s[field] for field in work])
        else:
            total = v.ledger[j]
        info = dict(**identity, support=support, **dict(zip(work, a.ledger[i]-total)),
                    **neighbors(u, k, v, j), **mismatch(x, y, all_keys))
        info.update({z:value for z, value in compare_rows(u, v, k, j).items()
                     if z in ("reaction", "damage", "reaction_sign", "positive")})
        samples.append(info)
        previous[i] = s
        if support or i < a.first:
            continue
        df = x[5]-y[5]
        forward, bound = hybrid(u, k, df)
        reverse, other_bound = hybrid(v, j, -df)
        for h, row in enumerate(tips):
            stop = h%2 == 0
            left, right = (envelope["s0"], envelope["s1"]) if stop else (envelope["r0"], envelope["r1"])
            pre = i-1
            beginning = a.t[pre] if i else a.start
            observed = pre in previous or (i == 0 and a.start == b.start)
            key = f"d{row}"
            net = s[key]-(previous[pre][key] if pre >= 0 else b.origin_d[row]) if observed else np.nan
            growth = r[f"inc{row}"]
            R, S = r[f"r{row}"], s[f"r{row}"]
            move, other = bool(growth), bool(s[f"inc{row}"])
            both = not (move or other)
            invalid = (not move and R <= 0) or (not other and S <= 0)
            ratio = abs(R-S)/min(R, S) if both and min(R, S) > 0 else 0.
            f = held_effect(not move, R, forward[h])
            g = held_effect(not other, S, reverse[h])
            inside = left <= t <= right
            crosses = beginning < right and t >= left
            post = stop and beginning >= right
            measured = move != other or ratio >= .5 or invalid
            # Compare complete increments on crossing spans. Keep the independent
            # sample flags even when both paths grew over the requested span.
            miss = observed and net > 0 and not move
            spurious = observed and net <= 0 and move
            unresolved = crosses and (not observed or net < 0)
            wrong = unresolved or (crosses and (miss or spurious or invalid)) or (not crosses and measured)
            records.append(dict(**identity, row=row, start=beginning, left=left, right=right,
                                measured=int(observed), d=r[key], other_d=s[key], growth=growth, net=net,
                                gap=growth-net, missed=int(miss), spurious=int(spurious), unresolved=int(unresolved),
                                move=int(move), other_move=int(other), R=R, S=S, delta=R-S, ratio=ratio,
                                held=int(both), post=int(post), near=int((not move and abs(R) <= 2.4e-12)
                                                                       or (not other and abs(S) <= 2.4e-12)),
                                crosses=int(crosses), inside=int(inside), forward=forward[h], reverse=reverse[h],
                                fraction=f, back=g, remainder=max(bound, other_bound),
                                original=int(invalid or max(f, g) >= .5), coupled=int(measured and not inside),
                                interval=int(wrong)))
    return samples, records


def summary(a, b, samples, rows):
    common = dict(run=a.name, other=b.name)
    peaks = []
    for stage, x, y in zip(("g", "e", "both"), [*peak_values(a.x), abs(a.x).max(axis=0)],
                           [*peak_values(b.x), abs(b.x).max(axis=0)]):
        peaks.append(dict(**common, stage=stage, **mismatch(x, y, all_keys)))
    events = list(a.events())
    result = dict(**common, samples=len(samples), probes=sum(r["probe"] for r in samples),
                  omitted=len(a.t)-len(samples), support=sum(r["support"] for r in samples),
                  origin=abs(a.origin-b.origin), full=abs(a.established/b.established-1),
                  since=abs(a.since/b.since-1), matched=sum(r["measured"] for r in rows),
                  overlap=min(r["low"] for r in events), order=int(all(r["valid"] for r in events)),
                  remote_unknown=sum(r["remote"] < 0 for r in samples),
                  **{k:sum(r[k] for r in rows) for k in
                     ("original", "coupled", "interval", "missed", "spurious", "unresolved", "near", "crosses")})
    for k in ("status", "near_other", "opposite"):
        result[k] = sum(r[k] for r in samples)
    for k in ("force", "speed", "theta", "slip", "travel", "mixed", "tight", "slow", "new_V", "new_f",
              "remote", "neighbor", "reaction", "damage", *work):
        r = max(samples, key=lambda s:abs(s[k]))
        result[k] = r[k]
        if k+"_key" in r:
            result[k+"_key"] = r[k+"_key"]
            result[k+"_time"] = r["time"]
    for k in ("ratio", "fraction", "back", "remainder"):
        result[k] = max(r[k] for r in rows)
    result["post_ratio"] = max(r["ratio"] for r in rows if r["post"])
    for k in ("force", "speed", "mixed", "tight", "new_V", "new_f"):
        result["peak_"+k] = peaks[-1][k]
    return result, peaks


def compare(a, b, hull):
    samples, reactions = timing_rows(a, b, hull)
    if not reactions:
        raise ValueError((a.name, b.name, "no post-formation clock"))
    metrics, peaks = summary(a, b, samples, reactions)
    return metrics, peaks, samples, reactions


def save_results(source, refs, names, label):
    runs, peaks, samples, rows = [], [], [], []
    hull = boxes(refs)
    for name in names:
        for ref in refs:
            if name == ref:
                continue
            result, p, s, r = compare(trace(name), trace(ref), hull)
            runs.append(result)
            peaks.extend(p)
            samples.extend(s)
            rows.extend(r)
            print(*(result[k] for k in ("run", "other", "samples", "force", "speed", "original", "coupled",
                                         "interval", "missed", "status", "remote_unknown", "overlap")))
    for records, suffix in ((runs, "scores"), (peaks, "peaks"), (samples, "clocks"), (rows, "tips")):
        write(root/f"{source}_{label}_{suffix}.csv.gz", records)


if __name__ == "__main__":
    source, label, a, b, *names = sys.argv[1:]
    save_results(source, [source+"_"+a, source+"_"+b], [source+"_"+n for n in names], label)
