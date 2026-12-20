"""Independent reference placements and loading histories at physical time."""
import sys

import numpy as np

from activation_trace import boxes, trace
from fe_stream import ActivationPlane, base, data, read, root, tips, work, write
from intervals import compare, probes
from observe_time import solve_clocks
from signals import all_keys, clocks, mismatch


def hulls(source):
    if source in ("pending", "r8"):
        for r in read(data/"boxes.csv.gz"):
            if r["source"] == source:
                yield dict(source=source, n=int(r["run"].split("_a")[1]),
                           r0=r["release_start"], r1=r["release_end"], s0=r["stop_start"],
                           s1=r["stop_end"], low=r["overlap_low"], high=r["overlap_high"])
    for n, place in ((256, "v"), (512, "q")):
        names = [source+"_"+p+str(n) for p in ("a", place)]
        if not (base/names[0]/"done.csv").exists():
            continue
        h = boxes(names)
        left, right = [trace(name) for name in names]
        local = []
        for a in (left, right):
            i = a.t[1::2]
            take = np.flatnonzero((i > h["r0"]-2.e-12) & (i < h["s1"]+2.e-12))
            dt = np.diff(i)[take[0]-1:take[-1]+1]
            assert dt.min() > 0 and dt.max() <= (.25 if n == 512 else .5)*1.e-12+5*np.spacing(i[-1])
            local.append(i[take])
        matched, _ = clocks(*local)
        yield dict(source=source, n=n, first=len(local[0]), other_count=len(local[1]), common=len(matched),
                   dt=max(np.diff(arr).max() for arr in local), **h)


def tighter(name):
    """Repeat g and e on the same parent with one tenth the nonlinear tolerance."""
    a = trace(name)
    regular, repeat = probes(name), probes(name, "tight")
    for t, (p, i) in sorted(repeat.items()):
        pos = np.searchsorted(a.t, t)
        if pos < len(a.t) and a.t[pos] == t and pos%2:
            q, j = a.sample(pos)
        elif t in regular:
            q, j = regular[t]
        else:
            # The fine internal stage has a different parent duration.
            # Its observed endpoint is not a same-pair tolerance check.
            continue
        assert q.t[j-1] == p.t[i-1]
        for k in (1, 0):
            r, s = p.rows[i-k], q.rows[j-k]
            yield dict(run=name, time=r["time"], stage=r["stage"], parent=r["parent"],
                       ratio=r["ratio"], base_ratio=s["ratio"],
                       changes=np.unpackbits(p.signs[i-k, 0] ^ q.signs[j-k, 0]).sum(),
                       phase=max(abs(r[f"d{l}"]-s[f"d{l}"]) for l in tips),
                       reaction=max(abs(r[f"r{l}"]-s[f"r{l}"]) for l in tips),
                       increment=max(abs(r[f"inc{l}"]-s[f"inc{l}"]) for l in tips),
                       **mismatch(p.x[i-k], q.x[j-k], all_keys))


def pair_list(source):
    yield source+"_a512", source+"_q512"
    if source == "i512":
        for n in ("i128", "i256"):
            yield n+"_64a_c4", source+"_64a_c4"
        for p in ("a512", "q512", "a256", "v256", "128a_c4", "64x_c4", "old64a"):
            yield "i256_"+p, source+"_"+p


def report(source, left, right):
    h = boxes([source+"_a512", source+"_q512"])
    a, b = trace(left), trace(right)
    stats, peaks, samples, rows = compare(a, b, h)
    x, y = a.summary(), b.summary()
    p, q = next(a.events()), next(b.events())
    stats.update(delta_origin=a.origin-b.origin, delta_release=p["r1"]-q["r1"],
                 delta_stop=p["s1"]-q["s1"], delay_release=p["release_delay"]-q["release_delay"],
                 delay_stop=p["stop_delay"]-q["stop_delay"], delta_full=a.established-b.established,
                 delta_since=a.since-b.since, **{"delta_"+k:x[k]-y[k] for k in
                 ("max_rate", "ceiling", "distance", "local", "signed", "max_gap", "width", *work)})
    return [stats], peaks, samples, rows


def observations(o, source):
    # Compare the actual fine placements in their own right, then use the
    # second incoming history to observe the frozen controller on the first.
    for left, right in pair_list(source):
        if left == source+"_a512" or right.endswith(("a512", "q512", "64a_c4")):
            prefix = "+" if right.endswith("64a_c4") else ""
            solve_clocks(o, right, [prefix+left])


def collect(source):
    write(root/f"{source}_boxes.csv", list(hulls(source)))
    write(root/f"{source}_tighter.csv.gz", [r for p in ("a", "q") for r in tighter(source+"_"+p+"512")])
    records = list(zip(*(report(source, *pair) for pair in pair_list(source))))
    for items, label in zip(records, ("scores", "peaks", "clocks", "tips")):
        write(root/f"{source}_across_{label}.csv.gz", [r for entries in items for r in entries])


if __name__ == "__main__":
    mode, *sources = sys.argv[1:]
    if mode == "observe":
        model = ActivationPlane()
        for s in sources:
            observations(model, s)
    elif mode == "collect":
        for s in sources:
            collect(s)
    else:
        raise ValueError(mode)
