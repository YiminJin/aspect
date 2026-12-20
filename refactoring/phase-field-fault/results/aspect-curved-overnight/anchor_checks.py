"""Re-solve interior fine stages near maxima on a different local clock."""
import sys
from time import perf_counter
import numpy as np

from fe_stream import (ActivationPlane, Unpredicted, Meter, Observer, base, observe, read,
                       restore, root, validate, write)
from signals import block, mismatch


def windows(left, right):
    samples = read(root/f"{left}-{right}_samples.csv.gz")
    chosen = {49, 76, 77, 78, 84, 85, 86, 87}
    for key in ("force", "speed", "mixed", "theta", "damage", "reaction"):
        chosen.update(int(r["knot"]) for r in sorted(samples, key=lambda r:float(r[key]), reverse=True)[:2])
    chosen.update([32, 42, 67, 93, 100])
    for i in sorted(chosen):
        group = [r for r in samples if int(r["knot"]) == i]
        # Request g of the left scheme in the pair with maximum local usage.
        worst = max(group, key=lambda r:float(r["mixed"]))
        yield i, float(worst["time"])


def scan(o, left, right):
    solver, obs = Unpredicted(o), Observer(o)
    meter = Meter(solver)
    checks, results = [], []
    for i, t in windows(left, right):
        a, b = block(left, i, True), block(right, i, True)
        q = np.argmin(abs(a.t-t))//2
        # Use the independently evolved right path. Never change its accepted clocks.
        j = int(b.t[1::2].searchsorted(a.t[2*q]))
        anchor = j//32*32 if len(b.t) >= 512 else 0
        filename = f"anchor{i:03}_{anchor:04}.npz" if anchor else f"k{i-1:03}.npz"
        old = restore(base/right/filename, o)[0][1]
        f = obs.fields(old)

        def step(previous, fields, clock, kind):
            pair = solver.trial(previous, clock, [])
            validate(o, previous, pair)
            tick = perf_counter()
            for r, x, z, y, _, _ in observe(obs, previous, pair, fields):
                checks.append(dict(r, kind=kind, knot=i))
            meter.audit += perf_counter()-tick
            return pair[1], y, x[:, 98:162]

        cursor = anchor
        for k in range(2*q, min(2*q+4, len(a.t))):
            target = a.t[k]
            while cursor < len(b.t)//2 and b.t[2*cursor+1] < target-4*np.spacing(target):
                old, f, x = step(old, f, b.t[2*cursor+1], "restore")
                assert np.array_equal(x, b.x[2*cursor+1])
                cursor += 1
            if old.time >= target:
                raise ValueError((i, old.time, target))
            end, _, x = step(old, f, target, "endpoint")
            results.append(dict(run=left, other=right, knot=i, index=k, stage=k%2, time=target,
                                parent=old.time, anchor=anchor, **mismatch(a.x[k], x), **meter.cost()))
        print(left, right, i, meter.cost()["elapsed"], flush=True)
    write(root/f"{left}-{right}_anchor.csv", results)
    write(root/f"{left}-{right}_anchor_checks.csv.gz", checks)


if __name__ == "__main__":
    scan(ActivationPlane(), *sys.argv[1:])
