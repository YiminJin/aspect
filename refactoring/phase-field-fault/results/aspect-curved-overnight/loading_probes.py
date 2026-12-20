"""Dense non-publishing checks of loading clocks and identical-parent local discrepancies."""
from copy import copy
import sys
from time import perf_counter
import numpy as np

from fe_stream import (ActivationPlane, Meter, Observer, Unpredicted, base,
                       knots, load_ramp, observe, peak, read, restore, root, validate, work, write)
from signals import block, mismatch


def prefix(o):
    """The r8 path had no subdivisions before the end of interval 23."""
    load_ramp(o, "prefix", np.ones(23, int))


def windows(a, b):
    rows = read(root/f"{a}-{b}_samples.csv.gz")
    # Cover both sides of each historical group and the largest new maxima.
    selected = set(range(48, 51)) | set(range(75, 81)) | set(range(84, 89))
    for name in ("speed", "mixed", "force", "theta", "damage", "reaction"):
        for r in sorted(rows, key=lambda r:abs(float(r[name])), reverse=True)[:2]:
            selected.add(int(r["knot"]))
    # Quiet and switch controls.
    return sorted(selected | {7, 23, 30, 31, 32, 33, 42, 56, 68, 93, 100})


def monitor(o, coarse, fine, indices, label, stride):
    """Follow one original interval twice and sample an additional fine endpoint at g.

    The fine history has its own incoming state. For the embedded test the
    two half pairs always start from the coarse endpoint. No g is recycled as n.
    """
    obs = Observer(o)
    solver = Unpredicted(o)
    meter = Meter(solver)
    tight = copy(o)
    tight.tol = o.tol*.1
    strict = Unpredicted(tight)
    metrics, evidence = [], []
    for index in indices:
        a = block(coarse, index, True)
        b = block(fine, index, True)

        def state(name):
            return restore(base/name/f"k{index-1:03}.npz", o)[0][1]

        def trial(start, end, before, kind, solver=solver):
            pair = solver.trial(start, end, [])
            validate(o, start, pair)
            tick = perf_counter()
            results = []
            for m, x, _, f, mask, R in observe(obs, start, pair, before):
                m.update(knot=index, kind=kind)
                results.append((pair[m["stage"]], x[:, 98:162], m, R, mask))
                evidence.append(m)
            meter.audit += perf_counter()-tick
            return results, f

        def compare(kind, x, y, more=None):
            s, v, r, R, mask = x
            u, w, q, S, other = y
            assert abs(s.time-u.time) <= 4*np.spacing(s.time)
            mx = np.unpackbits(mask[0] ^ other[0]).astype(bool)
            union = np.maximum(abs(R), abs(S))
            result = dict(knot=index, time=s.time, kind=kind, R=peak(R-S), damage=peak(s.d-u.d),
                          min_active=r["held_min"], changes=mx.sum(), negative=np.unpackbits(mask[1]^other[1]).sum(),
                          switch_R=peak(union[mx]) if mx.any() else 0.,
                          support=np.sum((u.theta > 0) != (s.theta > 0)), **mismatch(v, w))
            if more is not None:
                result.update({key:r[key]-q[key]-more[key] for key in work})
            metrics.append(result)

        ca, fb = state(coarse), state(fine)
        fields, reference = obs.fields(ca), obs.fields(fb)
        j = 0
        # Probe g at each selected pair and at the terminal fine clock if off grid.
        for i in range(0, len(a.t), 2):
            g, end = a.t[i:i+2]
            pair, current = trial(ca, end, fields, "coarse")
            for k in (0, 1):
                assert np.array_equal(pair[k][1], a.x[i+k])
            if i//2 % stride == 0 or i+2 == len(a.t):
                middle = ca.time+(end-ca.time)/2
                half, f = trial(ca, middle, fields, "half")
                last, _ = trial(half[1][0], end, f, "second")
                compare("embedded", pair[1], last[1], half[1][2])
                if index in (30, 31, 32, 33):
                    control, _ = trial(ca, end, fields, "tight", strict)
                    for k in (0, 1):
                        compare("tight", pair[k], control[k])
                for point in pair:
                    t = point[0].time
                    while j+1 < len(b.t) and b.t[j+1] < t-4*np.spacing(t):
                        ref, reference = trial(fb, b.t[j+1], reference, "independent")
                        assert np.array_equal(ref[1][1], b.x[j+1])
                        fb = ref[1][0]
                        j += 2
                    assert fb.time < t
                    value, _ = trial(fb, t, reference, "endpoint")
                    compare("internal" if t == g else "end", point, value[1])
            fields, ca = current, pair[1][0]
        print(label, index, solver.pairs, strict.pairs, round(meter.cost()["elapsed"], 2), flush=True)
        write(root/f"{label}_checks{index:03}.csv.gz", evidence)
        write(root/f"{label}_differences{index:03}.csv.gz", metrics)
        costs = meter.cost()
        costs.update(tight_attempts=strict.pairs, tight_factors=strict.corrections, knot=index)
        write(root/f"{label}_cost{index:03}.csv", [costs])
        metrics.clear()
        evidence.clear()


if __name__ == "__main__":
    plane = ActivationPlane()
    if sys.argv[1] == "prefix":
        prefix(plane)
    else:
        a, b, label, stride = sys.argv[1:]
        monitor(plane, a, b, windows(a, b), label, int(stride))
