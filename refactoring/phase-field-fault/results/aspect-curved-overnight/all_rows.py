"""Independent full-field rechecks of distant reaction bounds for early streamed runs."""
import sys

import numpy as np

from fe_stream import (ActivationPlane, Coupled, Meter, Observer, base, observe, peak,
                       reaction_bins, root, validate, write)
from observe_time import parent
from activation_trace import region, trace
from signals import clocks


def confirm(o, name, both, supplement=False):
    """Re-solve pilot pairs or reconstruct the retained endpoint of a fine path."""
    a = trace(name)
    solver = Coupled(o)
    obs = Observer(o)
    meter = Meter(solver)
    path = root/"rows"/name
    path.mkdir(exist_ok=True, parents=True)
    results = []
    internal = set()
    if not both:
        for candidate in base.glob(name.split("_")[0]+"_*"):
            if (candidate/"done.csv").exists() and candidate.name != name:
                _, hits = clocks(trace(candidate.name).t, a.t)
                internal.update(hits[hits % 2 == 0]//2)
        if supplement:
            # During the fine-against-fine check the aligned path is
            # itself observed at clocks off the shifted grid.
            from intervals import matches
            if name.endswith("_a512"):
                other = trace(name.replace("_a512", "_q512"))
                internal.update(i//2 for i, *_ in matches(a, other))
                internal.update(i//2 for i in region(a))
    for k, part in enumerate(a.parts, 1):
        bins = np.empty((len(part.t), len(o.mass)), np.int16)
        bins.fill(-32768)
        if supplement:
            bins[:] = part.bins
        error = 0.
        for m in range(len(part.t)//2):
            step = 16*(k-1)+m
            if supplement and (step not in internal or (bins[2*m] > -32768).all()):
                continue
            if both or step in internal:
                original, grant = parent(o, name, step)
                s = original[1]
                f = obs.fields(s, step == 0)
                solver.incoming_stage = original[0]
                pair = solver.trial(s, part.t[2*m+1], grant)
                validate(o, s, pair)
                for r, x, z, f, mask, R in observe(obs, s, pair, f):
                    i = 2*m+r["stage"]
                    assert np.array_equal(x, part.x[i]) and np.array_equal(mask, part.signs[i])
                    bins[i] = reaction_bins(R)
                    error = max(error, peak(R[part.indices]-part.R[i]))
            else:
                pair, _ = parent(o, name, step+1)
                s = pair[1]
                i = 2*m+1
                assert s.time == part.t[i] and np.array_equal(part.d[i], s.d[part.indices])
                R = obs.fields(s)["phase"]/o.mass
                assert np.array_equal(np.packbits(R < 0), part.signs[i, 1])
                bins[i] = reaction_bins(R)
                error = max(error, peak(R[part.indices]-part.R[i]))
        assert error < 1.e-12
        np.savez_compressed(path/f"bins{k:03}", bins=bins)
        results.append(dict(run=name, block=k, error=error, both=int(both), **meter.cost()))
        if k%8 == 0:
            print(name, k, len(a.parts), error, results[-1]["elapsed"], flush=True)
    write(path/("cost_extra.csv" if supplement else "cost.csv"), results)


if __name__ == "__main__":
    plane = ActivationPlane()
    for arg in sys.argv[1:]:
        confirm(plane, arg.lstrip("+"), "_old" in arg, arg.startswith("+"))
