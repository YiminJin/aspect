"""Clock diagnostics from immutable pre-grant states, separate from free runs."""
import argparse
from pathlib import Path
import re

import numpy as np

from integrate import configuration, full_plane, loading, prior, recover, wide
from propagate import minimum


def bisection(solver, parent, target, step, source):
    """Use binary64 bisection, independent of either interpolating search."""
    spec, o = solver.spec, solver.o
    left, right = float(parent.time), float(target)
    levels = iter((1.25e-13, 1.e-15, 1.e-17, 1.e-19, 0.))
    ceiling = next(levels)
    calls = 0

    def probe(t):
        nonlocal calls
        calls += 1
        _, end, _, re = solver.trial(parent, t, spec.shear(t))
        row = minimum(o, end, re)
        reconstructed = minimum(o, end, recover(solver, end)["phase"])
        return row.min(), np.flatnonzero(row <= row.min()+1.e-12), reconstructed.min()

    upper = probe(right)
    assert upper[0] < 0
    while True:
        trial = left+.5*(right-left)
        assert left < trial < right
        witness = probe(trial)
        if witness[0] >= 0:
            left, lower = trial, witness
        else:
            right, upper = trial, witness
        adjacent = np.nextafter(left, right) == right
        if (right-left <= ceiling or adjacent) and left > parent.time:
            repeated = probe(left), probe(right)
            tied = np.intersect1d(lower[1], upper[1])
            assert np.array_equal(tied, np.intersect1d(repeated[0][1], repeated[1][1]))
            assert lower[0] >= 0 > upper[0] and len(tied)
            assert repeated[0][0] >= 0 > repeated[1][0]
            # The coarse precision experiments need not be admissible grants.
            eligible = lower[0] < 2.e-9 and (right-left)/(target-parent.time) < 2.e-6
            yield dict(step=step, source=source, ceiling=ceiling, parent=parent.time, target=target,
                       low=left, high=right, width=right-left, adjacent=int(adjacent), calls=calls,
                       admissible=int(eligible), rows=" ".join(map(str, tied)),
                       a=lower[0], b=upper[0], recovered_a=lower[2], recovered_b=upper[2],
                       repeat_a=repeated[0][0]-lower[0], repeat_b=repeated[1][0]-upper[0])
            if adjacent:
                assert eligible
                break
            ceiling = next(levels)


def native_log(log, step):
    """Separate the final search pair from the new high issued on repeat."""
    pattern = re.compile(r"Stationary pair (\S+) virgin minima (\S+) (\S+)")
    blocks = re.split(r"^\*\*\* Timestep (\d+):", log.read_text(), flags=re.M)
    probes = [pattern.findall(s) for j, s in zip(blocks[1::2], blocks[2::2]) if int(j) == step]
    assert len(probes) == 2, (step, list(map(len, probes)))
    search, repeat = probes
    (low, _, a), (reissued, _, b) = repeat
    left = max(float(t) for t, _, r in search if wide(r) >= 0)
    right = min(float(t) for t, _, r in search if wide(r) < 0)
    assert left == float(low) and right > left
    assert 0 <= wide(a) < 2.e-9 and wide(b) < 0
    margin = next(wide(r) for t, _, r in search if float(t) == left)
    return dict(step=step, low=left, high=right, width=right-left, a=margin,
                b=next(wide(r) for t, _, r in search if float(t) == right),
                repeat=wide(a)-margin, reissued=reissued, reissued_b=b, calls=len(search)+len(repeat))


def refine(root, raw):
    spec = configuration("A")
    solver = full_plane(spec)
    rows = []
    for step in (351, 399):
        file = f"step{step-1:04d}"
        parent, release, queue = loading.restore(spec, root/"ref/A"/(file+".npz"))
        assert not release.any()
        native = prior.read(raw/"A"/(file+".bin"), solver.o)
        assert not len(native.pending) and queue[0] == list(spec.targets())[native.target]
        for source, state in (("independent", parent), ("ASPECT", native.end.state)):
            for record in bisection(solver, state, queue[0], step, source):
                rows.append(record)
                print(record, flush=True)
                prior.save(root/"checks/bisection.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("raw", type=Path)
    refine(**vars(parser.parse_args()))
