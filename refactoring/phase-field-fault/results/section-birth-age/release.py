"""Check common prefixes, outgoing initial data, exact restore and private retries."""
from dataclasses import replace
import sys

import numpy as np

from experiment import case, loading, native, root
from control_paths import equal
from birth_observers import folder
from native import table, read, peak, save
from loading import advance, restore, same
from restart import chronology


def replay(spec, src, step):
    """Restart before release localization with the full remaining target list."""
    o = spec.plane()
    parent, pending, targets = restore(spec, src/f"step{step-1:04d}.npz")
    solver = loading.Bordered(o, spec.pressure_MPa)
    proposal = solver.trial(parent, targets[0], spec.shear(targets[0]), pending)
    low, high, row, probes = loading.bracket(solver, parent, proposal[1], proposal)
    event = table(src/"events.csv")[0]
    assert probes == int(event["probes"]) and row == int(event["row"])
    for trial, file in ((low, f"step{step:04d}"), (high, f"high{step}")):
        pair = read(src/(file+".npz"))
        assert all(same(x, y) for x, y in zip(pair, trial))
    old, release, queue = restore(spec, src/f"step{step:04d}.npz")
    assert queue == targets and release.sum() == 1
    resume = root/"restart"/spec.name
    # Rebuild the first outgoing step with the real queue, including its tail.
    trial = solver.trial(old, queue[0], spec.shear(queue[0]), release)
    resume.mkdir(parents=True)
    loading.snapshot(resume/"out.npz", spec, old, *trial[:2], np.zeros_like(release), queue[1:])
    equal(resume/"out.npz", src/f"step{step+1:04d}.npz")
    # Forced rejection is isolated from all measured paths.
    advance(spec, resume/"forced", o, old, release, queue[:1], split_first=True)
    again, retried, revised = restore(spec, resume/"forced/split0.npz")
    assert same(old, again) and np.array_equal(release, retried)
    assert revised == [old.time+.5*(queue[0]-old.time), queue[0]]
    advance(spec, resume/"resumed", o, again, retried, revised.copy())
    for filename in ("step0001.npz", "step0002.npz"):
        equal(resume/"forced"/filename, resume/"resumed"/filename)
    for wrong in (replace(spec, seed_age=.5), replace(spec, birth_age=1. if spec.birth_age != 1 else .1)):
        try:
            restore(wrong, resume/"forced/split0.npz")
        except ValueError:
            continue
        raise AssertionError("incompatible identity")
    return dict(case=spec.name, parent=old.time, next_target=queue[0], split=revised[0],
                column=int(np.flatnonzero(release)[0]), exact_halves=2, outgoing=1, refused=2)


def check(key):
    base = folder(case(key, 1))
    first = table(base/"events.csv")[0]
    j = int(first["step"])
    base_mid, base_end = read(base/f"step{j+1:04d}.npz")
    for age in (1, .1, 10):
        spec = case(key, age)
        src = folder(spec)
        assert first == table(src/"events.csv")[0]
        if age != 1:
            for n in range(1, j+1):
                equal(src/f"step{n:04d}.npz", base/f"step{n:04d}.npz", True)
            equal(src/f"high{j}.npz", base/f"high{j}.npz", True)
        old = read(src/f"step{j:04d}.npz")[1]
        mid, end = read(src/f"step{j+1:04d}.npz")
        existing = old.theta > 0
        new = ~existing & (mid.theta > 0)
        assert new.sum() == 8 and np.array_equal(mid.birth, base_mid.birth)
        # Recover outgoing input from each solved stage, without using its initializer.
        errors = []
        for state in (mid, end):
            h = state.time-old.time
            z = h*abs(mid.V)/loading.Dc
            source = h*np.divide(-np.expm1(-z), z, out=np.ones_like(z), where=z != 0)
            inferred = (state.theta-source)*np.exp(z)
            errors.append(peak(inferred[new]-age))
            assert errors[-1] < 1.e-13 and peak(inferred[existing]-old.theta[existing]) < 1.e-13
            assert not state.theta[~(new | existing)].any()
        record = dict(case=spec.name, steps=j, first=first["lo"], upper=first["hi"],
                      row=first["row"], column=first["column"], incoming_error=max(errors),
                      seed_dV=peak((mid.V-base_mid.V)[existing]),
                      seed_dtheta=peak((end.theta-base_end.theta)[existing]),
                      born_dtheta=peak((end.theta-base_end.theta)[new]))
        out = root/"checks"/spec.name
        out.mkdir(parents=True, exist_ok=True)
        save(out/"prefix.csv", [record])
        if (root/"work"/spec.name).exists():
            save(out/"queue.csv", [chronology(root, spec)])
        if key == "8":
            save(out/"restart.csv", [replay(spec, src, j)])
        print(spec.name, "common", j, "outgoing", max(errors), flush=True)


if __name__ == "__main__":
    for key in sys.argv[2:]:
        check(key)
