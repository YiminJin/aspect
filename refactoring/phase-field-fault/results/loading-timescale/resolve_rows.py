"""Diagnose a failed free row and verify the join of a retried or resumed history."""
from pathlib import Path
import shutil
import sys

import numpy as np

from loading import (Case, Bordered, advance, read, restore, reconstruct, peak,
                     same, save, audit)
from hold import table
from diagnose import exact_row
from variations import contributions


def failure(case, o, folder):
    old, release, queue = restore(case, folder/"failed_parent.npz")
    solver = Bordered(o, case.pressure_MPa)
    trial = solver.trial(old, queue[0], case.shear(queue[0]), release)
    mid, end = read(folder/"failed.npz")
    assert same(mid, trial[0]) and same(end, trial[1])
    records = []
    for state, previous, rows in ((mid, old, trial[2]), (end, mid, trial[3])):
        terms = reconstruct(o, state)
        independent = terms["phase"]
        violation = o.violation(state.d, previous.d, independent)
        if violation < o.tol:
            continue
        free = state.d > previous.d
        index = np.argmax(np.where(free, abs(independent), -independent))
        assert free[index] and abs(independent[index]) == violation
        assert o.violation(state.d, previous.d, rows) < o.tol
        # Compare two algebraically equivalent evaluations of local shear
        # with the same fields, traces and weights.
        tau = o.local(state.u, state.d, state.shear, state.f)[4]
        moment = exact_row(o, state, index)
        energy = contributions(o, state, index)
        records.append(dict(case=case.name, parent=old.time, target=queue[0], new=.5*(old.time+queue[0]),
                            trial=rows[index], tau_difference=peak(tau-terms["tau"]),
                            fd=energy["fd"]*o.scale, **moment))
    assert records
    try:
        audit(o, solver, old, reconstruct(o, old), mid, end)
    except AssertionError as exc:
        assert exc.args[0][0] == records[0]["time"]
    else:
        raise AssertionError("lost independent failure")
    return records


def assemble(original, suffix, dest):
    """Build a distinct read-only history for observers from two intact runs."""
    dest.mkdir(parents=True)
    total = {k: 0. for k in ("accepted", "entries", "retries", "stages", "corrections", "cpu", "wall")}
    events, retries, rows = [], [], []
    for part in (original, suffix):
        offset = int(total["accepted"])
        cost, = table(part/"cost.csv")
        for key in total:
            total[key] += float(cost[key])
        # The audit and counters are flushed together. A preempted process
        # can leave additional checkpoints, verified separately on replay.
        for j in range(1, int(cost["accepted"])+1):
            (dest/f"step{offset+j:04d}.npz").hardlink_to(part/f"step{j:04d}.npz")
        if (part/"events.csv").exists():
            for record in table(part/"events.csv")[:int(cost["entries"])]:
                j = int(record["step"])
                record["step"] = offset+j
                (dest/f"high{offset+j}.npz").hardlink_to(part/f"high{j}.npz")
                events.append(record)
        if (part/"retries.csv").exists():
            for record in table(part/"retries.csv")[:int(cost["retries"])]:
                record["step"] = offset+int(record["step"])
                retries.append(record)
        if part == original and (part/"independent.csv").exists():
            clock = table(part/"independent.csv")[0]
            retries.append(dict(step=int(cost["accepted"])+1, old=clock["parent"],
                                clock=clock["target"], pending=False, cause="original row audit"))
            total["retries"] += 1
        rows.extend(table(part/"audit.csv")[:2*int(cost["accepted"])])
    assert len(rows) == 2*total["accepted"]
    assert len(events) == total["entries"] and len(retries) == total["retries"]
    for name, records in (("audit", rows), ("events", events), ("retries", retries)):
        if records:
            save(dest/(name+".csv"), records)
    for name in ("failed.npz", "failed_parent.npz", "stop.csv"):
        if (suffix/name).exists():
            shutil.copyfile(suffix/name, dest/name)
    opposite = suffix/f"high{len(table(suffix/'audit.csv'))//2+1}.npz"
    if opposite.exists():
        shutil.copyfile(opposite, dest/f"high{int(total['accepted'])+1}.npz")
    save(dest/"cost.csv", [total])


def join_resume(root, case):
    """Check all repeated arrays after a process interruption, including the revised queues."""
    original = root/"work"/case.name
    suffix = root/"resumed"/case.name
    n = int(table(original/"cost.csv")[0]["accepted"])
    assert not (original/"stop.csv").exists()
    a, pending, todo = restore(case, original/f"step{n:04d}.npz")
    b, copied, queue = restore(case, suffix/"start.npz")
    assert same(a, b) and np.array_equal(pending, copied) and todo == queue
    for j, step in enumerate(sorted(original.glob("step*.npz"))[n:], 1):
        with np.load(step) as x, np.load(suffix/f"step{j:04d}.npz") as y:
            assert x.files == y.files and all(np.array_equal(x[k], y[k]) for k in x.files)
    last = read(sorted(suffix.glob("step*.npz"))[-1])[1]
    assert (suffix/"stop.csv").exists() or abs(last.time-case.T-case.hold_us*1.e-6) < 1.e-16
    assemble(original, suffix, root/"recovered"/case.name)


def retry(root, case):
    o = case.plane()
    original = root/"work"/case.name
    records = failure(case, o, original)
    save(original/"independent.csv", records)
    print(records, flush=True)
    parent, release, targets = restore(case, original/"failed_parent.npz")
    assert not release.any() and same(parent, read(sorted(original.glob("step*.npz"))[-1])[1])
    targets.insert(0, parent.time+.5*(targets[0]-parent.time))
    folder = root/"retry"/case.name
    advance(case, folder, o, parent, release, targets)
    assemble(original, folder, root/"recovered"/case.name)


if __name__ == "__main__":
    operation = join_resume if sys.argv[3:] == ["--join-resume"] else retry
    operation(Path(sys.argv[1]), Case.parse(sys.argv[2]))
