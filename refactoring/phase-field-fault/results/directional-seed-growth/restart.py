"""Restart from either side of the first discarded crossing, including pending release."""
from pathlib import Path
import sys
import numpy as np

from hold import read, same, save, minimum, bracket, columns, audit, reconstruct, table
from advance import advance, unpack, reload
from linear import Bordered


def resume(case, file, destination):
    o, pressure, load, _, _ = unpack(case)
    old, release, queue = reload(file)
    destination.mkdir(parents=True)
    assert queue and queue[0] > old.time
    advance(o, Bordered(o, pressure), load, destination, old, queue, release)


def repeat(root, out):
    """Restart inside the first entry and compare through the last accepted step."""
    folder = root/"work"/"3-0-6-82-64-6-4-0"
    step = int(table(folder/"events.csv")[0]["step"])
    destination = root/"resumed"
    resume(folder.name, out/f"step{step:04d}.npz", destination)
    stats, = table(destination/"cost.csv")
    reported, = table(folder/"cost.csv")
    assert int(stats["accepted"])+step == int(reported["accepted"])
    for i in range(1, int(stats["accepted"])+1):
        with np.load(folder/f"step{i+step:04d}.npz") as reference, \
                np.load(destination/f"step{i:04d}.npz") as trial:
            assert set(reference.files) == set(trial.files)
            for field in reference.files:
                assert np.array_equal(reference[field], trial[field]), (i, field)
    save(out/"resumed.csv", [dict(**stats, start=step, compared=int(stats["accepted"]))])


def compare(folder):
    o, pressure, load, _, _ = unpack(folder.name)
    j = int(table(folder/"events.csv")[0]["step"])
    file = lambda step: folder/f"step{step:04d}.npz"
    old, pending, queue = reload(file(j-1))
    assert not pending.any()
    solver = Bordered(o, pressure)
    shear = load*1.e6*min(1., queue[0]/8.e-6)
    proposal = solver.trial(old, queue[0], shear, pending)
    assert all(same(a, b) for a, b in zip(proposal, read(folder/"discarded.npz")))
    lo, hi, row, _ = bracket(solver, old, proposal[1], proposal)
    assert all(same(a, b) for a, b in zip(lo, read(file(j))))
    assert all(same(a, b) for a, b in zip(hi, read(folder/f"high{j}.npz")))
    parent, pending, clocks = reload(file(j))
    assert clocks == queue and pending.sum() == 1
    assert pending[np.unravel_index(row, o.shape)[1]]
    mid, end, rm, re = solver.trial(parent, clocks[0], shear, pending)
    assert same(parent, lo[1])
    assert all(same(a, b) for a, b in zip((mid, end), read(file(j+1))))
    with np.load(file(j+1)) as snap:
        assert np.array_equal(snap["bound_mid"], mid.d == parent.d)
        assert np.array_equal(snap["bound_end"], end.d == mid.d)
        assert not snap["next_release"].any()
    checks, energy, _ = audit(o, solver, parent, reconstruct(o, parent), mid, end)
    # A deliberately incomplete restart must fail the original inequality.
    _, frozen, _, restricted = solver.trial(parent, clocks[0], shear)
    _, wrong = minimum(o, frozen, restricted)
    assert wrong < -o.tol/o.scale and not columns(frozen.d, o)[pending].any()
    return dict(case=folder.name, step=j, discarded=queue[0], root=parent.time, row=row,
                inactive_margin=wrong, outgoing_ratio=max(r["ratio"] for r in checks),
                inventory=max(r["inventory"] for r in checks), identity=energy["identity"],
                stations=np.sum((mid.theta > 0) & (parent.theta == 0)))


if __name__ == "__main__":
    if sys.argv[1] == "--resume":
        resume(sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]))
    elif sys.argv[1] == "--repeat":
        repeat(*map(Path, sys.argv[2:]))
    else:
        root, out = map(Path, sys.argv[1:])
        folder = root/"work"/"3-0-6-82-64-6-4-0"
        save(out/"restart.csv", [compare(folder)])
        for file in (root/"original/incoming.npz", root/"original/failed.npz", folder/"discarded.npz",
                     folder/f"step{int(table(folder/'events.csv')[0]['step']):04d}.npz"):
            with np.load(file, allow_pickle=False) as data:
                np.savez_compressed(out/file.name, **data)
