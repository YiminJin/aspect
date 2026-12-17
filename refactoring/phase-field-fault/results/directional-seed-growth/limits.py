"""Preserve the first inadmissible proposal and test it on the same branch."""
from pathlib import Path
import sys

import numpy as np

from advance import unpack, reload
from hold import read, same, table, save, reconstruct, peak, G, Dc
from linear import Bordered
from diagnose import exact_row
from observe import axes
from coupled import b


def check(folder, out):
    o, N, load, _, _ = unpack(folder.name)
    solver = Bordered(o, N)
    last = sorted(folder.glob("step*.npz"))[-1]
    old, release, clocks = reload(last)
    initial, permitted, schedule = reload(folder/"failed_parent.npz")
    assert same(old, initial) and np.array_equal(release, permitted)
    # The first target can be subdivided after writing the accepted state.
    assert schedule[-len(clocks):] == clocks
    mid, end = read(folder/"failed.npz")
    replay = solver.trial(initial, schedule[0], load*1.e6, permitted)
    assert same(mid, replay[0]) and same(end, replay[1])
    assert old.time < mid.time < end.time == schedule[0]
    for file, label in ((last, "parent"), (folder/"failed.npz", "rejected")):
        with np.load(file, allow_pickle=False) as snapshot:
            np.savez_compressed(out/(folder.name+"_"+label), **snapshot)
    for state, status in ((old, "accepted"), (mid, "trial_mid"), (end, "trial_end")):
        fields = reconstruct(o, state)
        wall = np.argmin(np.where(o.allowed, np.inf, fields["phase"]))
        margin = fields["phase"][wall]/o.scale
        weak = max(o.integral(fields["H"]))*solver.N*b/(G*Dc)
        if status == "accepted":
            assert margin > 0 and weak < 1
        if status == "trial_end":
            assert margin <= 0 or weak >= 1
        i, j, a, k = np.unravel_index(wall, o.shape)
        yield dict(case=folder.name, status=status, us=state.time*1.e6, wall=wall,
                   i=i, j=j, a=a, b=k, margin=margin, direct=fields["phase"][wall],
                   independent=exact_row(o, state, wall)["exact"], weak=weak,
                   peak=max(state.d), coreU=state.slip[0], **axes(o, state.d))


def retry_checks(folder, out):
    """Replay the age guard and verify a split from the unchanged parent."""
    o, N, S, _, _ = unpack(folder.name)
    solver = Bordered(o, N)
    rows = table(folder/"retries.csv")
    for i, row in enumerate(rows):
        if row["cause"] != "age increment":
            yield dict(case=folder.name, **row, rejected="", accepted="")
            continue
        file = folder/f"before_retry{i}.npz"
        proposed = folder/f"retry{i}.npz"
        old, release, queue = reload(file)
        mid, end = read(proposed)
        ratio = peak(mid.V)*(end.time-old.time)/(2*Dc)
        assert ratio > .43 and queue[0] == end.time
        j = int(row["step"])
        next_step = folder/f"step{j:04d}.npz"
        if next_step.exists():
            m, e = read(next_step)
            accepted = peak(m.V)*(e.time-old.time)/(2*Dc)
            assert accepted <= .43 and e.time < end.time
        else:
            assert (folder/"failed.npz").exists() and i == len(rows)-1
            accepted = ""
        if i in (0, 20, len(rows)-1):
            replay = solver.trial(old, queue[0], S*1.e6, release)
            assert same(mid, replay[0]) and same(end, replay[1])
            assert same(old, read(folder/f"step{j-1:04d}.npz")[1])
        if i == 20:
            for path in (file, proposed):
                with np.load(path, allow_pickle=False) as snapshot:
                    np.savez_compressed(out/path.name, **snapshot)
        yield dict(case=folder.name, **row, rejected=ratio, accepted=accepted)


if __name__ == "__main__":
    root, out = map(Path, sys.argv[1:])
    records = [row for file in sorted(root.glob("*/failed.npz")) for row in check(file.parent, out)]
    if records:
        save(out/"limits.csv", records)
    retries = [row for file in sorted(root.glob("*/retries.csv"))
               for row in retry_checks(file.parent, out)]
    if retries:
        save(out/"retries.csv", retries)
