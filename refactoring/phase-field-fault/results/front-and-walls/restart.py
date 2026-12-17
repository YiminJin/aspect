"""Exact local replay of a release, its revised queue and an ordinary native suffix."""
from pathlib import Path
import sys

import numpy as np

from native import Case, restore, table, same, save, history
from loading import advance


def identical(a, b):
    with np.load(a) as x, np.load(b) as y:
        assert x.files == y.files
        for key in x:
            assert np.array_equal(x[key], y[key]), (a, b, key)
        return len(x.files)


def test(root):
    case = Case.parse("8-3-82-6-1-8-4")
    o = case.plane()
    source = history(root, case)
    work = root/"restart"
    first = table(source/"events.csv")[0]
    j = int(first["step"])
    old, release, queue = restore(case, source/f"step{j:04d}.npz")
    assert release.sum() == 1 and release[int(first["column"])]
    assert queue[0] == float(first["proposed"])
    advance(case, work/"split", o, old, release, queue[:1], split_first=True)
    state, pending, revised = restore(case, work/"split/split0.npz")
    assert same(state, old) and np.array_equal(pending, release)
    assert revised == [old.time+.5*(queue[0]-old.time), queue[0]]
    advance(case, work/"resume", o, state, pending, revised.copy())
    for f in ("step0001.npz", "step0002.npz"):
        fields = identical(work/"split"/f, work/"resume"/f)
    for other in (Case(8), Case.parse("8-3-82-6-1-6-6"), Case.parse("800-3-82-6-1-8-4")):
        try:
            restore(other, work/"split/split0.npz")
        except ValueError as exc:
            assert "case mismatch" in str(exc)
        else:
            raise AssertionError("invalid reuse")
    # Include an actual late event and its dependent history.
    k = int(table(source/"events.csv")[-1]["step"])-1
    parent, pending, rest = restore(case, source/f"step{k:04d}.npz")
    advance(case, work/"suffix", o, parent, pending, rest)
    original = sorted(source.glob("step*.npz"))[k:]
    replay = sorted((work/"suffix").glob("step*.npz"))
    assert len(original) == len(replay) and len(replay) > 1
    for a, b in zip(original, replay):
        identical(a, b)
    identical(source/f"high{k+1}.npz", work/"suffix/high1.npz")
    save(root/"data/restart.csv", [dict(case=case.name, first=old.time, release=first["column"],
         next_target=queue[0], new_target=revised[0], identical_halves=2, mismatches_rejected=3,
         suffix_start=parent.time, identical_suffix=len(replay), arrays=fields, high=1)])


if __name__ == "__main__":
    test(Path(sys.argv[1]))
