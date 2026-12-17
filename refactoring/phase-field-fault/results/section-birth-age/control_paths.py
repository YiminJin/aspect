"""Verify the fresh unit run, then register compatible read-only 18E controls."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

from experiment import case, loading, native, prior, root
sys.path.insert(0, str(prior))
from restart import payload

# Earlier split 18B/C paths use a different checkpoint protocol. Recompute them.
reused = ["8-5"]+[f"8-{n}-82-6-1-{w}-{h}" for n in (3, 4)
                  for w, h in ((8, 4), (6, 6), (9, 8), (12, 8))]


def digest(files):
    h = sha256()
    for file in files:
        h.update(sha256(file.read_bytes()).digest())
    return h.hexdigest()


def equal(a, b, skip_case=False):
    with np.load(a) as x, np.load(b) as y:
        assert x.files == y.files
        for key in x.files:
            if skip_case and key == "case":
                continue
            v, w = x[key], y[key]
            assert np.array_equal(v, w) and payload(v) == payload(w), (a, b, key)


def verify(spec, previous, fresh=False):
    control = spec.control
    folder = loading.history(previous, control)
    paths = sorted(folder.glob("step*.npz"))
    ref, = [r for r in native.table(prior/"data/audit.csv") if r["case"] == control.name]
    assert sha256(control.identity.encode()).hexdigest() == ref["case_hash"]
    assert digest(paths) == ref["digest"] and len(paths) == int(ref["steps"])
    start = previous/"work"/control.name/"start.npz"
    old, release, queue = loading.restore(control, start)
    assert not release.any() and queue == list(control.targets())
    assert loading.same(old, loading.State.initial(spec.plane()))
    events = native.table(folder/"events.csv")
    for row in events:
        i = int(row["step"])
        old, pending, queue = loading.restore(control, paths[i-1])
        assert old.time == float(row["lo"]) and queue[0] == float(row["proposed"])
        assert np.flatnonzero(pending).tolist() == [int(row["column"])]
        mid = loading.read(paths[i])[0]
        new = (mid.theta > 0) & (old.theta == 0)
        assert np.array_equal(new, np.repeat(pending, 8)) and (mid.birth[new] == old.time).all()
    if fresh:
        output = root/"work"/spec.name
        assert events == native.table(output/"events.csv")
        assert len(paths) == len(list(output.glob("step*.npz")))
        for file in [start, *paths, *folder.glob("high*.npz")]:
            equal(file, output/file.name, True)
        for wrong in (replace(spec, seed_age=2.), replace(spec, birth_age=.1), control):
            try:
                loading.restore(wrong, output/"step0001.npz")
            except ValueError:
                continue
            raise AssertionError("incompatible restart")
    else:
        # Keep historical identities unchanged. The read-only mapping is
        # usable only by observers and cannot be a new solver restart.
        (root/"controls"/spec.name).symlink_to(folder, target_is_directory=True)
    return dict(case=spec.name, fresh=int(fresh), original=control.name, steps=len(paths),
                original_digest=ref["digest"], entries=len(events), first=events[0]["lo"],
                case_hash=sha256(spec.identity.encode()).hexdigest())


if __name__ == "__main__":
    (root/"controls").mkdir(exist_ok=True)
    if sys.argv[2] == "baseline":
        record = verify(case("8", 1), Path(sys.argv[3]), True)
        print(record)
        loading.save(root/"data/baseline.csv", [record])
    else:
        rows = [verify(case(key, 1), Path(sys.argv[3])) for key in reused]
        loading.save(root/"data/controls.csv", rows)
