"""Verified parents, ordinary loading targets and uniform controls."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import sys

import numpy as np

here = Path(__file__).resolve().parent
previous = here.parent/"aspect-endpoint-resolution"
sys.path.insert(0, str(previous))
from integrate import advance, configuration, full_plane, loading, prior, table
from checkpoints import confirm, header
from windows import partition

source = Path(os.environ["u"])
root = Path(os.environ["z"])
# Each held-out interval starts at an accepted pre-entry state.
ends_us = {"A397": 44., "A349": 39.25, "D1370": 39.25, "D1558": 44., "D1306": 35.96875}
fine = {"A397": 32, "A349": 32, "D1370": 8, "D1558": 8, "D1306": 8}


def reference_file(case):
    return source/"ref"/case[0]/f"step{int(case[1:]):04d}.npz"


def independent(case):
    spec = configuration(case[0])
    state, pending, queue = loading.restore(spec, reference_file(case))
    stop = ends_us[case]*1.e-6
    times = [float(t) for t in queue if t <= stop]
    assert times[-1] == stop and not pending.any()
    assert times == [t for t in spec.targets() if state.time < t <= stop]
    return spec, state, pending, times


def native(case):
    run, step = case[0], int(case[1:])
    targets = list(configuration(run).targets())
    cursor, pending, _, _, _, start, _, _ = header(source/run/f"step{step:04d}.bin")
    stop = ends_us[case]*1.e-6
    times = [t for t in targets[cursor:] if t <= stop]
    assert start < times[0] and times[-1] == stop and not len(pending)
    return start, times


def check_parents():
    saved = []
    hashes = {}
    for line in (previous/"data/independent.sha256").read_text().splitlines():
        digest, path = line.split("  ")
        hashes[source/path] = digest
    for case in ends_us:
        run, step = case[0], int(case[1:])
        spec, parent, pending, queue = independent(case)
        start, times = native(case)
        assert start == parent.time and times == queue
        for j in range(step, step+(1 if case == "D1306" else 4)):
            path = source/run/f"step{j:04d}.bin"
            info = confirm(source/"parents"/run/str(j), path, list(spec.targets()), j)
            ref = reference_file(run+str(j))
            assert hashes[ref] == sha256(ref.read_bytes()).hexdigest()
            state, grant, remaining = loading.restore(spec, ref)
            assert abs(state.time-info["time"]) < 1.e-12
            assert " ".join(map(str, np.flatnonzero(grant))) == info["pending"]
            assert np.count_nonzero(state.theta) == info["size"]
            assert remaining[0] == float(info["proposal"])
            row = dict(case=case, **info, reference=state.time, native_hash=sha256(path.read_bytes()).hexdigest(),
                       independent_hash=hashes[ref])
            saved.append(row)
            print(case, j, info["time"], info["target"], info["pending"], info["size"])
    prior.save(root/"parents.csv", saved)


def uniform(case, name):
    spec, state, pending, times = independent(case)
    n = fine[case] if name in ("fine", "shift") else int(name)
    family = "shifted" if name == "shift" else "whole"
    grid = list(partition(state.time, times, family, n, times[-1]))
    folder = root/"windows"/(case+"-"+name)
    advance(folder, full_plane(spec), state, pending, grid.copy())
    np.savetxt(folder/"partition.txt", grid, fmt="%.17g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=[*ends_us, "parents"])
    parser.add_argument("names", nargs="*")
    args = parser.parse_args()
    if args.case == "parents":
        check_parents()
    for name in args.names:
        uniform(args.case, name)
