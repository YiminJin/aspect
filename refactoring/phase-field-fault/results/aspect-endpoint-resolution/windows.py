"""Prescribed subdivisions of physical intervals. Grants are never prescribed."""
import argparse
from pathlib import Path
import numpy as np

from integrate import advance, configuration, full_plane, loading
from checkpoints import header

last_us = {351: 39.25, 399: 44.}
offset = dict(first=0, whole=0, shifted=0, before=1, upstream=2, incoming=2, uniform=2)


def partition(start, targets, family, level, stop):
    """Retain the original nominal endpoints even after a shortened trial."""
    left = float(start)
    for j, right in enumerate(targets):
        # The incoming control shifts only the interval *preceding*
        # the pre-grant state. It keeps every subsequent nominal time.
        if right <= stop and (family not in ("first", "incoming", "uniform") or j == 0):
            shift = .5 if family in ("shifted", "incoming") else 0.
            for i in range(1, level+int(shift > 0)):
                yield left+(right-left)*((i-shift)/level)
        yield right
        left = right


def experiment(event, family, level):
    assert level > 0 and event in last_us and family in offset
    return f"w{event}-{family}-{level}"


def independent(root, event, family, level, follow=False):
    spec = configuration("A")
    file = root/"ref/A"/f"step{event-offset[family]:04d}.npz"
    parent, pending, queue = loading.restore(spec, file)
    assert pending.any() == (offset[family] == 0)
    stop = last_us[event]*1.e-6
    if not follow:
        queue = [t for t in queue if t <= stop]
    assert queue and stop in queue
    times = list(partition(parent.time, queue, family, level, stop))
    name = experiment(event, family, level)
    folder = root/"windows"/name
    print(name, "start", file, "requested", len(times), "stop", times[-1], flush=True)
    advance(folder, full_plane(spec), parent, pending, times.copy())
    np.savetxt(folder/"partition.txt", times, fmt="%.17g")


def native(root, history, event, family, level):
    """Generate only extra endpoint times. Read the ASPECT parent's own clock."""
    spec = configuration("A")
    j = event-offset[family]
    cursor, pending, _, _, _, start, _, _ = header(history/"A"/f"step{j:04d}.bin")
    assert bool(len(pending)) == (offset[family] == 0)
    stop = last_us[event]*1.e-6
    queue = [t for t in list(spec.targets())[cursor:] if t <= stop]
    assert queue[-1] == stop
    times = list(partition(start, queue, family, level, stop))
    name = experiment(event, family, level)
    folder = root/name
    folder.mkdir()
    np.savetxt(folder/"partition.txt", times, fmt="%.17g")
    print(j, format(stop, ".17g"), name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("event", type=int, choices=last_us)
    parser.add_argument("family", choices=offset)
    parser.add_argument("level", type=int)
    parser.add_argument("--follow", action="store_true", help="continue at nominal targets to 44 us")
    parser.add_argument("--native", type=Path, help="ASPECT output root for the relevant parent")
    args = parser.parse_args()
    if args.native:
        native(args.root, args.native, args.event, args.family, args.level)
    else:
        independent(args.root, args.event, args.family, args.level, args.follow)
