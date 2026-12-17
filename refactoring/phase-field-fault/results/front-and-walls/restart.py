"""Exact local replay of a release, its revised queue and an ordinary native suffix."""
from pathlib import Path
from hashlib import sha256
import sys

import numpy as np

from native import Case, restore, table, same, save, history, read
from loading import advance, check_increment


def chronology(root, case):
    """Rebuild the target list from the schedule and localized events alone."""
    folder = history(root, case)
    raw = root/"work"/case.name
    old, pending, todo = restore(case, raw/"start.npz")
    assert todo == list(case.targets()) and not pending.any()
    events = {int(r["step"]): r for r in table(folder/"events.csv")}
    retries = table(folder/"retries.csv") if (folder/"retries.csv").exists() else []
    index = 0
    digest = sha256()
    paths = sorted(folder.glob("step*.npz"))
    # A terminal trial can split before meeting the exterior guard.
    # Include that attempt even though it has no accepted step file.
    for step in range(1, len(paths)+2):
        while index < len(retries) and int(retries[index]["step"]) == step:
            proposal = raw/f"retry{index}.npz"
            split = raw/f"split{index}.npz"
            for f in (proposal, split):
                digest.update(sha256(f.read_bytes()).digest())
            mid, end = read(proposal)
            assert end.time == todo[0]
            try:
                check_increment(case, case.pressure_MPa*1.e6, old, mid, end)
            except ArithmeticError as exc:
                assert str(exc) == retries[index]["cause"]
            else:
                raise AssertionError("rejected motion no longer violates its guard")
            todo.insert(0, old.time+.5*(todo[0]-old.time))
            again, release, revised = restore(case, split)
            assert same(again, old) and np.array_equal(pending, release) and todo == revised
            index += 1
        if step > len(paths):
            break
        next_release = np.zeros_like(pending)
        if step in events:
            event = events[step]
            assert float(event["proposed"]) == todo[0]
            target = float(event["lo"])
            next_release[int(event["column"])] = True
        else:
            target = todo.pop(0)
        old, pending, queue = restore(case, paths[step-1])
        assert old.time == target and np.array_equal(pending, next_release) and queue == todo
    assert index == len(retries)
    if (folder/"stop.csv").exists():
        again, release, revised = restore(case, folder/"failed_parent.npz")
        assert same(again, old) and np.array_equal(pending, release) and todo == revised
        for f in ("failed_parent.npz", "failed.npz"):
            digest.update(sha256((folder/f).read_bytes()).digest())
    else:
        assert not pending.any() and not todo
    return dict(case=case.name, steps=len(paths), entries=len(events), rejected=index,
                remaining=len(todo), release=int(pending.sum()),
                private_digest=digest.hexdigest() if todo or index else "")


def queues(root):
    save(root/"data/queues.csv", [chronology(root, Case.parse(f.parent.name))
                                  for f in sorted((root/"work").glob("*/start.npz"))])


def identical(a, b):
    with np.load(a) as x, np.load(b) as y:
        assert x.files == y.files
        for key in x:
            assert np.array_equal(x[key], y[key]), (a, b, key)
        return len(x.files)


def payload(array):
    """Keep the signed zero and every value bit, excluding x87 storage padding."""
    data = array.tobytes()
    if (array.dtype == np.longdouble and np.finfo(np.longdouble).nmant == 63
            and array.itemsize > 10 and sys.byteorder == "little"):
        return np.frombuffer(data, np.uint8).reshape(-1, array.itemsize)[:, :10].tobytes()
    return data


def compare_files(label, pairs):
    arrays = padded = byte_matches = 0
    for count, (a, b) in enumerate(pairs, 1):
        byte_matches += a.read_bytes() == b.read_bytes()
        with np.load(a) as x, np.load(b) as y:
            assert x.files == y.files
            for key in x:
                left, right = x[key], y[key]
                assert left.dtype == right.dtype and np.array_equal(left, right)
                assert payload(left) == payload(right), (label, a, key)
                padded += left.tobytes() != right.tobytes()
                arrays += 1
    return dict(check=label, files=count, archives_equal=byte_matches, arrays=arrays,
                payload_equal=arrays, padding_differs=padded)


def bit_checks(root):
    source = history(root, Case.parse("8-3-82-6-1-8-4"))
    work = root/"restart"
    i = int(table(source/"events.csv")[-1]["step"])
    pairs = [(source/f"high{i}.npz", work/"suffix/high1.npz")]
    for j, path in enumerate(sorted((work/"suffix").glob("step*.npz"))):
        pairs.append((source/f"step{i+j:04d}.npz", path))
    results = [compare_files("late", pairs),
               compare_files("halves", [(f, work/"resume"/f.name)
                                       for f in sorted((work/"split").glob("step*.npz"))])]
    for suffix in sorted((root/"resumed").glob("*/start.npz")):
        name = suffix.parent.name
        raw = root/"work"/name
        offset = int(table(raw/"cost.csv")[0]["accepted"])
        overlaps = sorted(raw.glob("step*.npz"))[offset:]
        if overlaps:
            results.append(compare_files(name, [(path, suffix.parent/f"step{j:04d}.npz")
                                                for j, path in enumerate(overlaps, 1)]))
    save(root/"data/identity.csv", results)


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
    root = Path(sys.argv[1])
    if sys.argv[2:] == ["queues"]:
        queues(root)
    elif sys.argv[2:] == ["bits"]:
        bit_checks(root)
    else:
        test(root)
        bit_checks(root)
