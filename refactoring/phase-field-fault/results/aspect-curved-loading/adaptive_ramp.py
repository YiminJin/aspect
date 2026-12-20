"""Test step doubling on the 20C.6 FE plane. Only accepted end states advance time."""
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np

here = Path(__file__).resolve().parent
baseline = here.parent/"aspect-curved-overnight"
sys.path.insert(0, str(baseline))
from fe_stream import (ActivationPlane, Meter, Observer, Unpredicted, base, empty,
                       established, knots, observe, refine, restore,
                       save, validate, write)
from signals import mismatch

safety = .25
max_depth = 10
spacing = dict(plain=3.90625e-9, all=3.90625e-9, screen=3.90625e-9, fine=125.e-9/128,
               shift=125.e-9/256, deep=125.e-9/512)


def usage(delta):
    return max(delta["mixed"], delta["new_V"]/1.e-8, delta["force"]/822.)


def restored(file, plane):
    pair, grant = restore(file, plane)
    assert not len(grant)
    return pair


class Integrator:
    """Collect both stages and the parent identity for every trial, even discarded ones."""

    def __init__(self, plane):
        self.observer = Observer(plane)
        self.solver = Unpredicted(plane)
        self.meter = Meter(self.solver)
        self.clear()

    def clear(self):
        self.receipts = []
        self.signals = []
        self.masks = []
        self.trials = []

    def initial(self, pair):
        s = pair[1]
        return SimpleNamespace(pair=pair, fields=self.observer.fields(s, True), index=0,
                               moving=np.packbits(s.d > pair[0].d), time=s.time)

    def solve(self, start, end, kind):
        begin = perf_counter()
        old = start.pair[1]
        corrections = self.solver.corrections
        pair = self.solver.trial(old, end, empty)
        validate(self.observer.full, old, pair)
        tick = perf_counter()
        index = len(self.trials)+1
        changes = []
        previous = start.moving
        for r, x, _, fields, masks, _ in observe(self.observer, old, pair, start.fields):
            assert np.array_equal(np.flatnonzero(pair[r["stage"]].theta), established)
            assert r["minimum"] > 0 and r["ratio"] < 1
            changes.append(np.unpackbits(previous ^ masks[0]).sum())
            previous = masks[0]
            self.signals.append(x[:, 98:162])
            self.masks.append(masks)
            self.receipts.append(r)
        self.meter.audit += perf_counter()-tick
        row = dict(index=index, parent=start.index, start=start.time, end=end, kind=kind,
                   g=changes[0], e=changes[1], factors=self.solver.corrections-corrections,
                   seconds=perf_counter()-begin, accepted=0)
        self.trials.append(row)
        return SimpleNamespace(index=index, pair=pair, time=end, fields=fields, moving=previous,
                               changed=any(changes), x=self.signals[-1], row=row)

    def store(self, folder, label):
        write(folder/f"stages{label}.csv.gz", self.receipts)
        write(folder/f"trials{label}.csv.gz", self.trials)
        np.savez_compressed(folder/f"samples{label}", x=self.signals, masks=self.masks)


class Loading(Integrator):
    def __init__(self, plane, folder, mode):
        super().__init__(plane)
        self.mode = mode
        self.folder = folder
        self.folder.mkdir(exist_ok=True)

    def publish(self, result):
        assert result.row["parent"] == self.current.index
        assert result.row["start"] == self.current.time
        self.current = result
        result.row["accepted"] = 1
        tick = perf_counter()
        save(self.folder/f"state{self.label}_{result.index}", result.pair, empty)
        self.meter.io += perf_counter()-tick

    def reference(self, start, end):
        """Separate validation grid. Refine movement changes without any rate comparison."""
        full = self.solve(start, end, "reference")
        if full.changed and end-start.time > spacing[self.mode]/128 + 4*np.spacing(end):
            middle = (start.time+end)/2
            self.reference(start, middle)
            self.reference(self.current, end)
        else:
            self.publish(full)

    def check(self, start, full, reason, depth=0):
        """Compare whole and halves. Only a failing predecessor invalidates its successor."""
        middle = (start.time+full.time)/2
        left = self.solve(start, middle, reason)
        right = self.solve(left, full.time, reason)
        delta = mismatch(full.x, right.x)
        score = usage(delta)
        full.row.update(reason=reason, depth=depth, left=left.index, right=right.index,
                        score=score, **delta)
        if reason == "shadow":
            return False
        if score <= safety:
            if reason != "predecessor":
                self.publish(left)
                self.publish(right)
            return False
        if depth == max_depth:
            save(self.folder/"stalled", start.pair, empty)
            self.store(self.folder, "stalled")
            raise ArithmeticError((start.time, full.time, score))
        # Reuse the left solve. Its refined result changes the right parent.
        del right
        self.check(start, left, "retry", depth+1)
        successor = self.solve(self.current, full.time, "rebuilt")
        self.check(self.current, successor, "retry", depth+1)
        return True

    def resolve(self, pending, full, shadow):
        """Complete a delayed decision before publishing either consecutive step."""
        if full.changed and self.check(self.current, pending, "predecessor"):
            full.row["discard"] = 1
            return self.solve(self.current, full.time, "rollback")
        if not full.changed and shadow:
            self.check(self.current, pending, "shadow")
        self.publish(pending)
        return full

    def adapt(self, grid, shadow):
        # Delay publication by one proposal when no check is requested.
        pending = None
        for i, end in enumerate(grid, 1):
            start = pending or self.current
            full = self.solve(start, end, "proposal")
            periodic = i in (1, len(grid)) or i % 8 == 0
            if pending is not None:
                full = self.resolve(pending, full, shadow)
                pending = None
                start = self.current
            assert full.row["parent"] == start.index
            if self.mode == "all" or periodic or full.changed or full.row["kind"] == "rollback":
                reason = "switch" if full.changed else "scheduled" if periodic else "quiet"
                self.check(start, full, reason)
            else:
                pending = full
        assert pending is None

    def interval(self, parent, label, grid, shadow):
        self.clear()
        self.label = label
        self.current = self.initial(parent)
        if self.mode == "plain":
            for end in grid:
                self.publish(self.solve(self.current, end, "plain"))
        elif self.mode in ("fine", "shift", "deep"):
            for end in grid:
                self.reference(self.current, end)
        else:
            self.adapt(grid, shadow)
        assert self.current.time == grid[-1]
        tick = perf_counter()
        save(self.folder/f"k{label}", self.current.pair, empty)
        self.store(self.folder, label)
        self.meter.io += perf_counter()-tick
        cost = self.meter.cost()
        cost.update(grid=len(grid), kept=sum(r["accepted"] for r in self.trials),
                    solves=len(self.trials), time=grid[-1])
        write(self.folder/f"cost{label}.csv", [cost])
        print(self.folder.name, label, cost["kept"], cost["solves"], cost["attempts"],
              cost["factors"], round(cost["elapsed"], 2), cost["KiB"], flush=True)
        return self.current.pair


def run(name, mode, source, first, last):
    plane = ActivationPlane()
    folder = base/name
    study = Loading(plane, folder, mode)
    if first == 1:
        start = plane.initial_state()
        reaction = plane.direct(start.d)
        parent = (start, start, reaction, reaction)
    else:
        parent = restored(base/source/f"k{first-1:03}.npz", plane)
    if (folder/f"cost{first:03}.csv").exists():
        raise FileExistsError(f"Resume after completed knot {first}")
    save(folder/f"start{first:03}", parent, empty)
    for k in range(first, last+1):
        a, b = knots[k-1:k+1]
        assert a == parent[1].time
        n = round((b-a)/spacing[mode])
        grid = list(refine(a, b, n, .31 if mode == "shift" else 0.))
        label = f"{k:03}"
        if (folder/f"cost{label}.csv").exists():
            raise FileExistsError(f"Resume after completed knot {label}")
        parent = study.interval(parent, label, grid, mode == "screen" and 82 <= k <= 86)


if __name__ == "__main__":
    name, mode, source, first, last = sys.argv[1:]
    run(name, mode, source, int(first), int(last))
