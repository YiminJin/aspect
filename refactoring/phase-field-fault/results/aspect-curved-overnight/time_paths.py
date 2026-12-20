"""Bounded time grids, original formation search and streaming observations."""
import sys
from time import perf_counter

import numpy as np

from fe_stream import (ActivationPlane, Run, Meter, Observer, base, data, observe, gate,
                     keys, partition, refine, restore, root, save, validate, read, write, reaction_bins)


def incoming(source):
    if source == "pending":
        return base/"fresh/step102.npz"
    if source == "r8":
        return root/"r8_start.npz"
    return base/source/"k100.npz"


def nominal(source, start, n, shift):
    breaks = [start, *partition("e1" if source == "pending" else "u1", start)]
    return [t for left, right in zip(breaks, breaks[1:]) for t in refine(left, right, n, shift)]


def flagged(source):
    """Diagnostic window from a pilot, never used in candidate selection."""
    pilot = source+("_e64-4" if source == "pending" else "_u64-4")
    events = [r for r in read(data/"changes.csv.gz") if r["run"] == pilot and int(r["depth"]) == 4]
    if not events:
        events = read(base/(source+"_old64a")/"events.csv")
    intervals = [(float(r["start"]), float(r["end"])) for r in events if int(r["depth"]) == 4]
    pad = max(b-a for a, b in intervals)
    return min(a for a, b in intervals)-pad, max(b for a, b in intervals)+pad


def reference_grid(source, start, n, shift, spacing):
    left, right = flagged(source)
    count = int(np.ceil((right-left)/spacing))
    grid = nominal(source, start, n, shift)
    # A coarse knot and a buffer boundary can be the same clock to four ulps.
    before = [t for t in grid if left-t > 4*np.spacing(left)]
    after = [t for t in grid if t-right > 4*np.spacing(right)]
    result = before+[left, *refine(left, right, count, shift)]+after
    assert min(np.diff(result)) > 0
    return result


def restart_data(pairs):
    """Compact exact parent data in blocks for independent, non-publishing probes.

    Only d,u,time of g enter the next predictor. The previous reactions are
    unnecessary for a regular step. Never restart a permission search from this cache.
    """
    result = {}
    for prefix, stages in (("p", [p[1] for p in pairs]), ("g", [p[0] for p in pairs])):
        for key in vars(stages[0]) if prefix == "p" else ("d", "u", "time"):
            x = np.array([getattr(s, key) for s in stages])
            if x.ndim == 2 and key != "u":
                keep = np.flatnonzero(np.any(np.isfinite(x) & (x != 0), axis=0))
                result[prefix+key+"_i"] = keep
                x = x[:, keep]
            result[prefix+key] = x
    return result


class PathRun(Run):
    def __init__(self, o, name, source, depth, probe_cache=False):
        super().__init__(o, name, incoming(source), depth)
        self.observer = Observer(o)
        self.meter = Meter(self.solver)
        self.f = self.observer.fields(self.old, True)
        self.probe_cache = probe_cache
        self.buffer = []
        self.pairs = []
        self.block = 0
        self.history = []
        self.log = []
        self.initial = self.old
        self.previous = restore(incoming(source), o)[0]

    def flush(self):
        if not self.buffer:
            return
        self.block += 1
        start = perf_counter()
        d, R, masks, x, z = map(np.array, zip(*self.buffer))
        keep = (d.max(axis=0) > 0) | (R.min(axis=0) < 1.e-3)
        path = self.folder/f"block{self.block:03}"
        np.savez_compressed(path, x=x, z=z[:, :2], signs=masks, indices=np.flatnonzero(keep),
                            bins=reaction_bins(R), d=d[:, keep], R=R[:, keep].astype(float))
        if self.probe_cache:
            np.savez_compressed(self.folder/f"parents{self.block:03}", **restart_data(self.pairs))
        write(self.folder/f"rows{self.block:03}.csv.gz", self.history)
        self.history.clear()
        self.buffer.clear()
        self.pairs.clear()
        self.meter.io += perf_counter()-start
        cost = self.meter.cost()
        write(self.folder/f"cost{self.block:03}.csv", [dict(step=len(self.clocks), time=self.old.time, **cost)])
        print(self.name, len(self.clocks), self.old.time, cost["attempts"], cost["factors"],
              round(cost["elapsed"], 2), round(cost["audit"], 2), cost["KiB"], flush=True)

    def accept(self, trial, grant, target, depth):
        validate(self.o, self.old, trial)
        step = len(self.clocks)+1
        start = perf_counter()
        g, e, rg, re = trial
        for r, x, z, f, masks, margin in observe(self.observer, self.old, trial, self.f,
                                                step == 1 or e.time == self.final):
            r.update(run=self.name, step=step, depth=depth, target=target, grant=len(grant))
            self.history.append(r)
            self.buffer.append((trial[r["stage"]].d, margin, masks, x, z))
        self.meter.audit += perf_counter()-start
        self.clocks.append(e.time)
        if self.probe_cache:
            self.pairs.append(trial)
        if len(grant) or self.pending.size or step % 128 == 0 or e.time == self.final:
            save(self.folder/f"state{step:04}", trial, grant)
        if (e.theta > 0).sum() > 64:
            self.moving = e.d > g.d
        self.previous, self.f = trial, f
        self.solver.incoming_stage = g
        self.old, self.rows, self.pending = e, re, grant
        if step % 16 == 0:
            self.flush()

    def run(self, grid):
        self.final = grid[-1]
        try:
            self.integrate(grid)
        except Exception:
            save(self.folder/"before_failure", self.previous, self.pending)
            self.flush()
            raise
        self.flush()
        assert self.old.time == self.final and self.final <= 5.75e-6
        assert np.array_equal(np.flatnonzero(self.old.theta), np.arange(1056, 1316))
        assert np.unique(self.old.birth[keys]).size == 1
        if self.events:
            write(self.folder/"events.csv", self.events)
        if self.log:
            write(self.folder/"monitor.csv.gz", self.log)
        write(self.folder/"done.csv", [dict(run=self.name, step=len(self.clocks), time=self.old.time,
                                            birth=self.old.birth[keys[0]], **self.meter.cost())])


offsets = dict(a=0., b=.5, v=.37, q=.23, x=.41)


def reference(o, source, tag):
    n = int(tag[1:])
    run = PathRun(o, source+"_"+tag, source, 0, True)
    width = .5e-12 if n == 256 else .25e-12
    grid = reference_grid(source, run.old.time, n, offsets[tag[0]], width)
    run.run(grid)


if __name__ == "__main__":
    model = ActivationPlane()
    for arg in sys.argv[1:]:
        reference(model, *arg.split("_"))
