"""Buffered retries on one adaptive grid. Time is in seconds."""
from dataclasses import dataclass
import sys

import numpy as np

from fe_stream import ActivationPlane, empty, gamma, gate, refine, validate, save, write
from switch_pilot import ordinary, record
from time_paths import PathRun, offsets


@dataclass
class Leaf:
    pair: tuple
    depth: int
    changed: bool

    @property
    def end(self):
        return self.pair[1].time


def retry_grid(origin, leaves, factor, mode):
    """Cover a changed pair and, except for a control, its whole predecessor.

    Grouped subdivision preserves the pilot knots. Buffered uniform
    subdivision also fills the gap between changes and one following
    leaf width. No phase value or switch clock is supplied by a reference.
    """
    flags = [i for i, x in enumerate(leaves) if x.changed]
    times = [origin, *(x.end for x in leaves)]
    first = max(0, min(flags)-int(mode != "single"))
    width = max(times[i+1]-times[i] for i in flags)
    if mode == "uniform":
        lo = times[min(flags)]-width
        lo = max(times[first], lo)
        hi = min(times[-1], times[max(flags)+1]+width)
        # Do not create a near-zero sliver at an already present clock.
        if lo-times[first] < .01*width:
            lo = times[first]
        for t in times:
            if abs(t-hi) < .01*width:
                hi = t
        count = int(np.ceil((hi-lo)*factor/width-1.e-8))
        return first, ([lo] if lo > times[first] else [])+list(refine(lo, hi, count))+[t for t in times if t > hi]
    selected = set(flags)
    if mode == "group":
        selected.update(i-1 for i in flags if i)
    grid = []
    for i in range(first, len(leaves)):
        n = factor if i in selected else 1
        grid.extend(refine(times[i], times[i+1], n))
    return first, grid


class Buffered(PathRun):
    """Defer publication of one pair. Re-evaluate an entire flagged group before advancing."""
    def estimate(self, rows):
        """Remaining time to the maximum of a quadratic fit to the collective increment."""
        g, end = self.previous[:2]
        a = (g.d[rows]-self.lower.d[rows]).sum()/(g.time-self.lower.time)
        b = (end.d[rows]-g.d[rows]).sum()/(end.time-g.time)
        if a > b > 0:
            return float(b*(end.time-self.lower.time)/(2*(a-b))-(end.time-g.time)/2)
        return 0.

    def accept(self, trial, grant, target, depth):
        self.lower = self.old
        super().accept(trial, grant, target, depth)

    def trial(self, parent, t):
        self.solver.incoming_stage = parent[0]
        return self.solver.trial(parent[1], t, [])

    def propose(self, parent, trial, depth):
        validate(self.o, parent[1], trial)
        observations = list(record(self.o, parent, trial, depth, "pilot"))
        self.log.extend(observations)
        changes = [r for r in observations if r["change"]]
        if not changes:
            return [Leaf(trial, depth, False)]
        self.events.extend(changes)
        if depth == self.depth:
            return [Leaf(trial, depth, True)]
        start = parent[1].time
        end = trial[1].time
        left = self.propose(parent, self.trial(parent, start+(end-start)/2), depth+1)
        mid = left[-1].pair
        return left+self.propose(mid, self.trial(mid, end), depth+1)

    def publish(self, leaf):
        self.accept(leaf.pair, empty, leaf.end, leaf.depth)

    def integrate(self, times):
        held = []
        groups = []
        index = 0
        while index < len(times):
            time = times[index]
            if self.pending.size:
                assert not held
                self.solver.incoming_stage = self.previous[0]
                trial = self.solver.trial(self.old, time, self.pending)
                self.log.extend(record(self.o, self.previous, trial, 0, "birth"))
                self.accept(trial, empty, time, 0)
                index += 1
                continue
            parent = held[0].pair if held else self.previous
            trial = self.trial(parent, time)
            if min(gate(self.o, s.theta > 0, r)[0] for s, r in zip(trial[:2], trial[2:])) < 0:
                if held:
                    self.publish(held.pop())
                low, grant = self.event(trial)
                self.accept(low, grant, time, 0)
                continue
            leaves = held+self.propose(parent, trial, 0)
            index += 1
            if not any(x.changed for x in leaves):
                for x in leaves[:-1]:
                    self.publish(x)
                held = leaves[-1:]
                continue
            # Look across a nominal boundary, without crossing a permission search.
            if index < len(times):
                parent = leaves[-1].pair
                following = self.trial(parent, times[index])
                if min(gate(self.o, s.theta > 0, r)[0] for s, r in zip(following[:2], following[2:])) >= 0:
                    leaves += self.propose(parent, following, 0)
                    index += 1
            warned = self.mode in ("warned", "bounded")
            style = "group" if warned else self.mode
            first, grid = retry_grid(self.old.time, leaves, self.factor, style)
            for x in leaves[:first]:
                self.publish(x)
            assert min(np.diff([self.old.time, *grid])) > 0 and grid[-1] == leaves[-1].end
            save(self.folder/f"rollback{len(groups):02}", self.previous, self.pending)
            groups.append(dict(start=self.old.time, end=grid[-1], flags=sum(x.changed for x in leaves),
                               discarded=len(leaves)-first, replacements=len(grid), begin=len(self.clocks),
                               live=np.count_nonzero(self.old.theta), factor=self.factor, mode=self.mode))
            held = []
            stops = [r for r in self.events if r["depth"] == self.depth
                     and self.old.time <= r["start"] < grid[-1]
                     and (r["incoming"] or r["internal"]) and not r["last"]]
            stopping = np.unique([r["row"] for r in stops]).astype(int)
            warn = warned and len(stopping)
            spacing = np.inf
            if warn and self.mode == "bounded":
                # An unrefined gap between two flagged leaves must not
                # start a long extrapolation across the next refined part.
                spacing = min(r["end"]-r["start"] for r in stops)/self.factor
                groups[-1]["spacing"] = spacing
            while grid:
                t = grid.pop(0)
                if warn and hasattr(self, "lower"):
                    remaining = self.estimate(stopping)
                    proposed = self.old.time+(9./8)*remaining/float(gamma)
                    if 0 < remaining <= 1.5*min(t-self.old.time, spacing) and proposed < groups[-1]["end"]:
                        groups[-1].update(tau=remaining, prior=self.old.time, original=t,
                                          adjusted=proposed, count=len(stopping))
                        grid = [u for u in grid if u-proposed > 4*np.spacing(proposed)]
                        t = proposed
                        warn = False
                step = self.trial(self.previous, t)
                self.log.extend(record(self.o, self.previous, step, -1, "replacement"))
                self.accept(step, empty, t, -1)
            groups[-1]["replacements"] = len(self.clocks)-groups[-1]["begin"]
        if held:
            self.publish(held.pop())
        write(self.folder/"groups.csv", groups)


def calculate(o, arg):
    source, grid, method = arg.split("_")
    n, placement = int(grid[:-1]), grid[-1]
    # Retain compact parents for the independent incoming-history comparison.
    run = Buffered(o, arg, source, 4, source.startswith("i") and grid == "64a")
    run.mode = {"g":"group", "u":"uniform", "s":"single", "p":"warned", "c":"bounded"}[method[0]]
    run.factor = int(method[1:])
    run.run(ordinary(source, run, n, offsets[placement]))


if __name__ == "__main__":
    plane = ActivationPlane()
    for name in sys.argv[1:]:
        calculate(plane, name)
