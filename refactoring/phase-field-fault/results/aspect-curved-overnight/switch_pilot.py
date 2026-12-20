"""A common step for every row. Directional warnings do not replace a sign change."""
import sys

import numpy as np

from fe_stream import (ActivationPlane, empty, gate, validate, partition, save,
                       base, restore, same)
from time_paths import PathRun, nominal, offsets


def inspect(o, incoming, trial):
    g, old, rg, ro = incoming
    v, end, rv, re = trial
    first = v.d > old.d
    last = end.d > v.d
    prior = old.d > g.d
    change = (first != prior) | (last != first)
    # Extrapolate the incoming held margin by the proposed whole step.
    h = end.time-old.time
    falling = (~prior) & (ro > 0) & (ro < rg) & (ro*(old.time-g.time) <= (rg-ro)*h)
    # Extrapolate the two most recent positive secant growth rates across
    # their midpoint separation. This warning is available after g.
    a = (old.d-g.d)/(old.time-g.time)
    b = (v.d-old.d)/(v.time-old.time)
    slowing = prior & first & (b < a) & (b*(v.time-g.time) <= (a-b)*2*h)
    return prior, first, last, change, falling, slowing


def record(o, incoming, trial, depth, mode):
    prior, first, last, change, falling, slowing = inspect(o, incoming, trial)
    g, e, rg, re = trial
    old = incoming[1]
    for i in np.flatnonzero(change | falling | slowing):
        yield dict(start=old.time, end=e.time, depth=depth, mode=mode, row=i, live=np.count_nonzero(e.theta),
                   incoming=int(prior[i]), internal=int(first[i]), last=int(last[i]),
                   change=int(change[i]), falling=int(falling[i]), slowing=int(slowing[i]),
                   dg=g.d[i]-old.d[i], de=e.d[i]-g.d[i], rn=incoming[3][i]/o.mass[i],
                   rg=rg[i]/o.mass[i], re=re[i]/o.mass[i])


def ordinary(source, run, n, shift):
    if shift in (0., .5):
        family = ("es" if source == "pending" else "uv")[int(shift != 0)]
        return list(partition(family+str(n), run.old.time))
    return nominal(source, run.old.time, n, shift)


class Pilot(PathRun):
    """The published depth-four rule with all-row diagnostics even before permission."""
    def advance(self, time, depth=0):
        old = self.old
        trial = self.solver.trial(old, time, self.pending)
        if min(gate(self.o, s.theta > 0, r)[0] for s, r in zip(trial[:2], trial[2:])) < 0:
            low, grant = self.event(trial)
            self.accept(low, grant, time, depth)
            self.advance(time, depth)
            return
        validate(self.o, old, trial)
        samples = list(record(self.o, self.previous, trial, depth, "pilot"))
        self.log.extend(samples)
        changes = [r for r in samples if r["change"]]
        if self.moving is not None and changes:
            self.events.extend(changes)
            if depth < self.depth:
                self.advance(old.time+(time-old.time)/2, depth+1)
                self.advance(time, depth+1)
                return
        self.accept(trial, empty, time, depth)

    def accept(self, trial, grant, target, depth):
        super().accept(trial, grant, target, depth)
        if depth:
            save(self.folder/f"state{len(self.clocks):04}", trial, grant)


def pilot(o, source, n, lattice):
    name = f"{source}_old{n}{lattice}"
    run = Pilot(o, name, source, 4, n == 64 and lattice == "a")
    run.run(ordinary(source, run, n, offsets[lattice]))
    if source in ("pending", "r8") and n == 64 and lattice == "a":
        if source == "pending":
            check = base/name/"state0046.npz"
            from fe_stream import data
            same(restore(check, o)[0], restore(data/"replay/coarse.npz", o)[0])
        else:
            for j in (102, 103, 104):
                same(restore(base/name/f"state{j:04}.npz", o)[0],
                     restore(base/"verify_free"/f"step{j:03}.npz", o)[0])


if __name__ == "__main__":
    model = ActivationPlane()
    for arg in sys.argv[1:]:
        source, tag = arg.split("_")
        pilot(model, source, int(tag[:-1]), tag[-1])
