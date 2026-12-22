"""Read-only B check. Use the old full bordered Newton solve without the cached mixed inverse."""
import resource
from time import perf_counter, process_time

import numpy as np

from fork import clock, open_fork
from hold_fe import ActivationPlane, checkpoint, peak, read, recover, trace
from stages import Coupled, weight
from control_audit import check_pair
from sources import labels, root


class Direct(Coupled):
    def restrict(self, live):
        super().restrict(live)
        self.allowed = np.zeros_like(self.allowed)


def replay(o, label, index):
    path = root/"B"/label
    start = open_fork(o, label) if index == 1 else checkpoint(o, path/f"{index-1:02}")
    incoming, pending, _, _ = start
    n = incoming[1]
    solver = Direct(o)
    times = clock(label, index)[0]
    observed = trace(path/f"{index:02}")
    keys = observed["keys"]
    maxima = np.zeros(7)
    before = recover(o, n)
    first = n
    number = 1
    if index == 1:
        worst, = [r for r in read(root/"tables/discrepancies.csv")
                  if r["test"]=="traction" and r["mode"]=="B" and r["case"]=="worst"]
        key = int(worst["key"])
        number = times.index(float(worst["seconds"]))+1
        D0 = o.integral(before["F"]*before["Z"])[key]
        from_n = (times[0]-n.time)*weight*n.V[key]
    for i, end in enumerate(times[:number]):
        proposal = solver.trial(n, end, pending)
        for j, (r, s, C, D, fields) in enumerate(check_pair(o, n, proposal, before, control="B")):
            k = 2*i+j
            assert np.array_equal(s.d, n.d) and observed["time"][k] == s.time
            diff = [peak(observed[name][k]-getattr(s, name)[keys])
                    for name in ("V", "f", "theta", "slip", "travel")]
            maxima = np.maximum(maxima, [*diff, r["momentum"], r["equation"]])
        n, before = proposal[1], fields
    if index == 1:
        change = n.slip[key]-first.slip[key]
        delta = D[key]-D0
        gap = change-delta-C[key]*(first.f[key]-n.f[key])
        print("Worst traction, key, V8, f8, beta dt V8, dU, dD, C, inventory defect",
              key, first.V[key], first.f[key], from_n, change, delta, C[key], gap)
        assert abs(gap) < 1.e-11*abs(change)
    print(label, index, times[0], number, solver.corrections, maxima)
    assert np.all(maxima < [1.e-8, 1., 1.e-13, 1.e-15, 1.e-15, 1.e-13, 1.e-11])


if __name__ == "__main__":
    then, cpu = perf_counter(), process_time()
    o = ActivationPlane()
    print("Clock, block, first endpoint (s), pairs, factors, max V/f/age/U/travel gaps, momentum, section error")
    for label in labels:
        for index in (1, 8, 17, 23):
            replay(o, label, index)
    print("Direct", perf_counter()-then, process_time()-cpu, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
