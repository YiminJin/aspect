"""Accept only directly audited stages. No motion of the candidate plane."""
from pathlib import Path
import sys
import time

import numpy as np

from hold import (Plane, State, restore, bracket, minimum, columns, Dc, peak,
                  audit, reconstruct, read, store, same, save)
from linear import Bordered


def unpack(case):
    n, shift, N, S, steps, width, height, length, *parent = map(int, case.split("-"))
    name = [n, shift, N, S, parent[0] if parent else steps]
    if (width, height) != (6, 4):
        name.extend((width, height))
    return Plane(n, shift, width, height, length), N, S, steps, "-".join(map(str, name))


def times(S, steps, first, last):
    for j in range(round(first*steps/8), round(last*steps/8)):
        parts = 8 if j < steps and S*j/steps < 7. else 1
        yield from (j+np.arange(1, parts+1)/parts)*8.e-6/steps


def checkpoint(file, parent, mid, end, release, pending):
    """Bound rows are warm-start data only. Carry uncommitted targets explicitly."""
    fields = {prefix+k: v for prefix, state in (("m", mid), ("e", end))
              for k, v in vars(state).items()}
    np.savez(file, **fields, next_release=release, queue=pending,
             bound_mid=mid.d == parent.d, bound_end=end.d == mid.d)


def reload(file):
    state = read(file)[1]
    with np.load(file, allow_pickle=False) as data:
        return state, data["next_release"], list(data["queue"])


def advance(o, system, load, folder, old, queue, release=None):
    start = reconstruct(o, old)
    if release is None:
        release = np.zeros(o.nx, bool)
    records, events, retries = [], [], []
    wall_start, cpu = time.perf_counter(), time.process_time()
    while queue:
        j = len(records)+1
        clock = queue.pop(0)
        shear = load*1.e6*min(1., clock/8.e-6)
        upcoming = np.zeros(o.nx, bool)
        proposal = None
        try:
            proposal = system.trial(old, clock, shear, release)
            mid, end, rm, re = proposal
            assert np.all(columns(mid.d, o)[release])
            if peak(mid.V)*(clock-old.time)/(2*Dc) > .43:
                raise ArithmeticError("age increment")
            left, right = minimum(o, mid, rm)[1], minimum(o, end, re)[1]
            if min(left, right) < -o.tol/o.scale:
                if release.any() or right >= -o.tol/o.scale:
                    raise ArithmeticError("subdivide to separate events")
                # No pending release at any bracket call, including nested probes.
                lo, hi, row, count = bracket(system, old, end, proposal)
                if minimum(o, lo[0], lo[2])[1] < -o.tol/o.scale:
                    raise ArithmeticError("earlier interior event")
                col = np.unravel_index(row, o.shape)[1]
                upcoming[col] = True
                if not events:
                    store(folder/"discarded", mid, end)
                    repeat = system.trial(old, clock, shear, release)
                    assert same(mid, repeat[0]) and same(end, repeat[1])
                mid, end = lo[:2]
                store(folder/f"high{j}", *hi[:2])
                events.append(dict(step=j, row=row, column=col, lo=end.time,
                                   hi=hi[1].time, proposed=clock, probes=count))
                save(folder/"events.csv", events)
                queue.insert(0, clock)
                print("event", events[-1], flush=True)
        except (ArithmeticError, RuntimeError) as exc:
            if proposal is not None:
                store(folder/f"retry{len(retries)}", *proposal[:2])
            checkpoint(folder/f"before_retry{len(retries)}", old, old, old, release, [clock]+queue)
            retries.append(dict(step=j, old=old.time, clock=clock, pending=release.any(), cause=str(exc)))
            save(folder/"retries.csv", retries)
            # Bound subdivision of this interval. Earlier successful splits
            # do not exhaust the retry budget of a later physical step.
            if clock-old.time < 1.e-13:
                raise
            queue[:0] = [old.time+.5*(clock-old.time), clock]
            continue
        try:
            if release.any() and len(events) == 1:
                # Resume the outgoing step including the pending release and
                # the original substep clock. Compare all accepted fields.
                parent, permitted, todo = reload(folder/f"step{j-1:04d}.npz")
                assert same(parent, old) and np.array_equal(permitted, release)
                assert todo == [clock]+queue
                repeated = system.trial(parent, todo[0], shear, permitted)
                assert same(mid, repeated[0]) and same(end, repeated[1])
            checks, energy, final = audit(o, system, old, start, mid, end)
        except AssertionError:
            store(folder/"failed", mid, end)
            checkpoint(folder/"failed_parent", old, old, old, release, [clock]+queue)
            if records:
                save(folder/"audit.csv", [row for pair in records for row in pair])
                save(folder/"stopped.csv", [dict(accepted=len(records), events=len(events),
                     retries=len(retries), stages=system.calls, corrections=system.corrections,
                     cpu=time.process_time()-cpu, wall=time.perf_counter()-wall_start)])
            raise
        checkpoint(folder/f"step{j:04d}", old, mid, end, upcoming, queue)
        for state, item in zip((mid, end), checks):
            item.update(clock=state.time, dt=end.time-old.time, **energy)
        records.append(checks)
        old, start, release = end, final, upcoming
        if j % 20 == 0 or not queue:
            print(j, old.time, max(old.travel), system.corrections,
                  time.perf_counter()-wall_start, flush=True)
            save(folder/"audit.csv", [row for pair in records for row in pair])
    assert not release.any()
    save(folder/"cost.csv", [dict(accepted=len(records), events=len(events), retries=len(retries),
                                  stages=system.calls, corrections=system.corrections,
                                  cpu=time.process_time()-cpu, wall=time.perf_counter()-wall_start)])


def main(parents, folder):
    o, N, S, steps, name = unpack(folder.name)
    folder.mkdir(parents=True)
    if not o.length and (parents/name).is_dir():
        old = restore(o, parents/name)
        print("verified", name, old.time, flush=True)
    else:
        old = State.initial(o)
        print("fresh", folder.name, flush=True)
    queue = list(times(S, steps, old.time*1.e6, 40))
    checkpoint(folder/"start", old, old, old, np.zeros(o.nx, bool), queue)
    advance(o, Bordered(o, N), S, folder, old, queue)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
