"""Bounded local experiments with unmodified two-stage full-plane solves."""
import argparse
from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter, process_time

import numpy as np

from cases import ends_us, full_plane, independent, loading, prior, root
from integrate import attempt, audit, columns, recover
from chart import peak

# Absolute tolerances in seconds, phase, normalized reaction, Pa and metres.
# The relative slip tolerance is applied to increments over the common time.
levels = {"decision": None, "relaxed": 4., "loose": 2., "control": 1., "tight": .5}


@dataclass
class Path:
    parent: object
    end: object
    fields: dict
    requests: list
    events: list
    pieces: list
    cost: dict


def fingerprint(state):
    """Hash the immutable numerical data in memory, including the clock."""
    digest = sha256()
    for value in vars(state).values():
        digest.update(np.ascontiguousarray(value).tobytes())
    return digest.hexdigest()


def solve(solver, parent, targets):
    """Integrate a private branch, including the remainder after any entry."""
    spec, o = solver.spec, solver.o
    old = parent
    pending = np.zeros(o.nx, bool)
    start = recover(solver, parent)
    events, pieces = [], []
    original = fingerprint(parent)
    wall, cpu = perf_counter(), process_time()
    calls, corrections = solver.calls, solver.corrections
    probes = 0
    for t in targets:
        while old.time < t:
            pair, high, entries, search = attempt(solver, old, pending, t)
            mid, end = pair[:2]
            assert old.time < end.time <= t
            probes += len(search)
            added = (old.theta == 0) & (end.theta > 0)
            assert np.array_equal(added, pending[o.x.cell])
            assert np.all(end.birth[added] == old.time)
            rows, work, fields = audit(spec, solver, old, start, mid, end)
            for row in rows:
                assert all({**row, **work}[key] < limit for key, limit in prior.bounds.items())
                assert row["min_C"] > 0 and work["wall"] == 0
            grant = np.zeros(o.nx, bool)
            if entries:
                assert not pending.any() and end.time < t
                grant[[r["column"] for r in entries]] = True
                events.append((end.time, tuple(np.flatnonzero(grant))))
                assert len(events) <= 4
            else:
                assert end.time == t
            pieces.append((old, mid, end, rows, work, high, entries, search, grant))
            pending, old, start = grant, end, fields
    assert not pending.any() and old.time == targets[-1]
    assert fingerprint(parent) == original
    pairs = (solver.calls-calls)//2
    assert pairs == len(pieces)+probes+len(events)
    cost = dict(pairs=pairs, corrections=solver.corrections-corrections, probes=probes,
                grants=len(events), pieces=len(pieces), wall=perf_counter()-wall, cpu=process_time()-cpu)
    return Path(parent, old, start, targets, events, pieces, cost)


def indicator(o, coarse, fine, scale):
    """Compare endpoints on the intersection of the physical material sets."""
    a, b = coarse.end, fine.end
    assert coarse.parent is fine.parent and a.time == b.time
    same = (np.array_equal(a.theta > 0, b.theta > 0) and
            [group for t, group in coarse.events] == [group for t, group in fine.events])
    dt = max((abs(i[0]-j[0]) for i, j in zip(coarse.events, fine.events)), default=0.)
    # On a virgin column the entire surface increment is the face coupling.
    # Check every such column and both of its neighbors, including the
    # original unformed rows that became active during this comparison.
    row_column = np.arange(len(o.mass))//9 % o.nx
    unformed = ~columns(coarse.parent.d, o)
    adjacent = unformed.copy()
    adjacent[1:] |= unformed[:-1]
    adjacent[:-1] |= unformed[1:]
    front = o.allowed & adjacent[row_column]
    virgin = o.allowed & unformed[row_column]
    live = (a.theta > 0) & (b.theta > 0)
    spring = live[o.station]
    phase = peak((a.d-b.d)[front])
    tau = peak((coarse.fields["tau"]-fine.fields["tau"])[spring])
    surface = (coarse.fields["surface"]-fine.fields["surface"])/o.mass
    residual = (coarse.fields["phase"]-fine.fields["phase"])/o.mass
    face, row = peak(surface[virgin]), peak(residual[virgin])
    common_virgin = virgin & ~(columns(a.d, o) | columns(b.d, o))[row_column]
    margin = min((fine.fields["phase"]/o.mass)[common_virgin])
    # The slip floor is 2 pm at the central setting.
    change = abs((b.slip-a.slip)[live])
    allowance = np.maximum(2.e-12, .01*abs((b.slip-coarse.parent.slip)[live]))
    slip = peak(change/allowance)
    mask = sum((a.d == coarse.pieces[-1][1].d) != (b.d == fine.pieces[-1][1].d))
    error = max(dt/5.e-10, phase/1.e-6, face/2.e-4, row/2.e-4, tau/1.e5, slip)
    ratio = error/scale if scale else 0.
    # A change comparable to the remaining positive margin can hide a crossing.
    nearby = bool(coarse.events or fine.events or margin <= 2*row)
    return dict(same=int(same), timing=dt, phase=phase, face=face, reaction=row, spring=tau,
                slip=peak(change), slip_ratio=slip, masks=mask, margin=margin, nearby=int(nearby),
                estimate=error, ratio=ratio, passed=int(same and ratio <= 1.))


def run(case, policy):
    spec, parent, _, nominal = independent(case)
    folder = root/"windows"/(case+"-"+policy)
    folder.mkdir(parents=True)
    solver = full_plane(spec)
    scale = levels[policy]
    initial = parent
    branches, tests, steps, accepted, requested = [], [], [], [], []
    left, depth = float(parent.time), 0
    wall, cpu = perf_counter(), process_time()
    for right in nominal:
        # Integer dyadic bins avoid accumulating time roundoff after recovery.
        tick = 0
        while tick < 2**depth:
            assert depth <= 9 and len(branches) <= 1200, "bounded controller exhausted"
            start = float(parent.time)
            stop = left+(right-left)*((tick+1)/2**depth)
            assert start == left+(right-left)*(tick/2**depth)
            decision = len(tests)+1
            paths = []
            for n in (1, 2, 4):
                grid = [start+(stop-start)*(i/n) for i in range(1, n+1)]
                path = solve(solver, parent, grid)
                paths.append(path)
                branches.append(dict(decision=decision, start=start, end=stop, n=n, depth=depth,
                                     low=path.events[0][0] if path.events else "", selected=0, **path.cost))
                if n == 1:
                    continue
                values = indicator(solver.o, paths[-2], path, scale)
                tests.append(dict(decision=decision, start=start, end=stop, n=n, depth=depth, **values))
                if n == 2 and values["same"] and values["nearby"]:
                    continue
                break
            passed = all(r["passed"] for r in tests if r["decision"] == decision)
            print(case, policy, start*1.e6, stop*1.e6, depth, n, passed,
                  values["estimate"], values["spring"], values["slip_ratio"], flush=True)
            if not passed:
                depth += 1
                tick *= 2
            else:
                branches[-1]["selected"] = 1
                requested.extend(path.requests)
                accepted.extend(path.pieces)
                parent = path.end
                tick += 1
                if depth and tick % 2 == 0 and not values["nearby"] and values["ratio"] <= .25:
                    tick //= 2
                    depth -= 1
            prior.save(folder/"trials.csv", branches)
            prior.save(folder/"tests.csv", tests)
        left = right

    assert set(nominal) <= set(requested)
    np.savetxt(folder/"partition.txt", requested, fmt="%.17g")
    queue = requested.copy()
    loading.snapshot(folder/"start.npz", spec, initial, initial, initial, np.zeros(solver.o.nx, bool), queue)
    events, probes = [], []
    for j, (old, mid, end, rows, work, high, entries, search, pending) in enumerate(accepted, 1):
        if high:
            loading.snapshot(folder/f"high{j:04d}.npz", spec, old, *high[:2], pending*False, queue[1:])
            events.extend(dict(step=j, **r) for r in entries)
            probes.extend(dict(step=j, **r) for r in search)
        else:
            assert end.time == queue.pop(0)
        loading.snapshot(folder/f"step{j:04d}.npz", spec, old, mid, end, pending, queue)
        steps.extend(dict(step=j, **row, **work) for row in rows)
    assert not queue
    for key, records in (("audit", steps), ("events", events), ("probes", probes)):
        prior.save(folder/(key+".csv"), records)
    prior.save(folder/"cost.csv", [dict(step=len(accepted), time=parent.time, retries=0,
               probes=sum(r["probes"] for r in branches), corrections=solver.corrections,
               cpu=process_time()-cpu, wall=perf_counter()-wall)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=ends_us)
    parser.add_argument("policies", nargs="+", choices=levels)
    args = parser.parse_args()
    for policy in args.policies:
        run(args.case, policy)
