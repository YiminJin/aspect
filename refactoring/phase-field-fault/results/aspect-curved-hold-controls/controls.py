"""Private equality controls for the 20C.10 hold, SI throughout. One process at a time."""
import argparse
from dataclasses import replace
import resource
from time import perf_counter, process_time
import traceback

import numpy as np

from fork import clock, open_fork, root, modules
from hold_fe import (ActivationPlane, Observations, checkpoint, corner, empty, gate, peak,
                     read, recover, same, save, validate, wide, work, write, G, gamma)
from advance import stage_work
from stages import Coupled, eta
from plane import Mechanics
from fixed_phase import FixedSystem, Frozen
from control_audit import physical, check_pair


class Locked(Coupled):
    """Use the inherited prescribed-inventory return and its full phase-displacement tangent."""
    def evaluate(self, parent, u, d, shear, h, base):
        # h=0 in Mechanics.evaluate selects f=(D-U)/C. It does not freeze point shear.
        assert np.array_equal(base.slip, parent.slip)
        rm, rd, f, _, data = Mechanics.evaluate(self, parent, u, d, shear, 0., base.slip)
        return rm, rd, f, np.zeros_like(f), data


def right_limit(o, start):
    pair, pending, totals, areas = start
    g, n, rg, re = pair
    assert n.time == corner and peak(n.V) > 0
    # Retain the committed pair and all ramp work. Only the outgoing rate changes.
    locked = replace(n, V=np.zeros_like(n.V))
    before = recover(o, locked)
    record, C, D = physical(o, locked, locked, locked, locked, before, before, re, 0., 0, control="C")
    live = C > 0
    f = (D[live]-n.slip[live])/C[live]
    record.update(force_gap=peak(n.f[live]-f), mixed=peak(o.K@n.u-o.B.T@(o.w*before["A"])),
                  left_speed=peak(n.V), right_speed=peak(locked.V), signed_min=min(re[o.allowed]/o.mass[o.allowed]))
    assert record["force_gap"] < 1 and record["mixed"] < 2.e-18 and record["ratio"] < 1
    assert gate(o, live, re)[0] >= 0
    return ((g, locked, rg, re), pending, totals, areas), record


def compare(a, b):
    same(a[0], b[0])
    assert all(np.array_equal(x, y) for x, y in zip(a[1:], b[1:]))


def accept(stream, trial, mode, step, inserted, fork):
    """Check g and e before publishing any history, permission or work."""
    o, n = stream.o, stream.pair[1]
    assert not len(stream.pending) and n.time >= corner
    if mode == "C":
        validate(o, n, trial)
    records = []
    prev = n
    for k, (r, s, C, D, fields) in enumerate(check_pair(o, n, trial, stream.fields, control=mode)):
        live = s.theta > 0
        assert np.array_equal(live, n.theta > 0) and np.all(s.travel >= abs(s.slip)-1.e-15)
        assert np.all((s.f-eta*s.V)*s.V >= 0)
        assert not np.any((s.d > prev.d) & ~o.eligible(live))
        rows = trial[2+k]
        if mode == "B":
            assert np.array_equal(s.d, fork.d) and r["obstacle"] == r["phase_rule"] == 0
        else:
            assert r["friction"] == r["radiation"] == 0
            assert np.array_equal(s.slip, fork.slip)
            assert peak(s.theta[live]-fork.theta[live]-(s.time-corner)) < 1.e-13
            assert r["minimum"] >= 0 and gate(o, live, rows)[0] >= 0
            r.update(raw_ratio=o.violation(s.d, prev.d, rows), delta_u=peak(s.u[:o.nu]-fork.u[:o.nu]),
                     delta_phase=peak(s.d-fork.d), delta_f=peak(s.f-fork.f),
                     delta_local=peak(s.local-fork.local), delta_pressure=peak(o.pressure_nodes(s.u-fork.u)))
        assert s.shear == n.shear == 82.e6 and r["external"] == r["wall_rule"] == 0
        assert np.array_equal(live, C > 0)
        margin = np.where(o.allowed, fields["phase"]/o.mass, np.inf)
        bad = margin < -o.tol/o.mass
        i = int(margin.argmin())
        r.update(step=step, low_in_A=int(inserted and k == 1), min_phase_row=i, min_margin=margin[i],
                 min_raw=fields["phase"][i], negative=bad.sum(), negative_sum=-fields["phase"][bad].sum(),
                 virgin_solved=gate(o, live, rows)[0], resultant=fields["resultant"],
                 max_rate=peak(s.V), moving=sum(s.d > prev.d))
        increase = stage_work([n, *trial[:k+1]], r["dt"])
        assert increase.min() >= 0 and peak(increase@o.ds-[r["friction"], r["radiation"]]) < 1.e-9
        totals = stream.totals+np.array([r[name] for name in work], wide)
        areas = stream.areas+increase
        r.update(wall_total=totals[0], friction_total=totals[1], radiation_total=totals[2])
        values = dict(f=s.f, V=s.V, theta=s.theta, birth=s.birth, slip=s.slip, travel=s.travel,
                      friction=areas[0], radiation=areas[1])
        records.append((r, values))
        prev = s
    for r, values in records:
        stream.rows.append(r)
        stream.stages.append(values)
    stream.pair, stream.fields = trial, fields
    stream.totals, stream.areas = totals, areas


def block(o, folder, mode, incoming, times, extra, initial, solver):
    """Closed blocks are restartable. Preserve failures and leave the parent intact."""
    folder.mkdir(parents=True)
    wall, cpu = perf_counter(), process_time()
    steps, pairs, factors = 0, solver.pairs, solver.corrections
    stream = Observations(o, initial, incoming)
    np.savetxt(folder/"times.txt", times, fmt="%.17g")
    trial = None
    audit = 0.
    try:
        for target in times:
            trial = None
            trial = solver.trial(stream.pair[1], target, stream.pending)
            then = process_time()
            accept(stream, trial, mode, steps+1, target in extra, initial)
            audit += process_time()-then
            steps += 1
    except Exception:
        if trial is not None:
            save(folder/"failed", trial, empty)
        (folder/"failure.txt").write_text(traceback.format_exc())
        raise
    finally:
        stream.store(folder)
        cost = dict(label=folder.parent.name, block=folder.name, time=stream.pair[1].time,
                    steps=steps, pairs=solver.pairs-pairs, corrections=solver.corrections-factors,
                    audit_cpu=audit, cpu=process_time()-cpu, elapsed=perf_counter()-wall,
                    linear=getattr(solver, "max_linear", 0.),
                    KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        write(folder/"cost.csv", [cost])
        print(cost, flush=True)
    end = checkpoint(o, folder)
    compare(end, (stream.pair, stream.pending, stream.totals, stream.areas))
    assert incoming[2][0] == end[2][0]
    (folder/"complete").touch()
    return end


def stationary(o, name, mode):
    start = open_fork(o, name)
    initial = start[0][1]
    incoming, record = right_limit(o, start)
    path = root/"C"/name
    solver = Locked(o)
    times = clock(name, 1)[0][:3]
    if mode == "C":
        path.mkdir(parents=True)
        write(path/"fork.csv", [record])
        one = block(o, path/"01", "C", incoming, times[:1], (), initial, solver)
        end = block(o, path/"02", "C", one, times[1:], (), initial, solver)
    else:
        # Separate invocation. Reopen a complete constrained pair with its own ledger.
        one = checkpoint(o, path/"01")
        state = one[0][1]
        d = state.d.copy()
        i = int(d.argmax())
        d[i] += 1.e-5
        assert d.max() < 1
        u = state.u.copy()
        j = int(abs(u[:o.nu]).argmax())
        u[j] += 1.e-8
        t = float(state.time+gamma*(times[1]-state.time))
        solver.reference_guess = replace(state, time=t, u=u, d=d)
        end = block(o, path/"cold", "C", one, times[1:], (), initial, solver)
        reference = checkpoint(o, path/"02")
        a, b = reference[0][1], end[0][1]
        write(path/"cold.csv", [dict(row=i, dof=j, guess_d=peak(d-state.d), guess_u=peak(u-state.u),
                                     corrections=solver.corrections, final_d=peak(a.d-b.d),
                                     final_u=peak(a.u[:o.nu]-b.u[:o.nu]), final_f=peak(a.f-b.f))])
        assert solver.corrections > 0
    for a, b in zip(end[2:], start[2:]):
        assert np.array_equal(a, b)
    compare(start, open_fork(o, name))


def frozen(o, name, stop):
    incoming = open_fork(o, name)
    initial = incoming[0][1]
    path = root/"B"/name
    path.mkdir(parents=True, exist_ok=True)
    wall, cpu = perf_counter(), process_time()
    fixed = FixedSystem(o, initial)
    record = fixed.relaxed(initial)
    record.update(cpu=process_time()-cpu, elapsed=perf_counter()-wall,
                  KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if (path/"static.csv").exists():
        old, = read(path/"static.csv")
        assert wide(old["available"]) == record["available"]
    else:
        write(path/"static.csv", [record])
    print("Static", record, flush=True)
    solver = Frozen(fixed)
    for j in range(1, stop+1):
        folder = path/f"{j:02}"
        times, extra = clock(name, j)
        if (folder/"complete").exists():
            incoming = checkpoint(o, folder)
            assert incoming[0][1].time == times[-1]
        else:
            incoming = block(o, folder, "B", incoming, times, extra, initial, solver)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["B", "C", "cold"])
    parser.add_argument("name", choices=["coarse", "fine"])
    parser.add_argument("--stop", type=int, choices=range(1, 24), default=23)
    args = parser.parse_args()
    wall, cpu = perf_counter(), process_time()
    plane = ActivationPlane()
    modules()
    if args.mode == "B":
        frozen(plane, args.name, args.stop)
    else:
        stationary(plane, args.name, args.mode)
    print("Total", args.mode, args.name, perf_counter()-wall, process_time()-cpu,
          resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
