"""Stationary 18D histories. Time in seconds throughout the stepping loop."""
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys
import time

import numpy as np

prior = Path(__file__).resolve().parents[1]/"directional-seed-growth"
sys.path.insert(0, str(prior))
from hold import (Plane, State, Dc, audit, peak, reconstruct, bracket, minimum, columns,
                  argument, read, save, same)
from linear import Bordered
from slab import radius, seed
from coupled import b, G


@dataclass(frozen=True)
class Case:
    ramp_us: int
    grid: int = 3
    peak_MPa: int = 82
    pressure_MPa: int = 6
    refinement: int = 1
    width: int = 6
    height: int = 4
    shift: int = 0
    length: int = 0
    hold_us: int = 32

    @property
    def name(self):
        return "-".join(str(v) for v in vars(self).values())

    @classmethod
    def parse(cls, name):
        return cls(*map(int, name.split("-")))

    @property
    def identity(self):
        return json.dumps(dict(**asdict(self), radius_ell=radius, peak_phase=seed,
                               schedule="linear-18D"), sort_keys=True)

    def plane(self):
        return Plane(self.grid, self.shift, self.width, self.height, self.length)

    @property
    def T(self):
        return self.ramp_us*1.e-6

    def shear(self, t):
        return self.peak_MPa*1.e6*min(1., t/self.T)

    def targets(self):
        """Nested ramp and hold grids, never crossing the corner on a trial."""
        level = self.refinement
        T = self.ramp_us
        if T in (8, 80):
            n = (64 if T == 8 else 320)*level
            for j in range(n):
                parts = 8 if self.peak_MPa*j/n < 7. else 1
                for k in range(1, parts+1):
                    yield (j+k/parts)*self.T/n
        else:
            end_slow = 7*T/self.peak_MPa
            # Use the same breakpoints under refinement, including 7 MPa.
            for left, right, cap in ((0, .25, 4), (.25, .5, 4), (.5, .75, 2),
                                     (.75, .875, 1), (.875, .9375, .5), (.9375, 1., .25)):
                x = left*T
                if x < end_slow:
                    y = min(end_slow, right*T)
                    yield from np.linspace(x, y, int(np.ceil((y-x)*4))*level+1)[1:]*1.e-6
                    x = y
                n = int(np.ceil((right*T-x)/cap))*level
                yield from np.linspace(x, right*T, n+1)[1:]*1.e-6
        per_us = (8 if T == 8 else 4)*level
        for j in range(1, self.hold_us*per_us+1):
            yield (T+j/per_us)*1.e-6


def history(root, case):
    """Use a verified prefix plus retry suffix when a numerical gate required recovery."""
    recovered = root/"recovered"/case.name
    return recovered if (recovered/"cost.csv").exists() else root/"work"/case.name


def snapshot(path, case, parent, mid, end, release, queue):
    """Write both physical stages, bound guesses and the remaining targets atomically."""
    fields = {prefix+key: v for prefix, state in (("m", mid), ("e", end))
              for key, v in vars(state).items()}
    with path.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(stream, **fields, case=case.identity, next_release=release,
                            queue=queue, bound_mid=mid.d == parent.d, bound_end=end.d == mid.d)
    path.with_suffix(".tmp").replace(path)


def restore(case, file):
    with np.load(file) as data:
        if str(data["case"]) != case.identity:
            raise ValueError("checkpoint case mismatch")
        release, queue = data["next_release"], data["queue"].tolist()
    state = read(file)[1]
    assert abs(state.shear-case.shear(state.time)) < 1.e-6
    assert np.all(np.diff([state.time, *queue]) > 0)
    return state, release, queue


def excursions(N, old, mid, end):
    x, y, z = (argument(N, state) for state in (old, mid, end))
    path = abs(x-y)+abs(y-z)
    # Distinguish an inverse-law excursion on a measurable moving
    # station from the jump in the diagnostic when a new clock starts.
    moving = (old.theta > 0) & (abs(mid.V)*(end.time-old.time) >= 1.e-9)
    return dict(excursion=peak(path), moving=peak(path[moving]),
                ratio_age=peak(mid.V)*(end.time-old.time)/(2*Dc))


def check_increment(case, N, old, mid, end):
    rates = excursions(N, old, mid, end)
    if rates["ratio_age"] > .43:
        raise ArithmeticError("age increment")
    if (end.time-old.time > .250001e-6/case.refinement and rates["moving"] > 1.):
        raise ArithmeticError("moving station excursion")
    return rates


def diagnose_stop(o, solver, mid, end):
    for state in (mid, end):
        fields = reconstruct(o, state)
        margin = min(fields["phase"][~o.allowed])/o.scale
        weak = peak(o.integral(fields["H"]))*solver.N*b/(G*Dc)
        layer = state.d.reshape(o.shape)
        if margin <= 0 or weak >= 1 or layer[-1].any() or layer[:, -1].any():
            return dict(stage=state.time, wall_margin=margin, weak=weak,
                        row=np.argmin(np.where(o.allowed, np.inf, fields["phase"])),
                        cause="wall" if margin <= 0 else "weak" if weak >= 1 else "layer")
    return dict(cause="physical audit")


def advance(case, folder, o, old, release, queue, split_first=False):
    """Queue includes the original target until it has been reached."""
    folder.mkdir(parents=True)
    solver = Bordered(o, case.pressure_MPa)
    start = reconstruct(o, old)
    events, retries, rows = [], [], []
    wall, cpu = time.perf_counter(), time.process_time()
    snapshot(folder/"start.npz", case, old, old, old, release, queue)

    def flush():
        if rows:
            save(folder/"audit.csv", rows)
        save(folder/"cost.csv", [dict(accepted=len(rows)//2, entries=len(events), retries=len(retries),
                                     stages=solver.calls, corrections=solver.corrections,
                                     cpu=time.process_time()-cpu, wall=time.perf_counter()-wall)])

    while queue:
        step, clock = len(rows)//2+1, queue[0]
        assert not old.time < case.T < clock
        pending = np.zeros(o.nx, bool)
        proposal = crossing = None
        try:
            proposal = solver.trial(old, clock, case.shear(clock), release)
            mid, end, rm, re = proposal
            if split_first and release.any():
                split_first = False
                raise ArithmeticError("outgoing restart test")
            assert np.all(columns(mid.d, o)[release])
            rates = check_increment(case, solver.N, old, mid, end)
            left, right = minimum(o, mid, rm)[1], minimum(o, end, re)[1]
            if min(left, right) < -o.tol/o.scale:
                if release.any() or right >= -o.tol/o.scale:
                    raise ArithmeticError("separate entries")
                lo, hi, row, probes = bracket(solver, old, end, proposal)
                if minimum(o, lo[0], lo[2])[1] < -o.tol/o.scale:
                    raise ArithmeticError("earlier midpoint entry")
                col = np.unravel_index(row, o.shape)[1]
                pending[col] = True
                mid, end = lo[:2]
                rates = check_increment(case, solver.N, old, mid, end)
                crossing = dict(step=step, row=row, column=col, lo=end.time, hi=hi[1].time,
                                proposed=clock, probes=probes)
                snapshot(folder/f"high{step}.npz", case, old, *hi[:2], release, queue[1:])
        except (ArithmeticError, RuntimeError) as exc:
            count = len(retries)
            if proposal is not None:
                snapshot(folder/f"retry{count}.npz", case, old, *proposal[:2], release, queue[1:])
            retries.append(dict(step=step, old=old.time, clock=clock, pending=release.any(),
                                cause=str(exc)))
            save(folder/"retries.csv", retries)
            if clock-old.time < 1.e-13:
                snapshot(folder/"failed_parent.npz", case, old, old, old, release, queue)
                save(folder/"stop.csv", [retries[-1]])
                flush()
                raise
            queue.insert(0, old.time+.5*(clock-old.time))
            snapshot(folder/f"split{count}.npz", case, old, old, old, release, queue)
            continue

        try:
            checks, energy, final = audit(o, solver, old, start, mid, end)
        except AssertionError:
            snapshot(folder/"failed_parent.npz", case, old, old, old, release, queue)
            snapshot(folder/"failed.npz", case, old, mid, end, pending, queue[1:])
            stop = diagnose_stop(o, solver, mid, end)
            save(folder/"stop.csv", [stop])
            flush()
            print(stop, flush=True)
            if stop["cause"] == "physical audit":
                raise
            return
        if crossing is None:
            queue.pop(0)
        else:
            events.append(crossing)
            save(folder/"events.csv", events)
            print(crossing, flush=True)
        snapshot(folder/f"step{step:04d}.npz", case, old, mid, end, pending, queue)
        for check, state in zip(checks, (mid, end)):
            rows.append(dict(clock=state.time, dt=end.time-old.time, **check, **energy, **rates))
        old, start, release = end, final, pending
        if step % 100 == 0 or not queue:
            print(step, old.time*1.e6, max(old.travel)*1.e6, solver.corrections,
                  time.process_time()-cpu, flush=True)
            flush()
    assert not release.any()


def main(root, case, restart=None):
    o = case.plane()
    if restart:
        state = restore(case, restart)
    else:
        queue = list(case.targets())
        assert queue.count(case.T) == 1 and min(np.diff(queue)) > 0
        state = State.initial(o), np.zeros(o.nx, bool), queue
    advance(case, root/case.name, o, *state)


if __name__ == "__main__":
    assert __debug__
    main(Path(sys.argv[1]), Case.parse(sys.argv[2]), *sys.argv[3:])
