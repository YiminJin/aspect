"""Read the matched stationary histories and independently accumulate the age components."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import sys
import time

import numpy as np

prior = Path(__file__).resolve().parents[1]/"loading-timescale"
sys.path.insert(0, str(prior))
from loading import (Case, State, Bordered, audit, history, reconstruct, read, same, save,
                     peak, Dc, G, excursions, columns, restore)
from hold import ell, wide, table
from snapshot_fields import previous

archive = {r["case"]: r for r in table(prior/"data/checks.csv")}


@dataclass
class Runs:
    root: Path
    loading: Path
    parents: Path
    extended: Path

    def output(self, case):
        return self.root/"checks"/case.name

    def steps(self, case, o):
        """Use 18B+18C only for the 8 µs cases identified as legacy by 18D."""
        ref = archive.get(case.name)
        if ref and int(ref["legacy"]):
            return None, previous(case, o, self.parents, self.extended)
        root = self.loading if ref else self.root
        folder = history(root, case)
        first = folder/"start.npz"
        if not first.exists():  # joined continuation
            first = root/"work"/case.name/"start.npz"
        old, release, queue = restore(case, first)
        assert same(old, State.initial(o)) and not release.any() and queue == list(case.targets())
        return folder, sorted(folder.glob("step*.npz"))


def age_parts(L, Q, speed, elapsed, formed):
    """Surviving unit birth and subsequent unit aging source, measured in seconds."""
    travel = L+np.abs(speed)*elapsed
    z = np.abs(speed)*elapsed/Dc
    factor = np.exp(-z)
    source = Q*factor+elapsed*np.divide(-np.expm1(-z), z, out=np.ones_like(z), where=z != 0)
    return travel, np.where(formed, np.exp(-travel/Dc), 0.), np.where(formed, source, 0.)


def test_clock():
    # One rest interval and two equal, opposed slip increments.
    speed = np.array([0., 1., 0.], dtype=wide)
    formed = np.array([True, True, False])
    L = Q = np.zeros(3, wide)
    for v in (speed, -speed):
        L, B, Q = age_parts(L, Q, v, .25*Dc, formed)
    assert Q[0] == .5*Dc and Q[2] == B[2] == 0
    assert abs(B[1]-np.exp(-.5)) < 1.e-15 and abs(Q[1]-Dc*(1-np.exp(-.5))) < 1.e-20
    assert abs(B[1]-1.) > .39  # signed net slip would give one


def certify(runs, case):
    """Recheck the native rows before reduction. Save Q as observer data only."""
    assert case.peak_MPa == 82 and case.pressure_MPa == 6 and not case.length
    assert case.ramp_us in (8, 800) and case.hold_us == 32
    start = time.process_time()
    o = case.plane()
    solver = Bordered(o, case.pressure_MPa)
    out = runs.output(case)
    out.mkdir(exist_ok=True, parents=True)
    folder, paths = runs.steps(case, o)
    assert paths
    old = State.initial(o)
    before = reconstruct(o, old)
    assert o.violation(old.d, o.core, before["phase"]) < o.tol
    assert np.array_equal(old.theta, np.repeat(o.initial, 8))
    L = np.zeros(o.ns, wide)
    Q = np.zeros((len(paths)+1, o.ns), wide)
    stages, endpoints = [], []
    digest = sha256()
    n_births = reversed_steps = 0
    for j, path in enumerate(paths, 1):
        digest.update(sha256(path.read_bytes()).digest())
        if folder:
            with np.load(path) as data:
                assert data["case"].item() == case.identity
                assert np.all(np.diff(np.r_[float(data["etime"]), data["queue"]]) > 0)
        mid, end = read(path)
        dt = end.time-old.time
        assert dt > 0 and abs(mid.time-old.time-.5*dt) < 1.e-17
        assert not old.time < case.T-1.e-16 < end.time-1.e-16
        checks, work, fields = audit(o, solver, old, before, mid, end)
        rates = excursions(solver.N, old, mid, end)
        assert rates["ratio_age"] <= .43
        if dt > .250001e-6/case.refinement:
            assert rates["moving"] <= 1.
        new = (mid.theta > 0) & (old.theta == 0)
        if new.any():
            n_births += 1
            assert new.sum() == 8 and new.reshape(-1, 8).all(axis=1).sum() == 1
        reversed_steps += int((mid.V < 0).any())
        for state, elapsed, row in zip((mid, end), (.5*dt, dt), checks):
            assert abs(state.shear-case.shear(state.time)) < 1.e-6
            assert row["islands"] == row["wall_phase"] == 0
            live = state.theta > 0
            travel, birth, source = age_parts(L, Q[j-1], mid.V, elapsed, live)
            error = birth+source-state.theta
            assert peak(error) < 1.e-13 and peak(travel-state.travel) < 1.e-15
            stages.append(dict(**row, **rates, dt=dt, clock_error=peak(error),
                               clock_relative=peak(error[live]/state.theta[live]),
                               absolute_path_error=peak(travel-state.travel),
                               identity=work["identity"]))
        Q[j] = source
        L = travel
        endpoints.append(dict(time=end.time, shear=end.shear, U=end.slip[0], dt=dt,
                              bulk=fields["bulk"], spring=fields["spring"],
                              fracture=fields["fracture"], **work))
        old, before = end, fields
    stopped = abs(old.time-case.T-case.hold_us*1.e-6) > 1.e-16
    assert stopped == bool(folder and (folder/"stop.csv").exists())
    if folder:
        summary, = table(folder/"cost.csv")
        assert int(float(summary["accepted"])) == len(paths)
    if case.name in archive:
        ref = archive[case.name]
        assert int(ref["accepted"]) == len(paths) and abs(float(ref["last"])-old.time) < 1.e-15
        assert int(ref["stopped"]) == stopped
    U = np.array([r["U"] for r in endpoints])
    assert np.all(np.diff(U) > 0)
    minima = {"wall_margin", "remote_margin", "mass_min"}
    maxima = {k: (min if k in minima else max)(row[k] for row in stages) for k in stages[0]}
    source = "18BC" if folder is None else "18D" if case.name in archive else "18E"
    np.save(out/"source.npy", Q)
    save(out/"endpoints.csv", endpoints)
    save(out/"audit.csv", [dict(origin=source, case_hash=sha256(case.identity.encode()).hexdigest(),
        digest=digest.hexdigest(), first=sha256(paths[0].read_bytes()).hexdigest(),
        last=sha256(paths[-1].read_bytes()).hexdigest(), steps=len(paths), births=n_births,
        negative_steps=reversed_steps, last_time=old.time, stopped=int(stopped),
        dt_min=min(row["dt"] for row in stages), **maxima, cpu=time.process_time()-start)])
    print(case.name, source, len(paths), old.time, maxima["clock_error"],
          maxima["ratio"], time.process_time()-start, flush=True)


if __name__ == "__main__":
    assert __debug__
    test_clock()
    runs = Runs(*map(Path, sys.argv[1:5]))
    for name in sys.argv[5:]:
        certify(runs, Case.parse(name))
