"""Retain the Stage 14 free-row, energy and history checks at variable N."""
from pathlib import Path
import sys
import numpy as np

from model import here, ref, Square, F, c, peak
from study import D

# reduced imports add another directory containing a module named compare.
sys.path.insert(0, str(here.parent/"inclined-cut-equilibrium"))
import compare

sys.path.insert(0, str(here.parent/"stationary-cut-integration"))
import verify as audit


def read(a, m, old, cap):
    # Same array layout as Stage 14, with a case-dependent controller cap.
    prefix = str(a.prefix)
    x, z, residual, load, initial, correction = np.fromfile(prefix+"-rows").reshape(6, -1)
    ray, segment, xx, yy, dr, ds, stress, shear, signed, absolute = np.fromfile(prefix+"-samples").reshape(-1, 10).T
    age, slip, travel, v, f, T = np.loadtxt(prefix+"-cuts").T
    assert np.array_equal(ray, m.ray)
    a.geometry = peak(np.c_[xx, yy, dr, ds]-np.c_[m.xy, m.dr, m.ds[m.ray]])
    assert a.geometry < 1.e-14
    a.ratio = a.dt*peak(v)*1.e6
    assert a.veto == (a.ratio > cap)
    inventory = m.integral@(F*(old.stress/ref.r.G+old.shear)-old.shear)
    child = audit.Record(x=x, stress=stress, shear=shear, signed=signed, absolute=absolute,
                         slip=slip, travel=travel, age=age, work=a.cumulative, energy=a.energy)
    trial = audit.Record(z=z, residual=residual, correction=correction, reaction=2*f-inventory*1.e12/c,
                         f=f, v=v, T=T, segment=segment, ds=ds, dr=dr, load=load, initial=initial)
    return trial, child


def check(path):
    n = int(path.name.split("-")[0][1:])
    cap = .25 if "cap25" in path.name else .10
    # Both archived comparison modules slice the free pressure block here.
    audit.nfree = compare.nfree = 2*(2*n-1)**2
    m = Square(n, 8, fields=True)
    old = audit.Record(x=np.zeros(len(m.free)), stress=np.full_like(m.dr, ref.r.prestress),
                       shear=np.full_like(m.dr, ref.r.H*ref.r.prestress/ref.r.G), signed=np.zeros_like(m.dr))
    records, rows, times = [], [], []
    for a in audit.attempts(path):
        trial, child = read(a, m, old, cap)
        row = audit.check_rows(m, a, old, trial, child)
        rows.append(dict(case=path.name, attempt=a.attempt, end=a.end, dt=a.dt, veto=a.veto, ratio=a.ratio,
                         work=a.cumulative, storage=a.energy, external=a.external, **row))
        records.append((a, trial, child))
        if not a.veto:
            times.append(a.end)
            old = child
    ref.table(path/"rows.csv", rows)
    assert all(t in times for t in ref.knots[1:])
    cost = audit.cost(path)
    assert cost["attempts"] == len(records)
    ref.table(path/"cost.csv", [dict(**cost, accepted=len(times), veto=len(records)-len(times),
                                    work=a.cumulative, slip_um=peak(child.slip)*1.e6, storage=a.energy)])
    summary = []
    storage = []
    raw_storage = {}
    for perturb in (False, True):
        replay = compare.Replay(m, perturb)
        errors = []
        for index, (event, trial, child) in enumerate(records):
            error = replay.step(event, trial, child)
            errors.append(error)
            if not perturb:
                storage.append(dict(case=path.name, attempt=index+1, end_D=event.end/D, veto=event.veto,
                                    storage=child.energy, raw_J_m=error["energy_J_m"],
                                    signed_raw_J_m="", shift_J_m=""))
            else:
                storage[index]["with_rows_J_m"] = error["energy_J_m"]
            if not event.veto:
                state = replay.p
                energy = compare.storage(m, m.fields(state), state.traction)
                if not perturb:
                    raw_storage[index] = energy
                else:
                    storage[index]["shift_J_m"] = energy-raw_storage[index]
                    storage[index]["signed_raw_J_m"] = child.energy-raw_storage[index]
                    assert error["energy_J_m"] == abs(energy-child.energy)
        result = audit.maxima(errors)
        del result["attempt"], result["veto"]
        summary.append(dict(case=path.name, **result))
        ref.table(path/"errors.csv", summary)
        print(path.name, perturb, result["displacement_m"], result["stress_Pa"],
              result["work_J_m"], result["energy_J_m"], flush=True)
        if perturb:
            audit.check_budget(result)
        else:
            unperturbed = result
    ref.table(path/"storage.csv", storage)
    # Preserve the stricter Stage 14 screen separately from the 13B
    # propagated-error comparison. Flag any additional quantity immediately.
    try:
        audit.check_budget(unperturbed)
    except AssertionError as failure:
        if failure.args[0][0] != "energy_J_m":
            raise
        print("FAIL raw storage", path.name, unperturbed["energy_J_m"], flush=True)
        # Continue the remaining guards after the failed raw energy check.
        assert max(unperturbed[key] for key in ("pressure_Pa", "end_pressure_Pa",
                                               "f_Pa", "end_f_Pa", "stress_Pa")) < 1.
        assert max(unperturbed["T_s"], unperturbed["age_s"]) < 1.e-7
        assert unperturbed["section_um"] <= 1.e-11
        return False
    return True


if __name__ == "__main__":
    outcomes = [check(Path(case)) for case in sys.argv[1:]]
    if not all(outcomes):
        sys.exit(2)  # All replays finished. Raw storage screen failed.
