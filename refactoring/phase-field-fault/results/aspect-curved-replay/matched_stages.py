"""Compare actual stages and full, independently reassembled uncondensed rows."""
import sys
from time import perf_counter, sleep

import numpy as np

from cases import (ActivationPlane, G, base, native, root, write, wide, peak, recover)
from plane import read as native_read
from audit_tr import check_pair, eta, magnitude, keys, tips, energy
from check_entry import checks, compare
from entry_limits import limits
from fe_stream import restore, established
from evolution import gate

all_keys = np.arange(1056, 1316)
work = ("external", "friction", "radiation")
results = root/"results"


def as_trial(pair):
    return pair.mid.s, pair.end.s, pair.mid.rows, pair.end.rows


def rates(o, s, f):
    return np.array([f["resultant"]*(82.e6/8.e-6)/G,
                     o.ds@((s.f-eta*s.V)*s.V), o.ds@(eta*s.V**2)], wide)


def change(o, state, other, f, ids):
    # Difference in the reaction with only newborn forces replaced,
    # evaluated without cancellation against the fracture derivative.
    if not np.any(state.theta[keys]):
        return np.zeros_like(state.d)
    d = (o.N@state.d)[ids]
    tau = f["tau"][ids]
    delta = o.R[ids]*(state.f-other.f)[o.station[ids]]/(1+f["H"][ids])
    Hp = magnitude*(1+3*d)/(1-d)**3
    return -(o.N[ids].T@(o.w[ids]*Hp*delta*(2*tau+delta)/(2*G)))/o.mass


def max_key(values):
    return int(abs(values).argmax())


def differ(o, ids, s, r, u, v, fs, fr, rows, ref_rows):
    assert s.time == r.time and u.time == v.time
    errors = compare(o, s, r, fs, fr)
    errors.update(slip_m=peak(s.slip-r.slip), travel_m=peak(s.travel-r.travel),
                  reaction=peak(rows-ref_rows), normalized=peak((rows-ref_rows)/o.mass),
                  reaction_row=max_key((rows-ref_rows)/o.mass), pressure_node=max_key(
                      o.pressure_nodes(s.u)-o.pressure_nodes(r.u)), phase_row=max_key(s.d-r.d),
                  force_key=max_key(s.f-r.f), speed_key=max_key(s.V-r.V),
                  velocity_gap=s.V[max_key(s.V-r.V)]-r.V[max_key(s.V-r.V)],
                  signed_reversals=np.count_nonzero(s.V*r.V < 0), new_V=peak((s.V-r.V)[keys]),
                  new_f=peak((s.f-r.f)[keys]), power=peak(rates(o,s,fs)-rates(o,r,fr)))
    for label, eps in (("original", 0.), ("mixed", 1.e-4), ("tight", 1.e-5)):
        scale = np.maximum(abs(s.V), abs(r.V))
        scale[keys] = 0.
        use = abs(s.V-r.V)/(1.e-8+eps*scale)
        errors[label] = peak(use)
        errors[label+"_key"] = max_key(use)
    a, b = rows/o.mass, ref_rows/o.mass
    left, right = s.d > u.d, r.d > v.d
    held = o.allowed & ~left & ~right
    opposed = (rows < 0) != (ref_rows < 0)
    errors.update(move=np.count_nonzero(left != right), signs=opposed.sum(),
                  opposed_peak=np.max(np.maximum(abs(a), abs(b))[opposed], initial=0.),
                  held_signs=np.count_nonzero(held & opposed))
    for name, x, y in (("actual", a, b), ("rebuilt", fs["phase"]/o.mass, fr["phase"]/o.mass)):
        low = np.minimum(x, y)
        usage = np.where(held, abs(x-y)/np.where(held & (low > 0), low, 1.), 0.)
        usage[held & (low <= 0)] = np.inf
        errors.update({name:peak(usage), name+"_row":max_key(usage)})
    substitutions = []
    for side, state, other, fields, moving in (("native", s, r, fs, left), ("python", r, s, fr, right)):
        margin = fields["phase"]/o.mass
        delta = change(o, state, other, fields, ids)
        use = o.allowed & ~moving & (delta != 0)
        ratio = np.zeros_like(margin)
        ratio[use & (margin <= 0)] = np.inf
        pos = use & (margin > 0)
        ratio[pos] = abs(delta[pos])/margin[pos]
        errors.update({side+"_sub":peak(ratio), side+"_row":max_key(ratio)})
        substitutions.append(delta)
    return errors, substitutions


def audit_stage(o, name, i, k, native_pair, before, s, f, C, record, ledger, previous):
    side = (native_pair.mid, native_pair.end)[k]
    live = s.theta > 0
    assert np.array_equal(side.lower, before.d == s.d)
    assert np.array_equal(side.keys, np.flatnonzero(live))
    assert s.time == float(ledger[k+1]) and int(ledger[0]) == i
    ratio = o.violation(s.d, before.d, side.rows)
    amounts = ledger[14:17] if not k else ledger[17:20]-previous
    record.update(run=name, step=i, native_ratio=ratio, final_bulk=ledger[6], final_phase=ledger[7],
                  capacity=peak(C[live]/side.C[live]-1),
                  transfer=peak(side.A-f["A"])/max(peak(f["Z"]), 1.e-40),
                  power_W_m=peak(ledger[8+3*k:11+3*k]-rates(o,s,f)),
                  ledger=peak(amounts-np.array([record[key] for key in work])),
                  storage=peak(ledger[20:]-[f[key] for key in energy]) if k else 0.)
    checks(record)
    assert ratio < 1 and ledger[6] < 2.e-18 and ledger[7] < .96 and record["storage"] < limits["energy"]
    return record


def ledger_rows(folder, count, stream):
    """Optionally audit while ASPECT advances. Only consume closed pair files."""
    path = folder/"accepted.txt"
    if not stream:
        rows = np.loadtxt(path, dtype=wide, ndmin=2)
        assert len(rows) == count
        yield from rows
        return
    for step in range(1, count+1):
        # Each following pair is opened after its predecessor closes.
        ready = folder/(f"pair{step+1}.bin" if step < count else "committed.bin")
        deadline = perf_counter()+300
        while not ready.exists():
            if perf_counter()>deadline or "Process " in (folder/"run.log").read_text():
                raise RuntimeError((folder, step, "native pair unavailable"))
            sleep(1)
        yield np.loadtxt(path, dtype=wide, ndmin=2)[step-1]
    assert len(path.read_text().splitlines()) == count


def replay(o, name, stream):
    start = perf_counter()
    ids = np.flatnonzero(np.isin(o.station, keys))
    folder = native/name
    free = name.startswith("free")
    expected = base/name.replace("free", "active")
    count = len(list(expected.glob("pair*.npz")))
    current = native_read(folder/"start.bin", o)
    old = current.end.s
    prior = old
    if (expected/"start.npz").exists():
        prior = restore(expected/"start.npz", o)[0][1]
    for key, value in vars(old).items():
        assert np.array_equal(value, getattr(prior, key))
    left, right = recover(o, old), recover(o, prior)
    previous = np.zeros(3, wide)
    stats, native_audit, independent, detail = [], [], [], []
    assert count > 0
    for i, ledger in enumerate(ledger_rows(folder, count, stream), 1):
        current = native_read(folder/f"pair{i}.bin", o)
        trial = as_trial(current)
        oracle, pending = restore(expected/f"pair{i}.npz", o)
        assert np.array_equal(current.pending, pending)
        if len(pending):
            assert np.array_equal(current.ties, gate(o, trial[1].theta>0, trial[3])[1])
        u, v = old, prior
        native_steps = check_pair(o, old, trial, left)
        python_steps = check_pair(o, prior, oracle, right)
        for k, ((physical, s, C, D, fs), (control, r, _, _, fr)) in enumerate(zip(native_steps, python_steps)):
            native_audit.append(audit_stage(o, name, i, k, current, u, s, fs, C, physical, ledger, previous))
            independent.append(dict(control, run=name, step=i))
            if free and (s.time != r.time or u.time != v.time or old.time != prior.time):
                # Solved, but different stage or integration span. Retain
                # both physical audits without a cross-clock subtraction.
                left, right, u, v = fs, fr, s, r
                continue
            if not free:
                assert np.array_equal(s.birth, r.birth)
            row, changes = differ(o, ids, s, r, u, v, fs, fr, trial[k+2], oracle[k+2])
            row.update(run=name, step=i, stage=k, time=s.time, start=u.time, count=sum(s.theta>0),
                       solves=ledger[5], corrections=ledger[4], pairs=ledger[3])
            for key in (*work, "raw", "numerical", "obstacle", *energy):
                row[key+"_gap"] = abs(physical[key]-control[key])
            for label, state, last, f, margin in (("native",s,u,fs,trial[k+2]),("python",r,v,fr,oracle[k+2])):
                row[label+"_established"] = peak(state.V[established])
                row[label+"_newborn"] = peak(state.V[keys])
                row[label+"_width"] = o.ds@(state.theta>0)
                row[label+"_new_width"] = o.ds[keys]@(state.theta[keys]>0)
                for j in tips:
                    row.update({f"{label}_inc{j}":state.d[j]-last.d[j],
                                f"{label}_r{j}":margin[j]/o.mass[j]})
            stats.append(row)
            # Preserve every row difference, including sub-tolerance signs
            # and substitutions, in lossless per-stage order.
            detail.append(np.stack([*changes, fs["phase"]/o.mass, fr["phase"]/o.mass]))
            left, right, u, v = fs, fr, s, r
        previous = ledger[17:20].copy()
        old, prior = trial[1], oracle[1]
        if i % 10 == 0 or i == count:
            print(name, i, round(perf_counter()-start, 2), "maxV", max(x["speed"] for x in stats),
                  "move", sum(x["move"] for x in stats), "R", max(x["actual"] for x in stats),
                  "new", max(x["new_V"] for x in stats), flush=True)
    results.mkdir(exist_ok=True)
    for label, rows in (("matched", stats), ("audit", native_audit), ("reference", independent)):
        write(results/(name+"_"+label+".csv.gz"), rows)
    np.savez_compressed(results/(name+"_rows.npz"), values=detail)
    assert free or len(stats) == 2*count
    for row in stats:
        checks(row)
        assert row["move"] == row["mask_difference"] == 0
        if max(row[x] for x in ("actual", "rebuilt", "native_sub", "python_sub")) >= .5:
            raise SystemExit(f"Half-margin failure in {name} at {row['time']!r} s.")


if __name__ == "__main__":
    model = ActivationPlane()
    for run in sys.argv[1:]:
        if run != "--stream":
            replay(model, run, "--stream" in sys.argv)
