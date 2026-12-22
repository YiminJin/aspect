"""Read-only independent checks on the retained histories. No FE or campaign imports."""
import csv
import gzip
import os
from pathlib import Path
import resource
from time import perf_counter, process_time

import numpy as np

out = Path(os.environ["t"])
archive = Path(__file__).resolve().parents[1]
tables = out/"tables"
real = np.longdouble
gamma = 2-np.sqrt(real(2))
eta = real(4203173.4)


def read(path):
    with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as f:
        return list(csv.DictReader(f))


def peak(a):
    return abs(a).max(initial=0.)


def arclength():
    rows = read(tables/"grid.csv")
    x, ds = [np.array([real(r[k]) for r in rows]) for k in ("x_m", "ds_m")]
    # Reconstruct each physical panel from abscissae alone. Independent Gauss weights.
    nodes = {n: np.polynomial.legendre.leggauss(n) for n in (6, 8)}
    expected = np.zeros_like(ds)
    i, left = 0, -.375
    while i < len(x):
        curved = .09375 < abs(x[i]) < .25
        n = 6 if curved else 8
        q, w = nodes[n]
        half = (x[i+n-1]-x[i])/(q[-1]-q[0])
        panel = x[i:i+n]
        assert peak(panel-left-(1+q)*half) < 1.e-14 and half > 0
        a = np.clip((abs(panel)-.09375)/.15625, 0, 1)
        slope = 1.28*a*a*(1-a)**2
        expected[i:i+n] = w*half*np.sqrt(1+slope**2)
        left = panel[0]+half*(1-q[0])
        i += n
    assert abs(left-.375) < 1.e-14 and peak(expected-ds) < 1.e-16
    print("Sections, total length, max ds error (m)", len(x), expected.sum(), peak(expected-ds))
    return x, expected


def decode(file, name):
    if name in file:
        return file[name]
    if name == "travel" and "identical_travel" in file:
        return decode(file, "slip")
    key = next(k for k in file if k.startswith(name+"_"))
    data = file[key].transpose(1, 2, 0).copy()
    if key.endswith("paired80"):
        m = data.shape[1]//2
        data[:, :m] ^= data[:, -m:][:, ::-1]
    return np.pad(data, ((0, 0), (0, 0), (0, 6))).view(real)[:, :, 0]


def review(label, mode, x, w, rows, energy):
    prior = archive/"aspect-curved-spread/data"
    folder = (archive/"aspect-curved-hold/data" if mode == "A" else out/"B")/label
    with np.load(prior/"states"/label/"45/end.npz") as f:
        U, V, force, age, travel, birth = [f["e"+k] for k in ("slip", "V", "f", "theta", "travel", "birth")]
        d = f["ed"]
        t = float(f["etime"])
    with np.load(prior/"blocks"/label/"45/ledger.npz") as f:
        areas = f["areas"]
    U0, area0 = U.copy(), areas.copy()
    old = age > 0
    assert t == 8.e-6 and np.array_equal(birth == 0, abs(x) < 1/12)
    assert np.all(V[old] > 0)
    groups = dict(seed=birth == 0, flat=(abs(x) >= 1/12) & (abs(x) < .09375),
                  left=old & (x < -.09375), right=old & (x > .09375),
                  bends=old & (abs(x) > .09375), old=old)
    if mode == "A":
        # Include the length of future births in the denominator from the start.
        final = np.zeros_like(old)
        with np.load(folder/"23/history.npz") as last:
            final[last["keys"]] = decode(last, "theta")[-1] > 0
        later = final & ~old
        groups.update(all=final, new=later, new_left=later & (x < 0), new_right=later & (x > 0))
    else:
        static, = read(folder/"static.csv")
        limit = real(static["initial"])-real(static["relaxed"])
        assert abs(limit-real(static["half_work"])) < 1.e-9
    maxima = np.zeros(8, real)
    gap, excess = np.inf, -np.inf
    count = 0
    for index in range(1, 24):
        path = folder/f"{index:02}"
        with np.load(path/"history.npz") as f:
            keys, time = f["keys"], f["time"]
            values = {k: decode(f, k) for k in ("V", "f", "theta", "slip", "travel", "friction", "radiation")}
        if mode == "B":
            assert np.array_equal(keys, np.flatnonzero(old))
            with np.load(path/"end.npz") as f:
                assert np.array_equal(f["ed"], d) and np.array_equal(f["md"], d)
                assert np.array_equal(f["ebirth"], birth) and not len(f["pending"])
        for i in range(0, len(time), 2):
            dt = time[i+1]-t
            assert dt > 0 and time[i] == float(t+gamma*dt)
            start = [V[keys], force[keys], np.where(age[keys]==0, real(1.), age[keys])]
            speeds = np.vstack((start[0], values["V"][i:i+2]))
            forces = np.vstack((start[1], values["f"][i:i+2]))
            ages = np.vstack((start[2], values["theta"][i:i+2]))
            # Integrate by an independent trapezoid followed by the BDF extrapolation.
            def increment(function):
                g = dt*gamma*(function[0]+function[1])/2
                e = g/(gamma*(2-gamma))+dt*(1-gamma)/(2-gamma)*function[2]
                return np.stack([g, e])
            du = increment(speeds)
            dl = increment(abs(speeds))
            da = increment(1-abs(speeds)*ages/real(1.e-6))
            df = increment((forces-eta*speeds)*speeds)
            dr = increment(eta*speeds**2)
            live = ages[1:] > 0
            assert np.array_equal(live[0], live[1])
            uu = U[keys]+du
            yy = travel[keys]+dl
            theta = np.where(live, start[2]+da, 0)
            ff = areas[0, keys]+df
            rr = areas[1, keys]+dr
            error = [peak(uu-values["slip"][i:i+2]), peak(yy-values["travel"][i:i+2]),
                     peak(theta-values["theta"][i:i+2]), peak(ff-values["friction"][i:i+2]),
                     peak(rr-values["radiation"][i:i+2])]
            maxima[:5] = np.maximum(maxima[:5], error)
            for j, s in enumerate(time[i:i+2]):
                count += 1
                local = ff[j]+rr[j]-area0[:, keys].sum(axis=0)
                fresh = uu[j]-U0[keys]
                for part, mask in groups.items():
                    p = mask[keys]
                    row = rows[label, mode, s, part]
                    loss = w[keys[p]]@local[p]
                    maxima[5] = max(maxima[5], abs(loss-real(row["loss_J_m"])))
                    length = w[mask].sum()
                    assert abs(length-real(row["length_m"])) < 1.e-15
                    assert abs(w[keys[p & live[j]]].sum()-real(row["active_m"])) < 1.e-15
                    mean = (w[keys[p]]@fresh[p])/length
                    maxima[6] = max(maxima[6], abs(mean-real(row["mean_um"])*1.e-6))
                    maxima[7] = max(maxima[7], abs(peak(speeds[j+1, p])-real(row["peak_m_s"])))
                entry = energy[label, mode, s]
                assert abs(w[keys]@local-real(entry["loss"])) < 1.e-9
                if mode == "B":
                    if count == 1:
                        # Replay the failed grouping check from the first table reduction.
                        mask = old[keys] & (abs(x[keys]) > .09375)
                        wrong = w[keys[mask]]@local[mask]
                        assert abs(wrong-real(entry["loss"])) > 1.e-3
                        print("First g, bends alone vs whole specimen (J/m)", wrong, entry["loss"])
                    remaining = limit-real(entry["release"])+real(entry["spring"])
                    overshoot = real(entry["loss"])-limit
                    assert abs(remaining+overshoot+real(entry["residual"])) < 1.e-9
                    assert overshoot <= abs(real(entry["residual"]))+1.e-9 and remaining > -1.e-9
                    gap, excess = min(gap, remaining), max(excess, overshoot)
            U[keys], travel[keys], age[keys] = uu[1], yy[1], theta[1]
            areas[0, keys], areas[1, keys] = ff[1], rr[1]
            V[keys], force[keys] = speeds[-1], forces[-1]
            t = float(time[i+1])
    print(label, mode, count, "stages. Max |errors| U, travel, age, friction, radiation, loss, mean U, speed", maxima)
    if mode == "B":
        print("Min remaining, largest loss minus available (J/m)", gap, excess)
    assert (maxima < [1.e-15, 1.e-15, 1.e-13, 1.e-9, 1.e-9, 1.e-9, 1.e-15, 1.e-13]).all()
    assert t == 44.e-6
    return old, age > 0


def locked(label):
    prior = archive/"aspect-curved-spread/data"
    path = out/"C"/label
    with np.load(prior/"states"/label/"45/end.npz") as f:
        initial = {name: f["e"+name] for name in ("time", "d", "u", "slip", "theta", "travel", "f")}
    for block in ("01", "02", "cold"):
        with np.load(path/block/"ledger.npz") as a, np.load(prior/"blocks"/label/"45/ledger.npz") as b:
            assert all(np.array_equal(a[k], b[k]) for k in ("totals", "areas"))
        with np.load(path/block/"end.npz") as f:
            for stage in ("m", "e"):
                live = initial["theta"] > 0
                then = f[stage+"time"]-initial["time"]
                assert not f[stage+"V"].any()
                assert all(np.array_equal(f[stage+k], initial[k]) for k in ("slip", "travel"))
                assert peak(f[stage+"theta"]-initial["theta"]-then*live) < 1.e-13
                assert peak(f[stage+"d"]-initial["d"]) < 1.e-10
                assert peak(f[stage+"f"]-initial["f"]) < 1
                assert peak(f[stage+"u"]-initial["u"]) < 1.e-10
    print(label, "locked warm and cold, unchanged inventory and ledger")


if __name__ == "__main__":
    then, cpu = perf_counter(), process_time()
    x, w = arclength()
    rows = {(r["clock"], r["mode"], float(r["seconds"]), r["part"]): r for r in read(tables/"series.csv.gz")}
    energy = {(r["clock"], r["mode"], float(r["seconds"])): r for r in read(tables/"budget.csv.gz")}
    original, final = None, None
    for label in ("coarse", "fine"):
        start, end = review(label, "A", x, w, rows, energy)
        if original is not None:
            assert np.array_equal(start, original) and np.array_equal(end, final)
        original, final = start, end
        start, end = review(label, "B", x, w, rows, energy)
        assert np.array_equal(start, original) and np.array_equal(end, original)
        locked(label)
    print("Review", perf_counter()-then, process_time()-cpu, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
