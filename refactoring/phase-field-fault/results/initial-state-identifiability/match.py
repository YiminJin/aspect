"""Choose offsets with strip travel alone. Do not load withheld observations."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

from hypotheses import root, previous, case, history, digest, equal, Experiment, native, loading
from strip import station_average
from native import table, save, ell

data = root/"data"


def fingerprint(spec, source, written, files):
    """Certify the native input, including old unit controls with 18E identities."""
    def identity(x):
        return sha256(x.identity.encode()).hexdigest()
    summary = dict(case=spec.name, native=written.name, identity=identity(spec),
                   written=identity(written), steps=len(files), digest=digest(files))
    if written != spec:
        old = Experiment(**vars(spec.control), birth_age=spec.birth_age)
        ref, = [r for r in table(previous/"data/audit.csv") if r["case"] == old.name]
        assert ref["case_hash"] == identity(old) and ref["digest"] == summary["digest"]
        assert int(float(ref["accepted"])) == len(files) and not int(ref["stopped"])
        if written != old:
            assert written == spec.control and int(ref["reused"]) and spec.birth_age == 1.
            original, = [r for r in table(previous.parent/"front-and-walls/data/audit.csv")
                         if r["case"] == written.name]
            assert original["case_hash"] == identity(written) and original["digest"] == summary["digest"]
    assert not (source/"stop.csv").exists()
    return summary


def strip_increment(spec):
    source, written = history(spec)
    files = sorted(source.glob("step*.npz"))
    meta = fingerprint(spec, source, written, files)
    op = spec.plane()
    weights, points, rule = station_average(op.s, 2*ell, 2.5*ell)
    old_u, old_l = 0., np.zeros_like(weights)
    samples = {}
    for path in files:
        with np.load(path) as raw:
            assert raw["case"].item() == written.identity
            u, travel = raw["eslip"][0], raw["etravel"]
            assert u > old_u
            for level in (60,70):
                target = level*1.e-6
                if old_u < target <= u:
                    assert raw["etime"] > spec.T and level not in samples
                    f = (target-old_u)/(u-old_u)
                    L = (1-f)*old_l+f*travel
                    samples[level] = weights@L
                    assert abs(samples[level]-rule@np.interp(points,op.s,L.astype(float))) < 1.e-16
            old_u, old_l = u, travel
    if not samples.keys() == {60,70}:
        raise ValueError((spec.name, "unavailable strip crossing", samples.keys()))
    M = float(samples[70]-samples[60])
    if written != spec:
        ref, = [r for r in table(previous/"data/increments.csv")
                if r["case"] == Experiment(**vars(spec.control), birth_age=spec.birth_age).name]
        assert abs(M-float(ref["mean"])) < 1.e-16
    return dict(**meta, lower=samples[60], upper=samples[70], M=M)


def control():
    baseline = history(case("3","I",1))[0]
    zero = history(case("3","P",0))[0]
    assert table(baseline/"events.csv") == table(zero/"events.csv")
    for name in ("start.npz", "step*.npz", "high*.npz"):
        original = sorted(baseline.glob(name))
        assert len(original) == len(list(zero.glob(name)))
        for path in original:
            equal(path, zero/path.name, skip_case=True)


def bracket():
    control()
    baseline = [strip_increment(case("3","I",k)) for k in (1, .1, 10)]
    permanent = [strip_increment(case("3","P",z)) for z in (0,-1,1)]
    assert baseline[0]["M"] == permanent[0]["M"]
    save(data/"calibration.csv", baseline+permanent)
    M0 = baseline[0]["M"]
    rows = []
    for i,k,sign in ((1,.1,-1), (2,10.,1)):
        target = baseline[i]["M"]
        outer = permanent[i]["M"]
        assert (M0-target)*(outer-target) < 0
        z = sign*(target-M0)/(outer-M0)
        rows.append(dict(k=k, M0=M0, target=target, outer=outer, z=z))
    save(data/"bracket.csv", rows)
    print(rows)


def fit(k):
    reference, = [r for r in table(data/"bracket.csv") if float(r["k"]) == k]
    M0, target, outer, z = [float(reference[key]) for key in ("M0","target","outer","z")]
    a, b = 0., np.sign(z)
    left, right = M0-target, outer-target
    rows = []
    for i in range(3):
        assert min(a,b) < z < max(a,b)
        spec = case("3","P",z)
        if not history(spec)[0].exists():
            loading.main(root/"work", spec)
        row = strip_increment(spec)
        error = row["M"]-target
        passed = abs(error) <= .001*M0
        rows.append(dict(k=k, evaluation=i+1, z=z, M0=M0, target=target, E=error,
                         fraction=error/M0, passed=int(passed), **row))
        save(data/f"fit{k}.csv", rows)
        print(rows[-1], flush=True)
        if passed:
            return
        if error*left < 0:
            b, right = z, error
        else:
            a, left = z, error
        z = float(a+(b-a)*np.clip(left/(left-right),.01,.99))
    raise ArithmeticError("match budget exhausted")


def freeze():
    destination = data/"frozen.csv"
    rows = [table(data/f"fit{k}.csv")[-1] for k in (.1, 10.)]
    assert all(int(r["passed"]) for r in rows)
    if destination.exists():
        assert rows == table(destination)
    else:
        save(destination, rows)


if __name__ == "__main__":
    action = sys.argv[2]
    if action == "bracket":
        bracket()
    elif action == "freeze":
        freeze()
    else:
        fit(float(action))
