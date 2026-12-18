"""Strip-only calibration. Only the first archived success is eligible."""
import sys
import numpy as np

from archives import root, data, keys, original, inputs, fingerprint, save, table
from gauges import Gauges, thresholds, crossings, increment


def strip(spec, path, written):
    files = sorted(path.glob("step*.npz"))
    meta = fingerprint(spec,path,written,files)
    gauges = Gauges(spec.plane(), ("axis","M"), (1.,))
    samples = []
    for file in files:
        with np.load(file) as raw:
            assert raw["case"].item() == written.identity
            t = raw["etime"].item()
            if t >= spec.T:
                assert raw["eshear"] == spec.shear(t)
                axis,mean = gauges.signal(raw["eu"],spec.shear(t))[0]
                samples.append((t,axis,mean))
    t,axis,mean = np.array(samples).T
    assert t[0] == spec.T and abs(t[-1]-40.e-6) < 1.e-16
    gates = crossings(t,axis,thresholds)
    assert all(r["status"] == "unique" for r in gates), gates
    return dict(z=spec.z,M_nm=increment(mean,gates)*1.e9,**meta)


def candidates():
    saved = [r for grid in keys for r in table(root/f"internal-{grid}.csv")]
    assert len(saved) == len(original)
    save(data/"internal.csv",saved)
    rows = []
    for grid,model in original:
        if grid != "3":
            continue
        row = strip(*inputs(grid,model))
        assert row["digest"] == original[grid,model]["digest"]
        rows.append(dict(model=model,**row))
        print(model,row["M_nm"],flush=True)
    save(data/"candidates.csv",rows)


def fit(side):
    values = {r["model"]:r for r in table(data/"candidates.csv")}
    unit = float(values["base"]["M_nm"])
    assert unit == float(values["zero"]["M_nm"]) > 0
    target = float(values["I"+side]["M_nm"])
    attempts = []

    def record(row,name):
        error = float(row["M_nm"])-target
        attempts.append(dict(source=name,unit_nm=unit,target_nm=target,E_nm=error,
                             passed=int(abs(error) <= .001*unit),**row))

    for model in ("P"+side,"zero","equal"+side):
        row = values[model].copy()
        del row["model"]
        record(row,model)
    save(data/f"fit{side}.csv",attempts)
    assert attempts[1]["E_nm"]*attempts[2]["E_nm"] < 0
    assert any(r["passed"] for r in attempts), "requires a fresh coupled path"


def freeze():
    rows = []
    for side in ("-","+"):
        attempts = table(data/f"fit{side}.csv")
        for row in attempts:
            if int(row["passed"]):
                rows.append(dict(side=side,**row))
                break
    assert len(rows) == 2, "no two-sided fit"
    path = data/"chosen.csv"
    if path.exists():
        assert table(path) == rows
    else:
        save(path,rows)
    for r in rows:
        print(r["side"],r["source"],r["z"],r["E_nm"])


if __name__ == "__main__":
    action = sys.argv[3]
    if action == "candidates":
        candidates()
    elif action == "freeze":
        freeze()
    else:
        assert action in ("-","+")
        fit(action)
