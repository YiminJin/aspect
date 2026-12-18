"""Check the compact decision record without the native drivers."""
from collections import Counter
import csv
from itertools import product
from math import isclose
from pathlib import Path
import sys

directory = Path(sys.argv[1])
assert __debug__


def read(name):
    with (directory/(name+".csv")).open() as stream:
        return list(csv.DictReader(stream))


def close(x,y):
    assert isclose(float(x),float(y),abs_tol=2.e-8), (x,y)


def direction(values):
    lo,hi = min(values),max(values)
    spread = 2*(hi-lo)
    return 1 if lo > spread else -1 if hi < -spread else 0


def gap(a,b):
    return max(min(a)-max(b),min(b)-max(a))


def verify_paths():
    paths = read("internal")
    expected = {(r["grid"],r["model"]) for r in paths}
    assert len(paths) == len(expected) == len({r["identity"] for r in paths}) == 43
    assert sum(int(r["steps"]) for r in paths) == 19432
    assert sum(int(r["entries"]) for r in paths) == 316
    checks = read("checks")
    assert {(r["grid"],r["model"]) for r in checks} == expected
    assert all(float(r[k]) < 1.e-15 for r in checks for k in list(r)[3:])
    gates = read("gates")
    assert Counter((r["grid"],r["model"]) for r in gates) == {k:6 for k in expected}
    for r in gates:
        if r["trigger"] == "wall":
            assert r["status"] == "absent" and r["time"] == ""
        else:
            assert r["status"] == "unique" and float(r["slope_m_s"]) > 0
            assert 8.e-6 <= float(r["left"]) < float(r["time"]) <= float(r["right"])
    for r in read("partition"):
        close(float(r["slip"])-float(r["excluded"]),r["inside"])
        close(sum(float(r[k]) for k in ("inside","elastic","cross")),r["jump"])
    readings = {(r["grid"],r["model"],r["trigger"],float(r["h"])):r for r in read("signals")}
    assert len(readings) == 43*8
    for (grid,model,trigger,h),row in readings.items():
        if h == 4:
            assert all(float(row[k]) == 0 for k in ("M","W","axis","window"))
        if trigger == "axis" and h == 1:
            close(row["axis"],12194.42729-9558.08136)
    for r in read("chosen"):
        side = r["side"]
        assert r["source"] == "P"+side
        for candidate in read("fit"+side):
            M = readings["3",candidate["source"],"axis",1]["M"]
            close(float(M)-float(r["target_nm"]),candidate["E_nm"])
            assert abs(float(candidate["E_nm"])) <= .001*float(r["unit_nm"])
    return readings


def verify_tests(readings):
    pairs = read("pairs")
    tests = read("tests")
    assert len(pairs) == 224 and len(tests) == 56
    for r in tests:
        keys = ("box","trigger","h","field","side")
        group = [p for p in pairs if all(r[k] == p[k] for k in keys)]
        assert len(group) == len({p["grid"] for p in group}) == int(r["n"])
        raw,corrected,I,P,Q,leak,slopes = [],[],[],[],[],[],[]
        for p in group:
            mi,mp,m0,wi,wp,s = [float(p[k]) for k in ("MI","MP","M0","WI","WP","s")]
            if r["h"] != "slip":
                def signal(model):
                    return readings[p["grid"],model,r["trigger"],float(r["h"])]
                for model,m,w in (("I",mi,wi),("P",mp,wp)):
                    v = signal(model+r["side"])
                    close(m,v["M"])
                    close(w,v[r["field"]])
                close(wp-float(signal("base")[r["field"]]),s*(mp-m0))
            residual = mp-mi
            assert int(p["matched"]) == (abs(residual) <= .001*m0)
            project = wp-s*residual
            close(project-wi,p["C"])
            close(wp-wi,p["D"])
            raw.append(wp-wi)
            corrected.append(project-wi)
            leak.append(abs(project-wp))
            slopes.append(abs(s))
            I.append(wi)
            P.append(wp)
            Q.append(project)
        robust = min(map(abs,raw)) > 2*max(leak)
        assert direction(raw) == int(r["raw"]) and direction(corrected) == int(r["corrected"])
        assert int(r["paired"]) == (robust and direction(raw) == direction(corrected) != 0)
        assert int(r["matches"]) == sum(int(p["matched"]) for p in group)
        close(gap(I,P),r["gap"])
        close(gap(I,Q),r["corrected_gap"])
        close(max(0,min(gap(I,P),gap(I,Q)))/(2+2*max(slopes)),r["equal_limit"])
    return {(r["grid"],r["side"],r["h"],r["field"]):float(r["s"])
            for r in pairs if r["trigger"] == "axis"}


def verify_shifts(slopes):
    seen = set()
    for r in read("trigger"):
        key = r["grid"],r["side"],r["h"],r["field"]
        seen.add((key,int(r["lo"]),int(r["hi"])))
        for model in ("I","P"):
            close(float(r["dW"+model])-slopes[key]*float(r["dM"+model]),r["dR"+model])
        close(float(r["dRP"])-float(r["dRI"]),r["dC"])
    assert seen == {(key,a,b) for key in slopes for v in (1,5,10)
                    for a,b in product((-v,v),repeat=2)}


def verify_interpolation(root):
    """Optional independent interpolation in nm from the private endpoint series."""
    import numpy as np

    nominal = {(r["grid"],r["model"],float(r["h"])):r for r in read("signals")
               if r["trigger"] == "axis"}
    cache = {}
    errors = []
    for row in read("trigger"):
        h = float(row["h"])
        levels = [9558.08136+int(row["lo"]),12194.42729+int(row["hi"])]
        for model in ("I","P"):
            key = row["grid"],model+row["side"]
            if key not in cache:
                with np.load(root/("-".join(key)+".npz")) as raw:
                    cache[key] = raw["signal"]*1.e9
            series = cache[key]
            axis = series[:,1,0]
            assert (np.diff(axis) > 0).all() and axis[0] < levels[0] < levels[1] < axis[-1]
            for field,name in (("M","M"),("W",row["field"])):
                index = {"M":1,"W":2,"window":3}[name]
                values = series[:,[.5,1.,1.5].index(h),index]
                lo,hi = np.interp(levels,axis,values)
                predicted = hi-lo-float(nominal[key+(h,)][name])
                errors.append(abs(predicted-float(row["d"+field+model])))
    print(len(errors),"changes checked, maximum error in nm",max(errors))
    assert max(errors) < 1.e-9


if __name__ == "__main__":
    verify_shifts(verify_tests(verify_paths()))
    print("43 histories, 224 pairs, 56 resolution tests and 1152 paired trigger perturbations checked")
    if len(sys.argv) == 3:
        verify_interpolation(Path(sys.argv[2]))
