"""Check completeness and independently reconstruct decision signs from small exports."""
from collections import Counter
from math import isclose
from pathlib import Path
import sys

from contrast import primary, wide_box, models, read


def check(folder, small):
    def rows(name):
        return read(folder/(name+".csv"))
    groups = {"6x4":primary}
    if not small:
        groups["8x4"] = wide_box
    grids = sum(groups.values(),())
    expected = {(m,k) for m in grids for k in models}
    expected.update(("3",name) for name in ("zero","equal-","equal+"))

    def key(r):
        return r["grid"],r["model"]
    for name,count in (("paths",1),("audit",1),("markers",6),("labels",18),("sites",18),
                       ("passages",6),("increments",6),("probe_cost",1)):
        assert Counter(map(key,rows(name))) == {pair:count for pair in expected}, name
    paths = rows("paths")
    assert len(set(r["identity"] for r in paths)) == len(expected)
    frozen = {"P-" if float(r["k"]) < 1 else "P+":float(r["z"]) for r in rows("frozen")}
    assert len(frozen)==2
    for r in rows("frozen"):
        assert 1 <= int(r["evaluation"]) <= 3 and abs(float(r["fraction"])) <= .001
    for r in rows("slope_sensitivity"):
        assert int(r["sign_test"]) == (1 if r["sign"]=="-" else -1)
    for r in paths:
        assert int(r["steps"]) == float(r["accepted"])
        assert int(r["pending"]) == int(r["remaining"]) == 0
        if r["model"] in frozen:
            assert float(r["z"]) == frozen[r["model"]]
    for r in rows("audit"):
        assert float(r["ratio_age"]) <= .43 and float(r["weak"]) < 1
        assert float(r["ratio"]) < 1 and float(r["wall_margin"])>0
        assert float(r["age"]) < 1.e-13 and float(r["resistance"]) < 1.e-4
        assert float(r["identity"]) < 1.e-9
    assert Counter(map(key,rows("brackets"))) == {key(r):2*int(float(r["entries"])) for r in paths}
    for r in rows("brackets"):
        s = 1 if r["side"]=="lo" else -1
        assert s*float(r["raw"])>=0 and int(r["ties"])==1
        for field in ("wider","wider_fd"):
            assert s*float(r[field])>float(r["tolerance"])
    record, = rows("restart")
    assert int(record["exact_halves"])==2 and int(record["decayed"])>0
    markers = {(r["grid"],r["model"],r["tag"]):r for r in rows("markers")}
    for r in rows("labels"):
        assert (float(r["birth"])==0)==bool(int(r["seed"]))
        assert float(r["theta"])>0
    for r in rows("increments"):
        assert abs(float(r["wall"])) < 1.e-9
        for field in ("W","A","T","M","F"):
            assert abs(float(r[field])-float(r["U"+field])) < 1.e-16
    pairs = rows("paired")
    assert len(pairs)==12*len(grids)
    for r in pairs:
        grid, sign, reg = r["grid"],r["sign"],r["tag"][0]
        def increment(name,field):
            hi,lo = [markers[grid,name,reg+n] for n in ("70","60")]
            return 1.e9*(float(hi[field])-float(lo[field]))
        def effect(field):
            return increment("P"+sign,field)-increment("I"+sign,field)
        e,d = effect("M"),effect(r["field"])
        slope = ((increment("P"+sign,r["field"])-increment("base",r["field"]))/
                 (increment("P"+sign,"M")-increment("base","M")))
        for field,value in (("E_nm",e),("D_nm",d),("corrected_nm",d-slope*e)):
            assert isclose(float(r[field]),value,abs_tol=1.e-7)
    for r in rows("decision_nm"):
        group = [v for v in pairs if v["grid"] in groups[r["box"]] and
                 all(v[k]==r[k] for k in ("field","sign","tag"))]
        assert len(group)==len(groups[r["box"]])
        y = [float(v["D_nm" if r["comparison"]=="raw" else "corrected_nm"]) for v in group]
        sign = 1 if min(y)>0 else -1 if max(y)<0 else 0
        passes = sign!=0 and min(map(abs,y))>2*(max(y)-min(y))
        assert int(r["sign_test"]) == (sign if passes else 0)
        if small:
            assert passes and int(r["resolved"]), r
    print(len(expected),"histories,",len(markers),"markers,",len(rows("brackets")),"entry sides")
    for r in rows("decision_nm"):
        if r["field"]=="W" and r["tag"]=="u60_70":
            print(r["box"],r["sign"],r["comparison"],"resolved",r["resolved"],
                  "gap (nm)",r["gap"])
    print("Absolute interval spread failures",sum(int(r["exceeds"]) for r in rows("interval")))
    print("Primary match misses on repeats",sum(not int(r["transfers"]) for r in pairs
          if r["field"]=="W" and r["tag"]=="u60_70"))


if __name__ == "__main__":
    check(Path(sys.argv[1]),sys.argv[2:]==["primary"])
