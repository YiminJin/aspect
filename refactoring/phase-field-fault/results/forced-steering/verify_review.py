"""Offline acceptance and decision checks. Run with Python assertions enabled."""
import math
import json
from pathlib import Path
import sys
from compact19c import read
from decisions import aggregate, verified, sign, contrasts, errors, tests, required, standard
from steering import here
from verify19c import bounds


def candidate(physical,row,native):
    return (all(0<=float(physical[k])<limit for k,limit in bounds.items())
            and 0<=float(physical["ratio_age"])<=.43 and float(physical["wall_margin"])>0
            and int(row["supported"])==1 and math.isfinite(float(row["B"]))
            and float(row["us"])<=float(native["accepted_us"])+1.e-9)


def check_control_coverage():
    """Removing a required control must demote even a very large signal."""
    sample = dict(bend="p",dose=2,side=1,reg="40",field="B",x=.3,level=.02,
                  false=.01,valid=1,**contrasts(7.,0.,-7.))
    for field,error in errors(.001,.001,.001).items():
        sample["err_"+field] = error

    def odd(rows):
        return next(r for r in aggregate(rows) if r["quantity"]=="odd")

    complete = [dict(sample,control=k) for k in sorted(required)]
    assert odd(complete)["full"]==1
    for missing in required:
        partial = odd([r for r in complete if r["control"]!=missing])
        assert partial["full"]==0 and partial["main"]==int(missing not in standard)
    for bad in (dict(valid=0),dict(odd=math.nan),dict(err_odd=math.inf)):
        assert odd([dict(complete[0],**bad),*complete[1:]])["empirical"]==0
    try:
        odd([*complete,complete[0]])
    except ValueError as exc:
        assert exc.args[0][0]=="Repeated comparison"
    else:
        raise AssertionError("a duplicate control replaced another comparison")


def validate(data):
    tests()
    check_control_coverage()
    manifests = json.loads((data/"manifests.json").read_text())
    gates = {r["name"]:r for r in read(data,"gates")}
    records = {r["name"]:r for r in read(data,"native")}
    assert gates.keys()==records.keys()==manifests.keys()
    stops = read(data,"stop")
    parents = {r["name"]:r["sha256"] for r in read(data,"parents")}
    for name,n in records.items():
        cfg = manifests[name]
        branch = cfg["branch"]
        assert branch["source_sha256"]==parents[cfg["name"]]==n["parent"]
        assert cfg["inversion"]==(branch["dose_MPa"]==0)
        target = float(n["accepted_us"])
        failed = [s for s in stops if s["name"]==name]
        if int(n["stop"]):
            assert len(failed)==3 and n["rejected"]
            assert min(float(s["exterior"]) for s in failed)<0
            assert abs(float(failed[0]["time_us"])-target)<1.e-9 and target<44
        else:
            assert not failed and not n["rejected"]
            assert target in (40.,44.)
    controls = read(data,"horizontal")
    for r in controls:
        if int(r["supported"]):
            assert not int(r["u_ambiguous"]) and not int(r["l_ambiguous"])
            for field,upper,lower in (("F","upper","lower"),("B","up","down")):
                observed = (float(r[upper])-float(r[lower]))/2
                assert abs(observed-float(r[field]))<1.e-10
        if r["name"] in records:
            assert float(r["us"])<=float(records[r["name"]]["accepted_us"])+1.e-9
    lookup = {(r["name"],r["side"],r["us"]):r for r in controls
              if float(r["height"])==.3 and float(r["level"])==.02}
    ref = lookup["3_p_0@+0","1","40"]
    assert abs(float(ref["upper"])-149.78361)<.005 and abs(float(ref["lower"])-151.56092)<.005
    for row in read(data,"passive"):
        assert abs(float(row["mean"])-float(row["expected"]))<2.e-5
    for row in read(data,"intact"):
        assert float(row["margin"])>0 and float(row["peak_MPa"])<85
    for row in read(data,"clocks"):
        assert float(row["absolute_mm2"])+1.e-9>=abs(float(row["slip_mm2"]))
        if float(row["motion_mm2"])>0:
            assert 0<=float(row["inside"])<=1.+1.e-12
    for name,n in records.items():
        for side in ("-1","1"):
            r = lookup[name,side,"40"]
            assert candidate(gates[name],r,n)
            for bad in (dict(r,B="nan"),dict(r,supported="0"),dict(r,us="45")):
                assert not candidate(gates[name],bad,n)
            for k,tolerance in bounds.items():
                assert not candidate(dict(gates[name],**{k:tolerance}),r,n)
            assert not candidate(dict(gates[name],wall_margin="0"),r,n)
            assert not candidate(dict(gates[name],ratio_age=".43000001"),r,n)
            assert ((name,side,"44") in lookup)==(float(n["accepted_us"])==44.)
    mirrors = read(data,"mirrors")
    vertical = {(r["left"],r["right"]) for r in mirrors if r["reflection"]=="vertical"}
    assert {("3_p_0@+2","3_m_0@-2"),("3_p_0@-2","3_m_0@+2"),
            ("3_p_1@+2","3_m_-1@-2")}<=vertical
    for r in mirrors:
        assert verified(r)
        for tag in (r["left"],r["right"]):
            assert int(r["stages"])==2*(int(records[tag]["steps"])+1)
        assert not verified(dict(r,time="nan"))
    for name,n in records.items():
        curve,dose = name.split("@")
        if int(dose)>0:
            assert any(r["left"]==name and r["reflection"]=="central" for r in mirrors)
            if "_f_" in curve:
                assert (name,curve+"@-"+dose.lstrip("+")) in vertical
    for r in read(data,"decisions"):
        if r["field"]=="B" and float(r["level"])==.02 and float(r["x"])==.3 and r["reg"] in ("40","44"):
            source = r["geometry"]
            a,z,b = [lookup[f"{source}@{s:+d}",r["side"],r["reg"]]
                     for s in (int(r["dose"]),0,-int(r["dose"]))]
            def B(row):
                return (float(row["up"])-float(row["down"]))/2
            for k,v in contrasts(B(a),B(z),B(b)).items():
                assert abs(float(r[k])-v)<1.e-9
            for k,v in errors(*(float(row["err_B"]) for row in (a,z,b))).items():
                assert abs(float(r["err_"+k])-v)<1.e-12
        if r["field"]=="secant" and int(r["valid"]):
            span = 62.5*(float(r["x"])-2.)
            angles = [math.degrees(math.atan2(float(r[k]),span)) for k in ("plus","neutral","minus")]
            for k,v in contrasts(*angles).items():
                assert abs(float(r["angle_"+k])-v)<1.e-10
    count = 0
    for r in read(data,"responses"):
        lo,hi = float(r["minimum"]),float(r["maximum"])
        result,threshold = sign([lo,hi],float(r["false"]),float(r["error"]),bool(int(r["supported"])))
        assert result==int(r["empirical"])
        flags = set(r["controls"].split("|"))
        for k,expected in (("main",standard),("full",required)):
            assert int(r[k])==(result if expected<=flags else 0)
        if result:
            assert abs(threshold-float(r["threshold"]))<1.e-10
        count += 1
    print(len(records),"native continuations,",len(mirrors),"mirror checks,",count,"decision tests")


if __name__=="__main__":
    assert __debug__
    validate(Path(sys.argv[1]) if len(sys.argv)>1 else here/"data")
