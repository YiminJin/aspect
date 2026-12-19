"""Check the compact handoff independently of the ignored native directories."""
import csv
import gzip
from pathlib import Path
from math import isfinite
from collections import Counter

data = Path(__file__).resolve().parent/"data"


def read(stem):
    path = data/(stem+".csv")
    if path.exists():
        with path.open() as f:
            return list(csv.DictReader(f))
    if not Path(str(path)+".gz").exists():
        raise FileNotFoundError(path)
    with gzip.open(str(path)+".gz","rt") as f:
        return list(csv.DictReader(f))


def numbers(r,key):
    return set(map(int,r[key].split()))


def decisions(rows):
    for r in rows:
        cols = numbers(r,"columns")
        assert len(cols)==int(r["queries"])
        assert int(r["rows"])==216*len(cols)
        assert int(r["stations"])==8*(len(cols)+len(cols & {13,22}))
        assert int(r["stations"])<=int(r["available"])
        assert abs(float(r["minimum"])-float(r["full_min"]))<1.e-12
        assert float(r["slack"])>=-1.e-12 and float(r["discrepancy"])<1.e-12
        assert numbers(r,"ties")
        assert {i//9%36 for i in numbers(r,"ties")|numbers(r,"losses")}<=cols
        assert 0<float(r["exterior"])<=float(r["full_wall"])+1.e-12


def history(tag,stages,attempts,search):
    bounds = dict(momentum=1.e-13,divergence=1.e-13,gauge_Pa=1.e-5,ratio=1,
                  projection=5.e-10,inventory=1.e-15,age=1.e-13,travel=1.e-15,
                  local=1.e-15,slip_error=1.e-15,law_Pa=1.e-4,weak=1,
                  wall_error=1.e-9,identity=1.e-9)
    for r in stages:
        for k,limit in bounds.items():
            assert 0<=float(r[k])<limit
        assert float(r["min_C"])>0 and float(r["wall_margin"])>0
        assert float(r["ratio_age"])<=.43 and r["components"]=="1"
        assert min(float(r[k]) for k in ("friction","radiation"))>=0
        assert max(float(r[k]) for k in ("error_S","error_P"))*1.e6/(80.e9/3)<1.e-9
    seen = Counter(r["attempt"] for r in search)
    pending = 0
    event_rows = [r for r in read("events") if r["tag"]==tag]
    for i,a in enumerate(attempts,1):
        assert int(a["attempt"])==i and int(a["checks"])==seen[str(i)]
        assert int(a["permissions"])==pending
        if a["outcome"]=="retry":
            assert tag=="neutral" and i==44
            assert a["old"]==attempts[i]["old"] and float(attempts[i]["target"])<float(a["target"])
            continue
        group = [r for r in event_rows if r["attempt"]==str(i)]
        pending = len({r["column"] for r in group})
        assert bool(group)==(a["outcome"]=="entry")
        mid,end = stages[2*int(a["step"])-2:2*int(a["step"])]
        assert mid["step"]==end["step"]==a["step"]
        assert abs(2*float(mid["time"])-float(end["time"])-float(a["old"]))<1.e-17
        if group:
            assert 0<=min(float(r["low"]) for r in group)<2.e-9
            assert min(float(r["high"]) for r in group)<0
            for r in group:
                assert r["lo"]==end["time"] and float(r["hi"])>float(r["lo"])
                assert float(r["hi"])-float(r["lo"])<2.e-6*(float(a["target"])-float(a["old"]))
    assert not pending
    for r in read("match-"+tag):
        k = r["quantity"]
        if k.startswith("gate_"):
            continue
        if k.startswith(("legacy_","line_","bracket_")):
            tolerance = 1.e-12 if k.startswith("bracket_") else 1.e-9
            if k=="line_inventory":
                tolerance = 1.e-15
            assert abs(float(r["error"]))<tolerance
        else:
            assert float(r["error"])==0
    for r in read("pivots-"+tag):
        assert int(r["factors"])==sum(int(a["corrections"]) for a in attempts)
        assert float(r["value"])>0 and (tag!="plus" or int(r["reduced"])==0)


def check():
    if not __debug__:
        raise RuntimeError("Verification requires enabled Python assertions")
    live = read("decisions")
    stages,attempts = read("stages"),read("attempts")
    decisions(live)
    decisions(read("replay")+read("asymmetric")+read("forced-search"))
    forced, = read("forced-search")
    assert forced["queries"]==forced["virgin"]
    assert len(stages)==1154 and len(live)==1350
    for tag in ("rise","neutral","plus","flat"):
        history(tag,*([r for r in rows if r["tag"]==tag] for rows in (stages,attempts,live)))
    for r in read("formation"):
        if r["stage"]=="low":
            assert not isfinite(float(r["birth"])) and not float(r["age"]) and not float(r["C"])
        else:
            assert float(r["allocated"])<=float(r["neighbor"])<float(r["birth"])<float(r["us"])
            assert float(r["age"])>0 and float(r["C"])>0
    passed = [r for r in read("joint") if float(r["x"])==2.25]
    assert len(passed)==8
    for r in passed:
        upper = 35.875 if r["tag"]=="neutral" else (37 if r["side"]=="1" else 37.25)
        assert abs(float(r["upper"])-upper)<1.e-9 and abs(float(r["lower"])-upper+.125)<1.e-9
        assert float(r["s020"])>=2.25 and float(r["slip_um"])>=.01 and float(r["travel_um"])>=1
        assert abs(float(r["birth"])-10.52446174)<1.e-8
    assert all(r["passed"]=="0" for r in read("joint") if float(r["x"])==2.5)
    assert all(float(r["maximum_mm"])<.005 for r in read("exits"))
    assert all(float(r["error_mm"])<.005 for r in read("active"))
    for r in read("omissions"):
        assert float(r["high"])<0<float(r["no_flux"]) and int(r["after_omission"])<int(r["tied"])
    for r in read("exposure")+read("exposure-continued"):
        assert all(not float(r[k]) for k in ("action","probes","inventory","clocks","spring"))
    controls = read("interruptions")+read("interruptions-continued")
    assert Counter(r["outcome"] for r in controls)==dict(accepted=77,reject_activated=1,reject_provisional=1)
    assert all(r["equal"]=="1" for r in controls)
    assert all(r["early_clock"]=="premature birth" for r in controls if int(r["new"]))
    assert all(float(r["delta_um"])>.01 for r in read("continued-motion"))
    print(len(stages),"accepted stages,",len(live),"searches,",len(controls),"control attempts,",len(passed),"passages")


if __name__=="__main__":
    check()
