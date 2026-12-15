"""Cross-check individual events and ledgers before summarizing paired shifts."""
import csv
from pathlib import Path
import sys

from front import save, check


def read(root,name):
    with (root/(name+".csv")).open() as stream:
        for row in csv.DictReader(stream):
            for k,v in row.items():
                try:
                    row[k] = float(v)
                except ValueError:
                    pass
            yield row


def key(row):
    return tuple(row[k] for k in ("law","clock","slope","pause","dwell"))


def evolution(root):
    reference = list(read(root,"reference"))
    midpoint = list(read(root,"midpoint"))
    fine = {key(r):r for r in reference if r["tol"]==2.e-12}
    assert len(fine)==35
    energy = list(read(root,"branch"))[-1]["energy"]
    quantities = ("formation start clock_start rate rate_S rate_U rate_time travel travel_time "
                  "peak peak_S peak_U peak_age peak_time shift hold_travel hold_end_age stop "
                  "end_t end_age end_V distance cohesive friction damping external floor_step").split()
    table = []
    for method,cap,rows in [("DOP853",2.e-9,reference)]+[
            ("M",limit,midpoint) for limit in (.1,.05,.025,.0125)]:
        tests = {key(r):r for r in rows if r.get("cap",r.get("tol"))==cap}
        assert tests.keys()==fine.keys()
        small = ("A","delay",500.,125.,100.)
        differences = {k:max(abs(r[k]-fine[name][k]) for name,r in tests.items()) for k in quantities}
        for group in (tests,fine):
            for name,row in group.items():
                law,clock,slope,pause,dwell = name
                assert row["formation"]==(85 if law=="A" else 127)
                assert row["start"]<row["rate_time"]<row["travel_time"]<row["peak_time"]<row["stop"]
                if pause<row["formation"]:
                    assert row["hold_end_age"]==row["hold_travel"]==row["shift"]==0.
                else:
                    assert row["hold_travel"]>0 and min(row["hold_V"],row["hold_end_V"])>0
                if clock=="delay" and law=="A" and pause==125.:
                    assert row["hold_U"]+row["hold_travel"]<.0005
                    assert row["hold_end_age"]==1.
                assert abs(row["distance"]-1.)<1.e-9 and abs(row["ledger"])<1.e-8
        assert abs(tests[small]["shift"]-fine[small]["shift"])<.0001
        assert differences["peak"]<.01 and differences["shift"]<.01
        table.append(dict(method=method,limit=cap,steps=sum(r["steps"] for r in tests.values()),
                          small=tests[small]["shift"],direct=abs(tests[small]["shift"]-fine[small]["shift"]),
                          ledger=max(abs(r["ledger"]) for r in tests.values()),
                          storage=max(abs(r["cohesive"]-energy) for r in tests.values()),**differences))
    check(fine[small]["cohesive"],energy)
    assert 0<fine[small]["shift"]<.002
    assert max(table[-1][k] for k in ("shift","peak","travel","rate"))<.0001
    assert table[-1]["external"]<.001
    save(root,"convergence",table)


def spatial(root):
    rows = list(read(root,"operators"))
    assert len(rows)==384
    serial = {}
    for r in rows:
        k = tuple(r[j] for j in ("cells","geometry","n","field"))
        if r["ranks"]==1:
            serial[k] = r
        else:
            for j in ("area","active","raw","drive","power","growth","frozen"):
                check(r[j],serial[k][j])
    for r in read(root,"front"):
        if r["geometry"]=="full" and r["field"]=="ramp":
            assert r["near"]<1 and (r["fixed"]<1)==(r["n"]==1)
        if r["geometry"]=="left":
            assert r["speed_leak"]==r["leakage"]==0.
    primal = list(read(root,"primal"))
    for h in (0.,.01,1.e-5,1.e-8):
        print("primal",h,max(abs(r["error"]) for r in primal if r["epsilon"]==h))
    for name in ("work_error","matched","raw_error","v_error","f_error","slope_error"):
        print(name,max(abs(r[name]) for r in rows))


if __name__=="__main__":
    root = Path(sys.argv[1])
    evolution(root)
    spatial(root)
