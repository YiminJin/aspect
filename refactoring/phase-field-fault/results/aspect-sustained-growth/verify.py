"""Portable check of the retained evidence. Full field reconstruction uses check20b.py."""
from collections import Counter
from decimal import Decimal
from pathlib import Path
import argparse
import csv
import gzip
import hashlib

here = Path(__file__).resolve().parent
data = here/"data"


def records(name,run=None):
    path = data/(name+".csv")
    if run and name in ("observations","gates","trajectory"):
        with gzip.open(data/run/(name+".csv.gz"),"rt") as stream:
            return list(csv.DictReader(stream))
    with path.open() as stream:
        return [r for r in csv.DictReader(stream) if run is None or r["run"]==run]


def check_run(run,steps,targets):
    states = records("history",run)
    trajectory = records("trajectory",run)
    fields = records("gates",run)
    assert len(states)-1==len(trajectory)==steps and len(fields)==2*steps
    assert int(trajectory[-1]["target"])==targets and float(states[-1]["us"])==44
    assert float(states[0]["us"])==0 and float(states[0]["center_age"])==1
    grants = {int(r["step"]):r for r in trajectory if int(r["grant"])}
    assert len(grants)==steps-targets
    events = records("events",run)
    assert len(events)==2*len(grants)
    for j,r in grants.items():
        bracket = [item for item in events if int(item["step"])==j]
        assert {item["origin"] for item in bracket}=={"native","recovered"}
        assert len({item["rows"] for item in bracket})==1
        for pair in bracket:
            assert 0<=float(pair["low_min"])<2.e-9 and float(pair["high_min"])<0
            assert float(pair["rejected_min"])<0 and 0<float(pair["relative"])<2.e-6
            assert max(abs(float(pair[x])) for x in ("lo_diff","hi_diff"))<1.e-12
            assert Decimal(pair["low"])==Decimal(r["time"])<Decimal(pair["target"])
        assert states[j-1]["stations"]==states[j]["stations"]
        assert int(states[j+1]["stations"])>int(states[j]["stations"])
    cumulative = records("cumulative",run)
    assert len(cumulative)>=targets and int(cumulative[-1]["step"])==steps
    for row in cumulative:
        for key in ("wall","bulk","spring","fracture","friction","radiation","defect"):
            assert abs(float(row[key]))<1.e-9,(run,key,row)
    for row in records("masks",run):
        assert max(abs(float(row[k])) for k in ("increment","prior"))<=1.e-12
    for gate in records("extrema",run):
        value,limit = map(float,(gate["value"],gate["limit"]))
        assert value>0 if limit==0 else value<=limit,(run,gate)
    for j,current in enumerate(states[1:],1):
        old = states[j-1]
        assert float(old["us"])<float(current["us"])
        assert not float(old["us"])<8<float(current["us"])
        for phase,row in zip(("mid","end"),fields[2*j-2:2*j]):
            assert int(row["step"])==j and row["stage"]==phase and int(row["components"])==1
            assert float(row["ratio_age"])<=.43 and float(row["slope"])>0 and float(row["min_C"])>0
            refinement = 2 if run=="B" else 1
            assert float(row["dt"])<=.250001e-6/refinement or float(row["moving"])<=1
            assert float(row["identity"])<1.e-9 and float(row["wall_margin"])>0
            if float(old["us"])>=8:
                assert old["wall"]==current["wall"] and float(row["wall"])==0
        def change(k):
            return Decimal(current[k])-Decimal(old[k])
        signed = change("wall")-sum(change(k) for k in ("bulk","spring","fracture","friction","radiation"))
        assert abs(signed-change("signed")) < Decimal("1e-9")
        assert abs(abs(signed)-change("absolute")) < Decimal("1e-9")
        assert abs(signed-Decimal(row["defect"])) < Decimal("1e-9")
    attempts = records("attempts",run)
    accepted = [r for r in attempts if int(r["accepted"])]
    assert len(accepted)==steps and len(attempts)==steps+len(grants)
    for row,state in zip(accepted,trajectory):
        assert row["step"]==state["step"] and float(row["end"])==float(state["time"])
        assert not float(row["retry"])
    assert max(float(r["residual"]) for r in attempts)<=8.e-13
    assert max(float(r["phase_ratio"]) for r in attempts)<1
    for key in ("solves","pairs","corrections","iterations","failed_directions"):
        summary, = (r for r in records("cost",run) if r["category"]=="all")
        assert int(summary[key])==sum(int(r[key]) for r in attempts)
    print(run,steps,"accepted increments,",len(grants),"entries,",len(fields),"checked stages")


def check_fronts(run):
    traces = {(r["step"],r["side"]):r for r in records("traces",run)}
    points = records("observations",run)
    joint = [r for r in records("passage",run) if r["event"]=="joint"]
    assert len(joint)==12
    for r in joint:
        series = [p for p in points if all(p[k]==r[k] for k in ("side","x","interpolated"))]
        assert len(series)*2==len(traces)
        passed = [i for i,p in enumerate(series) if
                  float(traces[p["step"],p["side"]]["s020"])>=float(p["x"]) and
                  float(p["slip_um"])>=.01 and float(p["travel_um"])>=1]
        if float(r["x"])==2.75:
            assert not passed and not r["upper"]
        else:
            i = passed[0]
            assert i==int(r["step"]) and passed==list(range(i,len(series)))
            assert r["lower"]==series[i-1]["us"] and r["upper"]==series[i]["us"]
    assert all(float(g["excess"])>0 for g in records("growth",run))


def controls():
    for run,steps in (("corner",2),("pending",3),("tail",2),("krylov",3),("bridge",3),("veto",2)):
        summary, = (r for r in records("cost",run) if r["category"]=="all")
        assert int(summary["accepted"])==steps and float(summary["worst"])<=8.e-13
        assert (int(summary["iterations"])>0)==(run=="krylov")
        for gate in records("extrema",run):
            value,limit = map(float,(gate["value"],gate["limit"]))
            assert value>0 if limit==0 else value<=limit,(run,gate)
    for run in ("A","B","A0","C0","C3","C"):
        for r in records("pilot-"+run+"-errors"):
            assert float(r["maximum"])<=float(r["limit"])
    for shift in ("A","B","early"):
        rows = records("shift-"+shift)
        assert max(abs(float(r["unexplained_Pa"])) for r in rows)<1.e-4
        assert max(abs(float(r["closure_Pa"])) for r in rows)<1.e-4
    print("Replay, cutback and grant-time controls passed.")


def verify(evidence):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    for line in (here/"checksums.sha256").read_text().splitlines():
        sha,path = line.split(maxsplit=1)
        assert hashlib.sha256((here/path).read_bytes()).hexdigest()==sha,path
    for run,steps,targets in (("A",401,394),("B",788,781),("C",403,394)):
        check_run(run,steps,targets)
        check_fronts(run)
    controls()
    differences = [r for r in records("differences") if r["group"]!="unmatched"]
    failures = [r for r in records("errors") if r["group"]!="unmatched" and float(r["maximum"])>float(r["limit"])]
    assert {(r["run"],r["group"],r["quantity"]) for r in differences}=={
        (r["run"],r["group"],r["quantity"]) for r in failures}
    assert all(r["group"]=="common" for r in failures),failures
    print("Retained physical and passage checks passed.")
    if differences:
        for r in failures:
            print("FAIL",r["run"],r["group"],r["quantity"],r["maximum"],"limit",r["limit"],
                  "at step",r["step"],r["stage"])
        print("Over-limit observations",Counter((r["run"],r["quantity"]) for r in differences))
        if not evidence:
            raise SystemExit("Same-discretization comparison failed.")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence",action="store_true",help="check the evidence and list parity failures without exiting on them")
    verify(parser.parse_args().evidence)
