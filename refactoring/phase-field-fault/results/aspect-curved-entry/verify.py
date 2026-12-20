"""Offline Stage 20C.2 review. Python 3 and NumPy, without ASPECT or saved worktrees."""
import argparse
from collections import Counter
import csv
import gzip
from pathlib import Path
from hashlib import sha256
import numpy as np
from entry_limits import limits
import spatial

here = Path(__file__).resolve().parent
data = here/"data"


def rows(name):
    path = data/(name+".csv")
    with (path.open() if path.exists() else gzip.open(str(path)+".gz","rt")) as stream:
        return [{key:(value if key in ("run","case","origin_name","probe") or value in ("native","recovered")
                      else float(value)) for key,value in record.items() if value}
                for record in csv.DictReader(stream)]


def validate(row):
    for key,bound in limits.items():
        if key not in row:
            continue
        if "probe" in row and key=="projection":
            # Only the eligible rows are solved in a restricted search.
            # A blocked negative reaction is exactly the high witness.
            assert abs(row[key]-max(0.,-row["minimum"]))<bound
        else:
            assert 0<=row[key]<bound,(row.get("run"),row.get("step"),key,row[key],bound)
    if "min_C" in row:
        assert row["min_C"]>0 and row["slope"]>0 and row["excursion"]<=.43
        assert row["wall_margin"]>0 and row["wall_probe"]<1.e-9
        if "friction" in row:
            assert row["friction"]>=0 and row["radiation"]>=0


def spatial_checks():
    assert (data/"strict-merged").read_text().endswith("Prospective failures 0\n")
    assert (data/"b2-strict").read_text().count("witness sign")==4
    assert "Qualified controls and reference passed" in (data/"verify-c1").read_text()
    assert sha256((here/"stage_20c2_checks.py").read_bytes()).hexdigest()==(
        "9e333d29329c4881eb1759ca56aff687478ca849d0bcebd6e45534dff7e63533")
    assert (data/"straight-final").read_text().strip().endswith("49 4332776")
    spatial.verify()
    bad = np.fromstring((data/"single_gradient.txt").read_text().splitlines()[2],sep=" ")
    assert max(abs(bad[6:15]-spatial.reference(.08)[0]))>1.e-4
    fixed = rows("fixed")
    assert len(fixed)==6 and np.loadtxt(data/"perturbed_scale.txt")[-1,6]>1.e-7
    for r in fixed:
        assert r["hits"]>r["formed"]>0 and r["candidates"]>64+r["new"]
        assert r["mixed"]<1.e-13 and r["phase"]<1.e-12 and r["force_Pa"]<1 and r["rate"]<1.e-6
        assert max(r["capacity"],r["transfer"],r["transpose"],r["virtual"])<1.e-11 and r["weak"]<1
        assert max(r["bulk_fd"],r["phase_fd"],r["force_fd"])<1.e-8
        assert min(r["omit_R"],r["virgin"],r["flat_frame"])>1.e-9 and r["flat_resultant"]>1.e-6
    slivers = rows("slivers")
    assert len(slivers)==4
    for r in slivers:
        assert r["independent"]>1.e-11 and r["free_equation"]>1.e-11
        assert max(r["matched"],r["matched_equation"],r["normal"])<1.e-13
    clips = rows("clipping")
    failed = rows("failed-rays")
    assert len(clips)==254 and sum(r["count"] for r in clips)==22096
    assert len(failed)==78 and {r["key"] for r in failed}=={1056,1068,1303,1314,1315}
    assert max(r["absolute"] for r in failed)<8.e-59
    assert max(r["capacity"] for r in clips)<7.68e-11 and max(r["equation"] for r in clips)<3.84e-11
    for field,n in (("capacity",78),("equation",64)):
        by_stage = Counter((r["run"],r["step"],r["stage"]) for r in failed if r[field]>=limits[field])
        assert len(by_stage)==32 and sum(by_stage.values())==n
        for row,accepted in zip(clips,rows("accepted"),strict=True):
            key = tuple(row[k] for k in ("run","step","stage"))
            assert key==tuple(accepted[k] for k in ("run","step","stage"))
            assert row["count"]==accepted["count"]
            assert row["failed_"+field]==by_stage[key]
            assert (row[field]>=limits[field])==(by_stage[key]>0)
    print("Independent clipping fails at five keys over 32 stages. 78 capacity and 64 equation misses.")


def bracket_checks():
    values = rows("sign")
    births = rows("birth")
    cells = rows("rows")
    entries = rows("entry")
    assert len(values)==4*9*2*2*4 and len(births)==4*196 and len(cells)==4*4*2*4
    assert {r["run"] for r in entries}=={"rising","parallel","two","offset"}
    for entry in entries:
        name = entry["run"]
        assert entry["origin"]<entry["entry"]<entry["proposed"] and entry["shift"]<0
        assert entry["repeated"]==354092 and 0<entry["width"]<2.e-6 and 0<entry["issued"]<2.e-6
        assert entry["permitted"]==196 and abs(entry["original"])<entry["spread"]
        assert 0<entry["spread"]<entry["low"]<2.e-9 and entry["high"]<0
        for which in ("native","recovered"):
            signs = [r for r in values if r["run"]==name and r["origin"]==which]
            def pick(label,k=1):
                return [r for r in signs if r["probe"]==label and r["stage"]==k]
            def tied(label):
                return {r["row"] for r in pick(label) if r["tied"]}
            assert min(r["minimum"] for r in pick("accepted",0))>0
            assert all(0<=r["minimum"]<2.e-9 for r in pick("accepted"))
            for high in ("upper","witness"):
                assert max(r["minimum"] for r in pick(high))<0
                assert tied(high)&tied("accepted")=={3689,4086}
            assert max(r["minimum"] for r in pick("discarded"))<0
            for x,y in (("original","again"),("upper","repeat"),("accepted","selected"),("witness","negative")):
                assert [(r["row"],r["margin"]) for r in pick(x)]==[(r["row"],r["margin"]) for r in pick(y)]
        formed = [r for r in births if r["run"]==name]
        permitted = set(range(1056,1154))|set(range(1218,1316))
        assert {r["key"] for r in formed}==permitted
        actual = {r["key"] for r in formed if r["formed"]}
        long_step = name in ("rising","parallel")
        assert actual==(set(range(1068,1154))|set(range(1218,1304)) if long_step else permitted)
        for r in formed:
            assert (r["C"]>0)==bool(r["formed"])
            if r["formed"]:
                assert r["birth"]==entry["entry"] and r["age"]>0
            else:
                assert r["C"]==0 and "birth" not in r
        for r in cells:
            if r["run"]!=name:
                continue
            assert abs(1+r["own"]+r["neighbor"]-r["drive"]-r["margin"])<1.e-12
            assert abs(r["margin"]-r["native"])<1.e-12
            if r["step"]==entry["step"]:
                assert r["live"]==0 and r["permission"]==r["keys"]
            if r["step"]==entry["step"]+1 and r["stage"]==0:
                assert r["live"]==len(actual.intersection(range(int(r["first"]),int(r["last"])+1)))
                assert (r["damage"]>0)==((r["row"] in (3689,4086))!=long_step)
        print(name,format(entry["entry"]*1.e6,".12f"),"us",len(actual),"new. Low",format(entry["low"],".4g"))
    assert len({r["entry"] for r in entries if r["run"] in ("rising","parallel")})==1


def physical_checks():
    native = rows("accepted")
    independent = rows("audit")
    probes = rows("probes")
    assert (len(native),len(independent),len(probes))==(254,540,72)
    for r in native+probes+independent:
        validate(r)
    for r in native+independent:
        assert r["minimum"]>=0 and r["count"]>=64
    assert all(r["mask_difference"]==0 for r in native)
    free = rows("free")
    assert len(free)==len(native)
    unshared = [r for r in free if not r["shared"]]
    assert [(r["run"],r["step"],r["stage"]) for r in unshared]==[("two",103,0),("two",103,1),("two",104,0)]
    assert unshared[1]["energy"]>1.e-9
    for r in free:
        assert r["clock"]<1.e-12
        if r["shared"]:
            validate(r)
    print("254 ASPECT, 540 independent and 72 restricted or repeated stages passed.")
    print("251 common free clocks. Three noncommon comparisons retained, one above 1e-9 J/m.")
    assert "checkpoint layout" in (data/"mismatch.txt").read_text()
    replay = rows("restart")
    assert len(replay)==16
    for r in replay:
        assert r["restored"] in (88424,88622) and r["masks"]==0 and r["reactions"]<1.e-12
        validate(r)
    attempts = rows("attempts")
    for job in rows("cost"):
        label = job["run"]
        part = [r for r in attempts if r["run"]==label]
        assert len(part)==job["attempts"]==job["accepted"]+job["discarded"]
        assert len([r for r in native if r["run"]==label])==2*job["accepted"]
        for key in ("corrections","solves","pairs","discarded","factors","polishes"):
            assert sum(r[key] for r in part)==job[key]
        assert job["solves"]==job["factors"] and 0<job["max_free"]<8.e-13
        assert all(r["ratio"]<.96 for r in part)
    assert [r["count"] for r in native if r["run"]=="shorter"]==[260]*4


def temporal():
    traces = rows("trace")
    assert len(traces)==540
    def endpoint(run):
        results = [r for r in traces if r["run"]==run]
        low, = [r for r in results if r["grant"] and r["stage"]]
        assert results[-1]["step"]-low["step"]>=2
        return low,results[-1]
    for label in ("ref","half","fine","shift","along","across"):
        event,end = endpoint(label)
        assert end["time"]==5.78125e-6 and end["slip"]>1.e-9 and end["new_slip"]<1.e-28
        assert end["live"]=={"ref":236,"across":236,"along":288}.get(label,260)
        assert event["first_r"]>=0 and event["other_r"]>1.e-7
        for reference in ("fine","shift"):
            low,last = endpoint(reference)
            assert end["foot"]==last["foot"] and abs(event["time"]-low["time"])<1.e-9
            assert abs(end["slip"]/last["slip"]-1)<.01
        if label in ("along","across"):
            a,b = endpoint("ref")
            assert abs(event["time"]-a["time"])<1.e-12 and abs(end["width"]-b["width"])<1.e-12
    observations = rows("observables")
    assert len(observations)==27
    common = [r for r in observations if r["time"]==5.75e-6]
    assert len({r["run"] for r in common})==7
    for r in observations:
        assert r["points"]=={64:6144,236:31008,260:34608}[r["live"]]
        assert r["key"]==1217 and r["x"]==traces[0]["foot"]
        assert r["new_slip"]<1.e-28 and abs(r["travel"]-r["increment"])<1.e-15
        assert r["friction"]>=0 and r["radiation"]>=0
        if r["grant"]:
            assert r["grant"]==196 and r["live"]==64
    last, = [r for r in observations if r["time"]==5.78125e-6]
    assert abs(last["slip"]-endpoint("ref")[1]["slip"])<1.e-15
    for r in common:
        assert r["live"]==(260 if r["run"] in ("two","offset","shorter") else 236)
        assert abs(r["increment"]/common[0]["increment"]-1)<.01
    fixed = rows("isolate")
    assert len(fixed)==88
    for r in fixed:
        assert r["min_C"]>0 and r["inventory"]<1.e-15 and r["identity"]<1.e-9 and r["ratio"]<1
        limiting = r["row"] in (3689,4086)
        # A second row may move by the endpoint on already positive sections.
        moves = (r["ns"]<=10)==limiting or (r["stage"]==1 and 2.6<=r["ns"]<=10)
        assert r["new"]==(196 if r["ns"]<=10 else 172)
        assert r["zero_force"]<0 and (r["damage"]>0)==moves
        assert abs(r["margin"])<2.4e-13 if moves else r["margin"]>0
    print("Timing and established slip goals passed. Membership changes between 10 and 11 ns at fixed low.")


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Assertions required. Run python3 without -O.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict",action="store_true",help="Fail also on the documented scientific discrepancies.")
    args = parser.parse_args()
    spatial_checks()
    bracket_checks()
    physical_checks()
    temporal()
    if args.strict:
        failed = []
        if any(r["failed_capacity"] or r["failed_equation"] for r in rows("clipping")):
            failed.append("Unresolved relative errors on independently clipped rays.")
        final = {r["live"] for r in rows("trace") if r["run"] in ("ref","fine","shift") and r["time"]==5.78125e-6}
        if len(final)>1:
            failed.append("Nominal first membership differs from the fine grids.")
        if failed:
            raise SystemExit(" ".join(failed))
    print("Evidence verified with the recorded failures. Sustained run deferred.")
