"""Offline evidence replay. Strict mode additionally requires a qualifying FE treatment."""
import sys
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import numpy as np

from clock_errors import (History, archive, ids, young, tips, pairs, local_pairs, assess, read)
base = archive.parent
sys.path.insert(0,str(base.parent/"aspect-curved-entry"))
from entry_limits import limits

if not __debug__:
    raise RuntimeError("Run with assertions enabled")


def rows(name):
    return read(archive/(name+".csv.gz"))


@lru_cache(None)
def history(name):
    return History(name,archive/"audit")


def hashes():
    manifest = base/"checksums.sha256"
    expected = set()
    for line in manifest.read_text().splitlines():
        digest,path = line.split("  ",1)
        assert sha256((base/path).read_bytes()).hexdigest()==digest,path
        expected.add(path)
    assert expected=={str(p.relative_to(base)) for p in base.rglob("*")
                      if p.is_file() and p!=manifest and "__pycache__" not in p.parts}
    print(len(expected),"package hashes match.")


def controls():
    def data(name):
        return read(archive/"controls"/(name+".csv"))
    assert "24 temporal force comparisons exceed 822 Pa" in (archive/"c3-negative").read_text()
    assert len(data("affine"))==7 and len(data("section"))==36
    for method in ("midpoint","trbdf2"):
        fixed = [r for r in data("section") if r["case"]=="fixed" and r["method"]==method]
        for key in ("peak_f","end_f","work_error","age","travel"):
            assert 3.9<fixed[-2][key]/fixed[-1][key]<4.1
    growing = {r["method"]:r for r in data("section") if r["case"]=="growing" and r["n"]==1024}
    assert growing["midpoint"]["peak_f"]>2.e7 and growing["trbdf2"]["peak_f"]<.01
    p = data("profiles")
    assert len(p)==210 and {r["key"] for r in p}=={1218,1222,1223,1228,1229,1304}
    compare = [r for r in data("scale") if r["scheme"]=="TR-BDF2" and r["n"]<=128]
    assert len(compare)==30
    for r in compare:
        s, = [v for v in p if v["key"]==r["key"] and v["n"]==r["n"] and v["schedule"]=="equal"]
        for key in ("endpoint","internal"):
            assert np.isclose(r["peak_"+key+"_Pa"],s[key],rtol=1.e-10,atol=1.e-12)
    timing = {r["schedule"]:r for r in p if r["key"]==1222 and r["n"]==64}
    assert timing["split"]["endpoint"]<822<min(timing[x]["endpoint"] for x in ("early","late","equal","extra"))
    for r in data("rest"):
        assert r["loss"]>=0 and r["travel"]>=abs(r["slip"])-1.e-49
        if r["start"]==0:
            assert r["internal"]==r["peak"]==r["travel"]==r["loss"]==0
        elif r["n"]>=32:
            assert max(r["peak"],r["internal"])<822
    sharp = data("sharp")
    coarse,fine = [next(r for r in sharp if r["method"]=="TR" and r["n"]==j) for j in (4,8192)]
    ref = sharp[-1]
    assert coarse["positive"]>0 and coarse["negative"]>0 and coarse["work"]>50*ref["work"]
    assert abs(fine["travel"]-ref["travel"])<1.e-12 and abs(fine["work"]-ref["work"])<5.e-9
    for name in ("derivatives","ramp-tangent"):
        tests = defaultdict(list)
        for r in rows(name):
            tests[r["step"],r["stage"]].append(r)
        assert len(tests)==(8 if name=="derivatives" else 2)
        for group in tests.values():
            assert len(group)==5
            assert min(r["error"] for r in group)<1.e-8
            assert min(r["wrong_sign"] for r in group)>.001
            if name=="ramp-tangent":
                assert min(r["wrong_age"] for r in group)>1.e-6
            assert min(r["age_error"] for r in group)<1.e-8
            assert min(r["return_error"] for r in group)<1.e-8
    print("Scalar controls, signed sharp start, right-hand sides and fixed-mask derivatives checked.")


def check(record):
    for key,value in record.items():
        if key in limits:
            assert 0<=value<limits[key],(record.get("run"),record.get("step"),key,value)


def physical(r):
    for key in ("ratio","projection","phase","momentum","divergence","gauge","age","travel","slip",
                "law","inventory","variation","equation","weak","wall","identity"):
        assert 0<=r[key]<limits[key],(r["run"],r["step"],key,r[key])
    assert min(r["friction"],r["radiation"])>=0 and r["slope"]>0 and r["excursion"]<=.43
    assert min(r["min_C"],r["wall_margin"])>0 and r["wall_probe"]<1.e-9
    if r["stage"]:
        assert r["bdf_U"]<limits["slip"] and r["bdf_age"]<limits["age"]
    assert abs(r["raw"]+r["numerical"]+r["obstacle"])<1.e-18
    predicted = r["wall_rule"]+r["section_rule"]+r["phase_rule"]-r["obstacle"]
    assert abs(r["raw"]-predicted)<1.e-9


def entry():
    cold = rows("cold")
    assert len(cold)==3920
    for stage in (0,1):
        for quantity in ("D","C","V","U","f"):
            values = []
            for n in (512,1024,2048,4096):
                s = [r for r in cold if r["stage"]==stage and r["n"]==n]
                assert {r["key"] for r in s}==set(ids[young])
                values.append(max(abs(r[quantity]) for r in s))
            order = 2 if quantity in ("C","D","U") else 1
            assert max(abs(np.log2(np.array(values[:-1])/values[1:])-order))<.01
    costs = {}
    for r in rows("cost"):
        assert r["corrections"]>0 and r["wall"]>0 and r["pairs"]>=r["step"]
        costs[r["run"]] = r
    for name,r in costs.items():
        assert r["step"]==len(rows("audit/"+name))//2
    for r in rows("event"):
        assert r["internal"]>r["low"]>r["spread"]>=0>r["high"]
        assert r["low"]<3.e-13 and r["width"]<2.e-6 and r["count"]==196
        assert r["origin"]<r["entry"]<r["high_time"]<=r["proposal"]
    probes = rows("probes")
    assert {r["run"] for r in probes}=={r["run"] for r in rows("event")}
    for r in probes:
        assert r["count"]==64 and r["added"]==0
        if r["stage"]:
            assert (r["minimum"]>0)==(r["case"]=="low")
    for r in rows("repeat"):
        check(r)
    for r in rows("entry"):
        if r["stage"] and r["run"]!="u16":
            assert r["force"]<822 and r["speed"]<1.e-8
    assert any(r["failed"] for r in rows("obstacle"))
    corrected = rows("relaxed")
    assert all(not r["failed"] and r["violation"]<1 for r in corrected)
    assert max(r["healing"] for r in corrected)>0 and max(r["force"] for r in corrected)>700
    assert max(r["iteration"] for r in rows("pivot"))==60
    print("Activation moments, independent low/high, restores, incoming history and obstacle controls checked.")


def coupled():
    all_cases = sorted(f.stem for f in (archive/"audit").glob("*.npz") if f.stem!="tlow")
    assert len(all_cases)==len(rows("intervals"))
    for name in ("tlow","ramp"):
        for rec in rows("audit/"+name):
            physical(rec)
    count = 0
    for name in all_cases:
        a = history(name)
        count += len(a.rows)
        assert len(a.t)%2==0 and np.all(a.active[a.first:])
        assert np.all(a.x[:,0]>=0) and np.all(a.x[:,5]*a.x[:,6]>=0)
        assert np.array_equal(a.x[:,0]>0,a.x[:,3]>0)
        assert np.all((a.x[:,3]>0).sum(axis=1)==64+196*a.active)
        assert np.all(a.x[:,4]>=0) and np.all(np.diff(a.x[:,4],axis=0)>=0)
        assert np.all(a.margin[~a.moving]>0)
        assert np.array_equal(a.moving[:,0],a.moving[:,2])
        assert np.array_equal(a.moving[:,1],a.moving[:,3])
        assert not a.sens[:,:,:,~young].any()
        for j,r in enumerate(a.rows):
            physical(r)
            assert r["minimum"]>=0 and r["stage"]==j%2 and r["step"]==j//2+1
            assert r["count"]==(260 if a.active[j] else 64)
            if a.active[j]:
                assert abs(r["width"]-.0418769071041652)<1.e-14
            if not j%2:
                assert a.active[j]==a.active[j+1]
                assert abs(a.t[j+1]-a.t[j]-(np.sqrt(2)-1)*r["dt"])<3*np.spacing(a.t[j])
            assert r["dominant"] in (1185,1186) and abs(a.x[j,6,129]-a.x[j,6,130])<1.e-12
            assert max(abs(a.x[j,6,young]))<1.e-8
        if name.startswith(("e","u","v","s","t","f")) and not name.startswith(("same","edge")):
            assert {r["row"] for r in a.brackets()}==set(tips)
        assert (len(a.x),7,260)==a.x.shape
    for x,y in (("e32","e64"),("u32","v64"),("tu32","tv32"),("te16","te32")):
        a,b = history(x),history(y)
        assert abs(a.start-b.start)<1.e-9
        assert max(abs(a.established/b.established-1),abs(a.from_low/b.from_low-1))<.01
    for r in rows("quadrature"):
        s = history(r["run"]).summary()
        assert abs(r["wall"]-s["external"])<1.e-9
        assert max(abs(r[k]-s[k]) for k in ("friction","radiation"))<1.e-9
        assert r["travel"]<1.e-15 and r["new_travel"]<1.e-35
    print(count,"coupled stages pass the physical, history and work checks, plus the incoming ramp and low.")


def identical(records,values):
    assert len(records)==len(values)
    for r,s in zip(records,values):
        assert set(r)==set(s)
        for k,x in r.items():
            if x!=s[k]:
                assert not isinstance(x,str) and np.isclose(x,s[k],rtol=5.e-12,atol=1.e-23),(k,x,s[k])


def temporal():
    summaries,swaps = assess([*pairs(),*local_pairs()],history)
    identical(rows("differences"),summaries)
    identical(rows("swaps"),swaps)
    assert all(r["neighbor"]<.5 for r in swaps)
    adjacent = rows("neighbors")
    assert len(adjacent)*len(tips)==len(swaps)
    signed = {(r["run"],r["other"],r["time"],r["row"]):r["delta"] for r in swaps}
    for r in adjacent:
        assert min(r["blocked"],r["after"],r["all_after"])>0
        assert max(r["fraction"],r["complete"])<.5 and r["identity"]<1.e-14
        for j in tips:
            reference = signed[r["run"],r["other"],r["time"],j]
            assert abs(reference-r["sum%d"%j])<1.e-14
    for n in ("e32","s32","u32","v32"):
        ref = "fixed" if n[0] in "es" else "free"
        for k in (0,1):
            test, = [r for r in summaries if (r["run"],r["other"],r["stage"])==(n,ref,k)]
            assert test["f"]<822 and test["V"]<1.e-8 and test["both_f"]<822 and test["both_V"]<1.e-8
    control = [r for r in summaries if (r["run"],r["other"])==("u16","u32")]
    assert control[0]["V"]>1.e-8
    by_case = defaultdict(list)
    for r in rows("witness"):
        by_case[r["run"],r["other"],r["row"]].append(r)
    for group in by_case.values():
        assert {r["key"] for r in group}==set(ids[young]) and len(group)==196
        r = group[0]
        assert abs(sum(x["effect"] for x in group)+r["margin"]-r["after"])<1.e-14
        assert abs(r["full"]-r["after"])<1.e-14
    for row in (4007,3768):
        for ref in ("corner","other16","same16"):
            sample = by_case["e32-7",ref,row]
            r = sample[0]
            assert r["held"] and r["other_held"] and 0<r["margin"]<3.e-11
            assert max(abs(x["change"]) for x in sample)<.01
            if ref=="same16":
                assert r["after"]>.5*r["margin"]
            else:
                assert r["after"] < -r["limit"]
    print("Recomputed",len(summaries),"clock comparisons and",len(swaps),"signed substitutions.")
    return summaries,swaps


def qualification(values,swaps):
    # Pre-existing midpoint failures, coarse exploratory schedules and
    # unequal incoming histories cannot decide candidate qualification.
    qualified = []
    for name,comparisons in [
            ("ordinary",("e32","s32","e64","s64","u32","v32","u64","v64")),
            ("local depth 4",("e32-4","s32-4","e64-4","s64-4","u32-4","v32-4","u64-4","v64-4")),
            ("deeper split",("e32-7","u32-7"))]:
        refs = {"fixed","free","free64","corner","edge","same4","other4","same16","other16",
                "cparent","cref","bparent","bref",*comparisons}
        selected = [r for r in values if r["run"] in comparisons and r["other"] in refs]
        held = [r for r in swaps if r["held"] and ((r["run"] in comparisons and r["other"] in refs)
                 or (r["other"] in comparisons and r["run"] in refs))]
        maximum = max(held,key=lambda r:r["fraction"])
        print(f'{name} worst held fraction {maximum["fraction"]:.6g} at row {maximum["row"]}, '
              f'{maximum["run"]} receiving {maximum["other"]} at {maximum["time"]:.17g} s.')
        def meets_budgets(r):
            # G-only extrema have a different sampling horizon. Test
            # common samples and the full (g and e) peak instead.
            for key,limit in (("f",822),("V",1.e-8)):
                if max(r[key],r["sampled_"+key],r.get("both_"+key,0))>=limit:
                    return False
                if r["stage"] and r.get("peaks_"+key,0)>=limit:
                    return False
            return (r["neighbor"]<.5 and r.get("origin",0)<1.e-9 and
                    r.get("established",0)<.01 and r.get("from_low",0)<.01)
        qualified.append(all(meets_budgets(r) for r in selected) and
                         all(0<r["margin"] and r["fraction"]<.5 for r in held))
        assert maximum["fraction"]>=.5,name
    return any(qualified)


if __name__=="__main__":
    hashes()
    controls()
    entry()
    coupled()
    passed = qualification(*temporal())
    if "--strict" in sys.argv and not passed:
        sys.exit("The half-margin requirement fails. Stop before the ASPECT port.")
    print("Evidence verified, including the recorded phase sensitivity failures.")
