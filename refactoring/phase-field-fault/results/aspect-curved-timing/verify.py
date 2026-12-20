"""Check the offline evidence. Either strict mode additionally requires qualification."""
import argparse
import csv
import gzip
from collections import Counter, defaultdict
from hashlib import file_digest
import importlib.util
from pathlib import Path
import sys
import numpy as np

here = Path(__file__).resolve().parent
base = here.parent/"aspect-curved-trbdf2"
sys.path.insert(0,str(base))
spec = importlib.util.spec_from_file_location("stage4",base/"verify.py")
stage4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage4)
if not __debug__:
    raise RuntimeError("Enable Python assertions")


def rows(name):
    with gzip.open(here/"data"/(name+".csv.gz"),"rt") as stream:
        for row in csv.DictReader(stream):
            for k,x in row.items():
                if x and k not in ("collection","run","other","source","case","branch","group"):
                    row[k] = float(x)
                    assert np.isfinite(row[k]),(name,k,x)
            yield row


def check_hashes():
    for line in (here/"checksums.sha256").read_text().splitlines():
        digest,_,name = line.partition("  ")
        with (here/name).open("rb") as f:
            assert digest==file_digest(f,"sha256").hexdigest(),name


def controls():
    screen = list(rows("screen"))
    held = [r for r in stage4.rows("swaps") if r["held"]]
    refs = set("fixed free free64 corner edge same4 other4 same16 other16 cparent cref bparent bref".split())
    for entry,names,n,bad in zip(screen,[{"e64-4","s64-4"},{"u64-4","v64-4"},{"s64"}],
                                [108,992,260],[8,0,4]):
        other = refs if len(names)==2 else {"s64-4"}
        chosen = [r for r in held if (r["run"] in names and r["other"] in other) or
                  (r["other"] in names and r["run"] in other)]
        both = [r for r in chosen if r["other_held"]]
        assert len(both)==n==entry["both"]
        assert max(r["fraction"] for r in both)==entry["fraction"]
        assert sum(r["fraction"]>=.5 for r in chosen)==bad==entry["misses"]
    bridge = list(rows("bridge"))
    assert len(bridge)==56
    for r in bridge:
        for prefix in ("own_","peer_"):
            assert r[prefix+"section"]<1.e-11 and r[prefix+"momentum"]<1.e-13 and r[prefix+"law"]<1.e-4
        assert abs(r["reaction"]+r["new"]-r["hybrid"])<1.e-15
        assert abs(r["complete"]-r["hybrid"]-sum(r[k] for k in ("inherited","displacement","phase","other_fields")))<1.e-15
        if r["run"]=="e32-7" and r["other"]=="other16" and r["row"] in (3768,4007):
            assert min(r["reaction"],r["complete"])>0>r["hybrid"]
            assert r["swap_section"]>1.e-11 and r["swap_law"]>1.e-4
        if r["run"]=="v64" and r["row"] in (3689,4086):
            assert max(r["reaction"],r["complete"])>6*min(r["reaction"],r["complete"])>0
    print("Reproduced the fixed, free and unsplit screens and checked both hybrid directions.")


def physical():
    counts = Counter()
    worst = 0.
    for r in rows("physical"):
        stage4.physical(r)
        assert r["minimum"]>=0 and r["count"] in (64,260)
        if r["count"]==260:
            assert abs(r["width"]-.0418769071041652)<1.e-14
        for j in (3689,3768,4007,4086):
            assert r[f"move{j}"]==int(r[f"inc{j}"]>0)
        assert r["move3689"]==r["move4086"] and r["move3768"]==r["move4007"]
        worst = max(worst,r["ratio"])
        counts[r["collection"]]+=1
    total = sum_cost = 0
    for r in rows("cost"):
        n = r["pairs"] if r["case"]=="probe" else r["accepted"]
        assert counts.pop(r["run"])==2*n
        assert r["accepted"]+r["discarded"]==r["pairs"]
        total += r["pairs"]
        sum_cost += r["corrections"]
    assert not counts and total+6<=10000
    for r in rows("events"):
        assert 0<r["width"]<2.e-6 and r["spread"]<r["low"]<2.e-9 and r["high"]<0
        assert r["count"]==196 and r["entry"]<r["high_time"]
    print(f"Physical gates pass. Maximum normalized KKT usage {worst:.6g}, {total:g} FE pairs, {sum_cost:g} factorizations before replay controls.")


def timing():
    for name in ("timing","deeper"):
        sets = defaultdict(list)
        for r in rows(name):
            sets[r["run"]].append(r)
            assert abs(r["overlap_low"]-(r["stop_start"]-r["release_end"]))<1.e-20
            assert abs(r["overlap_high"]-(r["stop_end"]-r["release_start"]))<1.e-20
        for key,items in sets.items():
            assert {r["stop_row"] for r in items}=={3689,4086}
            assert len(items)==2 and items[0]["overlap_low"]==items[1]["overlap_low"]
        if name=="timing":
            main = sets
    groups = defaultdict(list)
    for r in rows("boxes"):
        groups[r["source"]].append(r)
        a,b = main[r["run"]]+main[r["other"]],r["source"]
        for field,fn in (("overlap_low",min),("overlap_high",max),("release_start",min),
                         ("release_end",max),("stop_start",min),("stop_end",max)):
            assert r[field]==fn(x[field] for x in a)
        assert r["inside"]==0 and min(r["samples"],r["others"])>5
    for group in groups.values():
        first,last = group
        for key in ("release_width","stop_width"):
            assert 0<last[key]<first[key]
        assert 0<last["overlap_low"]<last["overlap_high"]
        print(last["source"],"overlap (ps)",*[round(last[k]*1.e12,5) for k in ("overlap_low","overlap_high")])
    return main,groups


def adjudicate(main,groups):
    trials = list(rows("summary"))
    sources = {(x["run"],x["other"]):x["source"] for x in trials}
    totals = defaultdict(Counter)
    for r in rows("reactions"):
        source = sources[r["run"],r["other"]]
        inside = False
        if source in groups:
            bounds = groups[source][-1]
            event = "release" if r["row"] in (3768,4007) else "stop"
            inside = bounds[event+"_start"]<=r["time"]<=bounds[event+"_end"]
        assert r["inside"]==inside
        l,h = r["margin"],r["other_margin"]
        move,other = r["move"],r["other_move"]
        assert (move or l>0) and (other or h>0)
        assert np.isclose(r["after"],l+r["signed"],rtol=1.e-10,atol=1.e-24)
        assert np.isclose(r["reverse_after"],h+r["reverse"],rtol=1.e-10,atol=1.e-24)
        effect = max(0. if move else abs(r["signed"]/l),0. if other else abs(r["reverse"]/h))
        ratio = 0. if move or other else abs(l-h)/min(l,h)
        assert abs(ratio-r["ratio"])<1.e-10
        assert r["original"]==(effect>=.5)
        assert r["coupled"]==(not r["inside"] and (ratio>=.5 or move!=other))
        counts = totals[r["run"],r["other"]]
        for k in ("original","coupled","near","different","inside","both"):
            counts[k]+=r[k]
    peaks = {(r["run"],r["other"]):r for r in rows("peaks") if r["branch"]=="both" and r["source"]=="all"}
    passed = {"original":[],"coupled":[]}
    for r in trials:
        pair = r["run"],r["other"]
        for k,v in totals[pair].items():
            assert r[k]==v
        if r["case"]!="candidate":
            continue
        p = peaks[pair]
        assert r["neighbor"]<.5 and r["others"]==0 and r["near_other"]==0 and r["bound"]<.5
        common = (max(p["f"],r["all_f"])<822 and max(p["V"],r["all_V"])<1.e-8
                  and max(r["from_low"],r["established"])<.01 and r["origin"]<1.e-9
                  and r["support"]==0)
        overlap = main[r["run"]][0]["overlap_low"]
        for k in passed:
            passed[k].append(bool(common and not r[k] and (k=="original" or overlap>0)))
    n = len(passed["coupled"])
    assert n==12
    assert not any(passed["coupled"]) and not any(passed["original"])
    for key in ("pending","r8"):
        fine = next(r for r in trials if r["run"]==key+"_a256" and r["other"]==key+"_v256")
        assert fine["coupled"]==0 and fine["original"]==(2 if key=="pending" else 0)
    for k,v in passed.items():
        print(k,sum(v),"of",n,"candidate/reference comparisons satisfy the sampled limits.")
    return {k:all(v) for k,v in passed.items()}


def probes():
    for name in ("decision","tight_fixed","tight_free","marginal"):
        for r in rows(name):
            assert r["roundoff"]<1.e-14 and r["ratio"]<1
            assert r["move"]==r["other_move"]
    for name in ("half_fixed","half_initial","half_free"):
        for r in rows(name):
            assert not r["support"]
            assert r["flags"] or not r["half_change"]
            assert r["full_move"]==r["half_move"]
    for r in rows("integrals"):
        assert max(abs(r[k+"_gap"]) for k in ("wall","friction","radiation"))<1.e-9
        assert r["travel"]<1.e-15 and r["new_travel"]<1.e-35
    counts = Counter()
    for r in rows("witnesses"):
        counts[r["run"]]+=1
        assert r["min_inc"]>0 if r["move"] else r["minimum"]>2.4e-12
    assert len(counts)==8 and set(counts.values())=={12}
    precursor = {2746,2755,5020,5029}
    group = defaultdict(set)
    for r in rows("precursor_changes"):
        if r["count"]==64:
            assert r["move"] and r["row"] in precursor
            group[r["run"]].add(r["row"])
    assert group and all(value==precursor for value in group.values())
    assert all(r["row"] in precursor and r["case"]=="inherit" for r in rows("neighbor_exceptions"))
    print("Rechecked the additional observations, tighter solves, release witnesses and quadrature.")


def verify():
    parser = argparse.ArgumentParser()
    parser.add_argument("--strict-original",action="store_true")
    parser.add_argument("--strict-coupled",action="store_true")
    args = parser.parse_args()
    check_hashes()
    controls()
    physical()
    probes()
    main,groups = timing()
    result = adjudicate(main,groups)
    last = [r for r in rows("ramp") if r["time"]==5.71875e-6 and r["run"]=="r4" and r["other"]=="r8"]
    row, = last
    assert row["V"]>1.e-8 and row["f"]<822
    propagation = [r for r in rows("summary") if r["run"]=="r4_u64-4" and r["other"]=="r8_u64-4"]
    assert len(propagation)==1 and propagation[0]["all_V"]>1.e-8
    print("Incoming history fails at key",int(row["V_key"]),"with",row["V"],"m/s discrepancy.")
    for key in ("original","coupled"):
        if getattr(args,"strict_"+key) and (not result[key] or row["V"]>=1.e-8):
            raise SystemExit(f"FAIL {key}. Incoming rate exceeds the published comparison. Short-window pass = {result[key]}.")
    print("Evidence verified, including the recorded qualification failures.")


if __name__=="__main__":
    verify()
