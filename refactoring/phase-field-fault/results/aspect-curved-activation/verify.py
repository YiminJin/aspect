"""Check equations and evidence offline. Add --strict to require temporal qualification too."""
import argparse
from collections import Counter
from hashlib import sha256
import sys
import numpy as np

from reduction import here, data, rows, paths, tips, summary, comparisons

entry = here.parent/"aspect-curved-entry"
assert sha256((entry/"entry_limits.py").read_bytes()).hexdigest()==(
    "fc986a4801bae5992bbc0459015c954e441aba2d4e39ca4711b9f3d6c20031ec")
sys.path.insert(0,str(entry))
from entry_limits import limits

permitted = np.r_[1056:1154,1218:1316]
lower = np.r_[1068:1154,1218:1304]
paired = {"e1","e8","s8","e16","s16","l8","g8","mpie8"}
free = {"u4","u8","v8","mpiu4"}
long_first = {"fresh","l1"}|{p+s for p in ("base","flip") for s in ("1075000","1100000","1237542")}


def geometry():
    assert "78 capacity and 64 equation misses" in (data/"failing").read_text()
    clips = rows("reclip")
    assert len(clips)==254 and sum(r["zero"] for r in clips)==580392
    assert all(r["live"]+r["zero"]==2372 and not r["mask_error"] for r in clips)
    moments = rows("moments")
    assert len(moments)==22096
    old = Counter()
    bad = set()
    for r in moments:
        assert r["C"]>0 and max(r["equation"],r["native"])<1.e-11
        assert abs(r["D"]-r["Cf"]-r["U"])<1.e-11*sum(abs(r[k]) for k in ("D","Cf","U"))
        for k in ("legacy","legacy_eq"):
            if r[k]>=1.e-11:
                old[k]+=1
                bad.add(r["key"])
    assert old=={"legacy":78,"legacy_eq":64} and bad=={1056,1068,1303,1314,1315}
    precise = rows("precise")
    assert len(precise)==724 and len(rows("rounding"))==18
    assert max(r[k] for r in precise for k in ("native","corrected","drive","equation"))<1.e-11
    assert len(rows("geometry"))==24
    assert all(r["key"]==1067 and r["corrected"]<1.e-11 and r["largest_absolute"]<2.e-15
               for r in rows("weights"))
    print("All 22,096 positive sections and 580,392 zero masks pass. Legacy misses reproduced.")


def physical(r):
    for k,bound in limits.items():
        if k in r:
            value = r[k]
            if k=="projection" and "probe" in r:
                # On a restricted pair the negative blocked minimum is the high witness.
                value = abs(value-max(0.,-r["minimum"]))
            assert 0<=value<bound,(r["run"],k,value,bound)
    assert not r.get("mask_difference",0)
    if "min_C" in r:
        assert min(r["min_C"],r["slope"],r["wall_margin"])>0
        assert r["wall_probe"]<1.e-9 and r["excursion"]<=.43
        if r["stage"]:
            assert min(r["friction"],r["radiation"])>=0
        if "probe" not in r:
            assert r["minimum"]>=0 and r["near"]>0 and r["decomposition"]<1.e-12
            if r["stage"]:
                assert r["temporal"]<1.e-11 and r["slip_identity"]<1.e-15


def stations(name,stages):
    run = stages[0]["run"]
    keys = np.r_[1392:1520,1584:1712] if run=="strike" else permitted
    target = lower if run in long_first else keys
    with np.load(data/"traces"/(name+".npz")) as archive:
        assert np.array_equal(keys,archive["keys"])
        a,drive,swap = (archive[k] for k in ("trace","drive","swap"))
    assert a.shape==(len(stages),8,len(keys)) and drive.shape==swap.shape==(len(stages),5,len(keys))
    assert all(np.isfinite(x).all() for x in (a,drive,swap)) and np.min(drive)>=0
    first = next(i for i,r in enumerate(stages) if r["births"])
    assert first%2==0
    assert (stages[first]["d3689"]>0)==(run not in long_first)
    assert (stages[first]["d4007"]>0)==(run in long_first)
    if first:
        assert stages[first-1]["grant"]==len(keys)
    assert all(r["grant"]==0 or i in (first-2,first-1) for i,r in enumerate(stages))
    for i,r in enumerate(stages):
        physical(r)
        assert r["stage"]==i%2 and r["dt"]>0
        C,D,Cf,U,f,V,theta,travel = a[i]
        assert np.array_equal(keys[C>0],target if i>=first else [])
        assert np.array_equal(C>0,theta>0) and not a[i,:,C==0].any()
        assert r["births"]==np.sum(C>0)==r["count"]-64
        assert r["added"]==(len(target) if first<=i<first+2 else 0)
        assert np.all(f*V>=0) and np.all(travel>=0)
        scale = abs(D)+abs(Cf)+abs(U)
        assert np.all(abs(D-Cf-U)<=1.e-11*scale) and np.all(abs(C*f-Cf)<=1.e-14*abs(Cf))
        # Read the peak summaries at their original extended precision before narrowing.
        for vector,key in ((f,"new_f"),(V,"new_rate")):
            assert max(abs(vector))==r[key]
        for j,tip in enumerate(tips):
            assert abs(swap[i,j].sum()-r[f"swap{tip}"])<1.e-12
            if i:
                assert r[f"d{tip}"]>=stages[i-1][f"d{tip}"]
        if run not in long_first:
            assert r["near_after"]>0 and r["near_fraction"]<.5
        if not i%2:
            Cn,Dn,Pn,Un,_,_,_,Ln = a[i-1] if i else np.zeros_like(a[i])
            Ce,De,Pe,Ue,_,_,_,Le = a[i+1]
            difference = Pe-2*Cf+Pn-(De-2*D+Dn)
            norm = abs(De)+2*abs(D)+abs(Dn)+abs(Pe)+2*abs(Cf)+abs(Pn)
            assert np.all(abs(difference)<=1.e-11*norm)
            assert np.max(abs(Ue-Un-r["dt"]*V))<1.e-15
            assert np.max(abs(Le-Ln-r["dt"]*abs(V)))<1.e-15


def bracket(cases):
    probes,births,signs = map(rows,("probes","birth","sign"))
    assert (len(probes),len(births),len(signs))==(72,784,576)
    for r in probes:
        physical(r)
    assert {r["run"] for r in rows("entry")}==free
    for e in rows("entry"):
        name = e["run"]
        assert e["origin"]<e["entry"]<e["proposed"] and e["shift"]<0
        assert e["permitted"]==196 and e["repeated"]==354092
        assert 0<e["width"]<2.e-6 and 0<e["issued"]<2.e-6
        assert 0<e["spread"]<e["low"]<2.e-9 and e["high"]<0
        actual = [r for r in births if r["run"]==name]
        assert np.array_equal(sorted(r["key"] for r in actual),permitted)
        assert all(r["formed"] and r["birth"]==e["entry"] and r["C"]>0 and r["age"]>0 for r in actual)
        for source in ("native","recovered"):
            def select(probe,k=1):
                return [r for r in signs if r["run"]==name and r["origin"]==source
                        and r["stage"]==k and r["probe"]==probe]
            def ties(probe):
                return {r["row"] for r in select(probe) if r["tied"]}
            assert min(r["minimum"] for r in select("accepted",0))>0
            assert all(0<=r["minimum"]<2.e-9 for r in select("accepted"))
            for high in ("upper","witness","discarded"):
                assert max(r["minimum"] for r in select(high))<0
                if high!="discarded":
                    assert ties("accepted")&ties(high)=={3689,4086}
            for a,b in (("original","again"),("upper","repeat"),("accepted","selected"),("witness","negative")):
                assert [(r["row"],r["margin"]) for r in select(a)]==[(r["row"],r["margin"]) for r in select(b)]
    for r in rows("rows"):
        assert abs(1+r["own"]+r["neighbor"]-r["drive"]-r["margin"])<1.e-12
        assert abs(r["margin"]-r["native"])<1.e-12
    grants = rows("fe-grants")
    assert len(grants)==10
    for r in grants:
        assert r["mid"]>0 and 0<=r["low"]<2.e-9 and r["high"]<0 and 0<r["width"]<2.e-6
        assert r["permission"]==(256 if r["run"]=="strike" else 196)
        assert r["time"]==next(s["time"] for s in cases["fe-"+r["run"]] if s["stage"] and s["grant"])


def replays(cases):
    assert len(rows("mpi"))==34 and len(rows("free"))==260
    for r in rows("mpi"):
        assert r["restored"]==(88622 if r["run"]=="e8" else 88424) and r["clock"]==0
        physical(r)
    for r in rows("free"):
        assert r["shared"] and not r["misses"]
        physical(r)
    costs,attempts = rows("native-cost"),rows("attempts")
    assert {r["run"] for r in costs}==free|paired
    assert len(attempts)==146 and len(rows("fe-cost"))==967
    for r in costs:
        name = r["run"]
        records = [v for v in attempts if v["run"]==name]
        assert len(records)==r["attempts"] and records[0]["discarded"]
        assert records[0]["step"]==records[1]["step"] and records[0]["time"]>records[1]["time"]
        assert sum(t["discarded"] for t in records)==r["discarded"]==(2 if name in free else 1)
        assert r["accepted"]*2==len(cases["as-"+name])
        assert r["solves"]==r["factors"]>0 and r["wall"]>0 and r["cpu"]>0
        assert 0<r["max_free"]<8.e-13 and all(t["ratio"]<.96 for t in records)
        for key in ("corrections","solves","pairs","discarded","factors","polishes"):
            assert sum(t[key] for t in records)==r[key]
    output = rows("reported")
    assert len(output)==130 and sum(r["count"] for r in output)==27528
    for r in output:
        stage, = [s for s in cases["as-"+r["run"]] if s["stage"] and s["step"]==r["step"]]
        assert r["dominant"]==1185 and r["maximum"]==stage["speed_all"]
        assert r["formed"]==stage["births"]
        assert abs(r["newborn"]-stage["new_rate"])<=np.spacing(r["newborn"])
    print("260 ASPECT stages, 72 restricted probes, 34 rank comparisons and 260 shared FE clocks pass.")


def activation(cases):
    assert len(cases)==59 and sum(len(g) for g in cases.values())==1622
    assert {p.stem for p in (data/"traces").glob("*.npz")}==set(cases)
    for name,stages in cases.items():
        stations(name,stages)
    sweep = rows("priority")
    assert len(sweep)==14 and {r["ns"] for r in sweep}=={7.8125,10,10.25,10.5,10.75,11,12.37542}
    for r in sweep:
        short = r["ns"]<=10.5
        assert r["new"]==(196 if short else 172)
        assert {tip for tip in tips if r[f"moves{tip}"]}==({3689,4086} if short else {3768,4007})
        a,b = [cases["fe-"+s+str(round(r["ns"]*1.e5))] for s in ("base","flip")]
        for x,y in zip(a,b,strict=True):
            for key in tips:
                assert abs(x[f"r{key}"]-y[f"r{key}"])<limits["phase"]
                assert (x[f"d{key}"]>0)==(y[f"d{key}"]>0)
    companion = rows("companion")
    assert len(companion)==5 and sum(r["count"] for r in companion)==214
    for r in companion:
        assert r["time"]==0 and max(r["ru"],r["rl"])<limits["phase"]
        assert max(r[k] for k in r if k.startswith(("f_","force","peak_f")))<limits["force"]
        assert max(r["peak_V"],r.get("V_1304",0.))<limits["speed"]
        assert max(r["peak_slip"],r["slip1217"])<limits["history"]
    values = [summary(name,g) for name,g in cases.items()]
    assert rows("intervals")==[{k:x for k,x in r.items() if x is not None} for r in values]
    by_name = {r["run"]:r for r in values}
    for group in ("u8 v8 u16 v16 u32 v32 strike normal","e16 s16 e32 s32 e64 s64","l16 g16 l32 g32"):
        selected = [by_name["fe-"+x] for x in group.split()]
        assert np.ptp([r["start"] for r in selected])<1.e-9
        assert np.ptp([r["length"] for r in selected])<1.e-12
        for key in ("established","from_low"):
            assert max(abs(r[key]/selected[-1][key]-1) for r in selected)<.01
    print("Pivot controls pass. Fine free partitions agree on both first rows, the 196 keys, timing and established slip.")


def isolation():
    assert max(abs(r["identity"]) for r in rows("steady-before"))>1.e-60
    steady = rows("steady")
    assert len(steady)==32
    for r in steady:
        assert abs(r["identity"])<1.e-60 and abs(r["mid"])<1.e-20
        assert abs(r["end"]-r["offset"]*(-1)**r["step"])<1.e-20 and r["heat"]>0
    for r in rows("affine"):
        assert -1<r["mid"]<-.99999 and abs(r["damped"])<1.e-5
        assert r["remaining"]>.9998 and r["tr_remaining"]<1.e-6
    scalar = rows("section")
    assert len(scalar)==36
    for method in ("midpoint","trbdf2"):
        fixed = [r for r in scalar if r["case"]=="fixed" and r["method"]==method]
        assert len(fixed)==9 and fixed[-1]["n"]==1024
        for key in ("end_f","peak_f","work_error","age","travel"):
            assert 3.9<fixed[-2][key]/fixed[-1][key]<4.1
    mid,tr = [next(r for r in scalar if r["case"]=="growing" and r["method"]==m and r["n"]==1024)
              for m in ("midpoint","trbdf2")]
    assert mid["peak_f"]>2.e7 and mid["peak_V"]>1 and tr["peak_f"]<.01
    assert abs(tr["defect"])<1.e-48 and tr["work_error"]<1.e-48 and tr["travel"]<1.e-49
    signed = rows("signed")
    assert len(signed)==196 and max(r["relative"] for r in signed)<1.e-11
    for r in signed:
        assert abs(r["bend"]-r["capacity_term"]-r["strain_term"])<1.e-7
        assert abs(r["force"]-r["mid"]-r["minus_old"]-r["bend"]-r["residual"])<1.e-7
        if not r["Cn"]:
            assert r["minus_old"]==r["Dn"]==0
    trace = [r for r in signed if r["run"]=="e16" and r["key"]==1304]
    assert len(trace)==16 and trace[10]["capacity_term"]<-1.e5
    assert all(r["frozen"] and abs(r["force"])>1.e5 for r in trace[11:])
    assert np.all(np.diff(np.sign([r["force"] for r in trace[10:]]))!=0)
    print("Signed moment, fixed-profile order, growing-profile response and work controls reproduced.")


def temporal(cases):
    diff = comparisons(cases)
    assert rows("differences")==diff
    gaps = {(r["run"],r["other"]) for r in diff if max(r["common_f"],r["peaks_f"])>=822}
    rates = {(r["run"],r["other"]) for r in diff if max(r["common_V"],r["peaks_V"])>=1.e-8}
    assert len(gaps)==len(diff)-1 and ("u8","normal") not in gaps
    assert rates=={("e1","s1"),("e1","e2")}
    substitution = rows("sensitivity")
    assert len(substitution)==999
    assert min(r["blocked_after"] for r in substitution)>0
    held = [r for r in substitution if r["held"]]
    assert min(r["margin"] for r in held)>0
    flips = [r for r in held if r["after"]<=0]
    assert len(flips)==2 and {r["row"] for r in flips}=={3768,4007}
    assert all((r["run"],r["other"],r["group"])==("u16","u8","all") for r in flips)
    witness = rows("witness")
    assert len(witness)==4*4*196
    for r in flips:
        at = [v for v in witness if (v["run"],v["other"],v["row"])==(r["run"],r["other"],r["row"])]
        assert len(at)==196 and abs(sum(x["reaction"] for x in at)-r["delta"])<1.e-14
    unsafe = [r for r in held if 2*abs(r["delta"])>=r["margin"]]
    assert len(unsafe)==8 and all({r["run"],r["other"]}=={"u8","u16"} for r in unsafe)
    assert {k[3:] for k,rr in cases.items() if any(x["near_after"]<=0 for x in rr)}==long_first
    print(f"{len(gaps)} temporal force comparisons exceed 822 Pa. {len(rates)} coarse rate comparisons exceed 1e-8 m/s.")
    print("Two held reactions reverse under the measured force substitution. No accepted KKT violation.")
    return bool(gaps or rates or unsafe)


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Run without Python optimization to enable all checks.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict",action="store_true",help="also require resolved endpoint forces and reactions")
    args = parser.parse_args()
    geometry()
    cases = paths()
    bracket(cases)
    replays(cases)
    activation(cases)
    isolation()
    unresolved = temporal(cases)
    if args.strict and unresolved:
        raise SystemExit("Unresolved endpoint response. Defer sustained growth.")
    print("Evidence verified with recorded temporal failures.")
