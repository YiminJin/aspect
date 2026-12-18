"""Contrast paired increments at fixed material inputs. All lengths here are nm."""
from itertools import product

import numpy as np

from archives import keys, root, data, table, save
from contrast import write, primary, wide_box

groups = {"6x4":primary,"8x4":wide_box}
observers = [("internal","slip"), *product(("internal","axis"),("0.5","1","1.5"))]


def collect(name):
    return [r for grid in keys for r in table(root/f"{name}-{grid}.csv")]


def signals():
    measurements = {}
    rows = collect("signals")
    for r in rows:
        identity = r["grid"],r["model"],r["trigger"],float(r["h"])
        values = {k:float(r[k]) for k in ("M","W","window")}
        if identity[-1] == 4:
            assert not any(values.values())
        else:
            measurements[identity] = values
    for r in table(data/"internal.csv"):
        measurements[r["grid"],r["model"],"internal","slip"] = dict(
            M=float(r["M"])*1.e9,W=float(r["W"])*1.e9,window=float(r["A"])*1.e9)
    for r in table(data/"chosen.csv"):
        assert abs(measurements["3",r["source"],"axis",1.]["M"]-float(r["M_nm"])) < 1.e-8
    return measurements


def slope(b,a,field):
    return (b[field]-a[field])/(b["M"]-a["M"])


def pair(i,p,unit,field):
    E = p["M"]-i["M"]
    D = p[field]-i[field]
    s = slope(p,unit,field)
    return dict(M0=unit["M"],MI=i["M"],MP=p["M"],WI=i[field],WP=p[field],
                E=E,matched=int(abs(E) <= .001*unit["M"]),D=D,
                denominator=p["M"]-unit["M"],s=s,leak=s*E,C=D-s*E)


def sign_test(x):
    if np.min(abs(x)) > 2*np.ptp(x):
        return int(np.sign(x[0]))
    return 0


def gap(a,b):
    return max(b.min()-a.max(),a.min()-b.max())


def resolution(rows):
    def values(k):
        return np.array([r[k] for r in rows])
    E,D,C = map(values,("E","D","C"))
    w,p,q = values("WI"),values("WP"),values("WP")-values("leak")
    maximum = max(abs(values("s")))
    repeat = sign_test(D) == sign_test(C) != 0
    robust = min(abs(D)) > 2*max(abs(values("leak")))
    smaller = min(gap(w,p),gap(w,q))
    return dict(n=len(rows),matches=sum(values("matched")),Elo=min(E),Ehi=max(E),
                Dlo=min(D),Dhi=max(D),twice_D=2*np.ptp(D),raw=sign_test(D),
                Clo=min(C),Chi=max(C),twice_C=2*np.ptp(C),corrected=sign_test(C),
                slo=min(values("s")),shi=max(values("s")),max_leak=max(abs(values("leak"))),
                leakage_pass=int(robust),paired=int(repeat and robust),
                Ilo=min(w),Ihi=max(w),Plo=min(p),Phi=max(p),Qlo=min(q),Qhi=max(q),
                gap=gap(w,p),corrected_gap=gap(w,q),wake_limit=max(0.,smaller/2),
                equal_limit=max(0.,smaller/(2*(1+maximum))))


def comparisons(values):
    pairs,tests,alternate = [],[],[]
    for box,(trigger,h),field,side in product(groups,observers,("W","window"),("-","+")):
        meta = dict(box=box,trigger=trigger,h=h,field=field,side=side)
        rows = []
        def get(grid,model):
            return values[grid,model,trigger,h if h == "slip" else float(h)]
        for grid in groups[box]:
            row = pair(get(grid,"I"+side),get(grid,"P"+side),get(grid,"base"),field)
            rows.append(row)
            pairs.append(dict(**meta,grid=grid,**row))
        tests.append(dict(**meta,**resolution(rows)))
        if box == "6x4":
            # Local alternatives in the original bracket. Hold the slope fixed
            # across grids for this sensitivity check only.
            for start,end in (("base","P"+side),("base","equal"+side),("P"+side,"equal"+side)):
                a,b = get("3",start),get("3",end)
                s = slope(b,a,field)
                C = np.array([r["D"]-s*r["E"] for r in rows])
                w = np.array([r["WI"] for r in rows])
                alternate.append(dict(**meta,start=start,end=end,denominator=b["M"]-a["M"],
                                      slope=s,Clo=min(C),Chi=max(C),sign=sign_test(C),
                                      corrected_gap=gap(w,w+C),
                                      max_leak=max(abs(s*r["E"]) for r in rows)))
    return pairs,tests,alternate


def shifted(pairs):
    readings = {(r["grid"],r["model"],float(r["h"]),int(r["lo_nm"]),int(r["hi_nm"])):r
                for r in collect("shifts")}
    result = []
    for row in pairs:
        if row["trigger"] != "axis":
            continue
        meta = {k:row[k] for k in ("box","grid","side","h","field")}
        for amplitude in (1,5,10):
            for lo,hi in product((-amplitude,amplitude),repeat=2):
                change = {}
                for model in ("I","P"):
                    new = readings[row["grid"],model+row["side"],float(row["h"]),lo,hi]
                    dM = float(new["M"])-row["M"+model]
                    dW = float(new[row["field"]])-row["W"+model]
                    change["dM"+model] = dM
                    change["dW"+model] = dW
                    change["dR"+model] = dW-row["s"]*dM
                result.append(dict(**meta,lo=lo,hi=hi,**change,
                                   dC=change["dRP"]-change["dRI"]))
    return result


def budgets(tests,changes):
    for row in tests:
        if row["trigger"] != "axis":
            continue
        meta = {k:row[k] for k in ("box","side","h","field")}
        matching = [r for r in changes if all(r[k] == v for k,v in meta.items())]
        for amplitude in (1,5,10):
            subset = [r for r in matching if abs(r["lo"]) == amplitude]
            assert len(subset) == 4*row["n"]
            def peak(key):
                return max(abs(r[key]) for r in subset)
            common = peak("dC")
            together = max(abs(r[k]) for r in subset if r["lo"] == r["hi"] for k in ("dRI","dRP"))
            worst = max(peak("dRI"),peak("dRP"))
            s = max(abs(row["slo"]),abs(row["shi"]))
            half = row["wake_limit"]
            yield dict(**meta,amplitude=amplitude,max_I=peak("dRI"),max_P=peak("dRP"),
                       max_common=common,max_together=together,half_gap=half,equal_at_zero=row["equal_limit"],
                       together_limit=max(0.,half-together)/(1+s),
                       sampled_limit=max(0.,half-worst)/(1+s))


def diagnostics():
    from gauges import spacings,sites
    history = collect("history")
    phase = collect("phase")
    summary = []
    for h,site in product(spacings,sites):
        def here(rows):
            return [r for r in rows if float(r["h"]) == h and r["site"] == site]
        records = here(history)
        bounds = here(phase)
        assert len(records) == 43 and len(bounds) == 86
        summary.append(dict(h=h,site=site,affine_um=records[0]["affine_um"],
                            negative=sum(int(r["negative"]) for r in records),
                            min_step_nm=min(float(r["min_step_nm"]) for r in records),
                            phase_min=min(float(r["minimum"]) for r in bounds),
                            phase_max=max(float(r["maximum"]) for r in bounds),
                            all_damaged=sum(float(r["minimum"]) > 0 for r in bounds),
                            any_damaged=sum(float(r["maximum"]) > 0 for r in bounds)))
    write(data/"positions.csv",summary)
    reversals = []
    for record in history:
        if not int(record["negative"]):
            continue
        grid,model = record["grid"],record["model"]
        h,site = float(record["h"]),record["site"]
        with np.load(root/f"{grid}-{model}.npz") as raw:
            t = raw["t"]
            v = raw["signal"][:,spacings.index(h),list(sites).index(site)]
            for j in np.flatnonzero(np.diff(v) < 0):
                reversals.append(dict(grid=grid,model=model,h=h,site=site,left=t[j],right=t[j+1],
                                      start_nm=v[j]*1.e9,change_nm=(v[j+1]-v[j])*1.e9))
    write(data/"reversals.csv",reversals)
    write(data/"partition.csv",[r for r in collect("terms") if r["grid"] == "3" and r["model"] == "base"])
    timing = collect("timing")
    assert len(timing) == 43*24 and all(r["status"] == "unique" for r in timing)
    print("Perturbed crossing slopes",*[f(float(r["slope_m_s"]) for r in timing) for f in (min,max)])
    print("Hold endpoints",sum(int(r["samples"]) for r in history)//16)
    print("CPU seconds sampling",sum(float(r["cpu"]) for r in history)/16)


if __name__ == "__main__":
    diagnostics()
    for name in ("signals","gates","checks"):
        write(data/(name+".csv"),collect(name))
    pairs,tests,alternate = comparisons(signals())
    changes = shifted(pairs)
    save(data/"pairs.csv",pairs)
    write(data/"tests.csv",tests)
    write(data/"slopes.csv",alternate)
    write(data/"trigger.csv",changes)
    write(data/"budget.csv",list(budgets(tests,changes)))
    for test in tests:
        if test["field"] == "W" and test["h"] == "1":
            print(*(test[k] for k in ("box","trigger","side","raw","corrected","leakage_pass","paired")))
