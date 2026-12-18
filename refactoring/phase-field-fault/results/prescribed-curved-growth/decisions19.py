"""Finite progress, late growth and signed deflection have separate tests."""
from pathlib import Path
import sys
import numpy as np
from chart import table, save

tags = ("t40","t44","u70")
markers = (1.75,2.25,2.40,2.50,2.75)


def numbers(records):
    for row in records:
        yield {k:(v if k in ("name","test","tag") else float(v) if v else np.nan) for k,v in row.items()}


def select(dest,key):
    return list(numbers(table(dest/(key+".csv"))))


def specimens(dest):
    return [r["name"] for r in table(dest/"native.csv") if not r["name"].endswith(("strong","weak"))]


def registered(dest):
    samples = select(dest,"samples")
    return {r["name"]:{(int(t["side"]),t["tag"]):t for t in samples if t["name"]==r["name"]}
            for r in samples if r["side"]==1 and r["tag"]=="t0"}


def straight(name,available):
    grid,bend,beta,*rest = name.split("_")
    flat = grid+"_f_"+beta
    if flat not in available and flat+"_ref" in available:
        flat += "_ref"
    return flat


def progress(dest):
    obs = registered(dest)
    entries = {(r["name"],r["side"],r["x"],r["test"]):r for r in select(dest,"passages")}
    profiles = {(r["name"],r["side"],r["x"]):r for r in select(dest,"profiles")
                if r["tag"]=="t44" and r["order"]==96}
    rows,late,matched = [],[],[]
    for n in obs:
        if n.endswith(("weak","strong")):
            continue
        for side in (-1,1):
            def at(tag):
                return obs[n][side,tag]
            flat = straight(n,obs)
            for x in markers:
                joint = entries[n,side,x,"joint"]
                exact = entries[n,side,x,"exact"]
                clock = entries[n,side,x,"formed"]
                profile = profiles.get((n,side,x),{})
                record = dict(name=n,side=side,x=x,xi=joint["xi"],time=clock["birth"],
                              lower=joint["lower"],upper=joint["upper"],exact=exact["upper"],
                              s44=at("t44")["s020"],width=profile.get("width_mm",""),
                              slip=at("t44").get("slip"+str(x),""),
                              travel=at("t44").get("travel"+str(x),""))
                for key in ("signed","travel","trace002","trace020"):
                    record["time_"+key] = entries[n,side,x,key]["upper"]
                record["met"] = int(joint["upper"]<=(40 if x==2.25 else 44)+1.e-12)
                rows.append(record)
            for tag in ("t40","t44","u60","u65","u70"):
                data = obs[n].get((side,tag),{})
                other = obs.get(flat,{}).get((side,tag),{})
                rec = dict(name=n,side=side,tag=tag,flat=flat)
                for key in ("us","s020","s002","r020","r002","gain","mean"):
                    rec[key] = data.get(key,np.nan)
                    rec["delta_"+key] = rec[key]-other.get(key,np.nan)
                matched.append(rec)
            for key in ("002","020"):
                for mode,x,y in (("trace","s"+key,"r"+key),("arc","arc"+key,"r"+key),
                                 ("xy8","x"+key+"_8","y"+key+"_8"),
                                 ("xy16","x"+key+"_16","y"+key+"_16")):
                    dx,dy = [at("t40")[k]-at("t28")[k] for k in (x,y)]
                    late.append(dict(name=n,side=side,level=key,mode=mode,along=dx,
                                     across=dy,difference=dx-dy))
    save(dest/"progress.csv",rows)
    save(dest/"matched.csv",matched)
    save(dest/"direction.csv",late)
    comparison = []
    for family in ("flat","bent"):
        for key in ("002","020"):
            for mode in ("trace","arc","xy16"):
                subset = [r for r in late if ("_f_" in r["name"])==(family=="flat") and r["level"]==key]
                series = [r["difference"] for r in subset if r["mode"]==mode]
                if not series:
                    continue
                change = 0.
                if mode=="xy16":
                    coarse = [r["difference"] for r in subset if r["mode"]=="xy8"]
                    change = max(abs(a-b) for a,b in zip(coarse,series))
                spread = max(series)-min(series)
                threshold = 2*max(.05,spread,change)
                comparison.append(dict(family=family,level=key,mode=mode,sides=len(series),
                    minimum=min(series),maximum=max(series),spread=spread,sampling=change,
                    threshold=threshold,clears=int(min(series)>threshold)))
    save(dest/"extension.csv",comparison)


def points(dest):
    """The same beta pair isolates alpha. Also keep individual flat corrections."""
    for r in select(dest,"centroid"):
        assert r["mass"]>0
        yield r,"mass",0.,r["mm"],r["order"]==12
    for r in select(dest,"profiles"):
        for k in ("center_mm","ridge_mm"):
            yield r,k,r["x"],r[k],r["order"]==96


def steering(dest):
    available = registered(dest)
    pairs = []
    for p in specimens(dest):
        if "_p_" in p:
            m = p.replace("_p_","_m_")
            f = straight(p,available)
            pairs.append((p,m,f))
    measures = {}
    observations = select(dest,"observation")
    bias = {"mass":max(abs(r["even_mm_12"]) for r in observations),
            "center_mm":max(r["profile_mm_96"] for r in observations),"ridge_mm":0.}
    flat = {}
    for r,label,x,v,fine in points(dest):
        key = (label,x,r["tag"])
        if label=="mass":
            bias[label] = max(bias[label],abs(r["even_mm"]))
        if fine and "_f_" in r["name"] and np.isfinite(v):
            flat[key] = max(flat.get(key,0.),abs(v))
        measures.setdefault(key,{})[r["name"],r["side"],fine] = v
    results,tests = [],[]
    required = {"3_p_0","4_p_0","3h_p_0","4s_p_0","3_p_-1","3_p_1"}
    mirrors = set()
    for path in dest.glob("mirror-*.csv"):
        mirrors.add(table(path)[0]["plus"])
    for (label,x,tag),values in measures.items():
        observed = []
        errors = []
        complete = required.issubset(mirrors) and "3_f_1" in mirrors
        for p,m,f in pairs:
            for side in (1,-1):
                def point(name,fine=True):
                    return values.get((name,side,fine),np.nan)
                yp,ym,y0 = point(p),point(m),point(f)
                valid = np.isfinite([yp,ym,y0]).all()
                for name in (p,m,f):
                    if np.isfinite(point(name)):
                        errors.append(abs(point(name)-point(name,False)))
                D = .5*(yp-ym)
                row = dict(name=p,minus=m,flat=f,side=side,tag=tag,measure=label,x=x,
                           plus_mm=yp,minus_mm=ym,flat_mm=y0,common_mm=.5*(yp+ym),D_mm=D,
                           plus_flat=yp-y0,minus_flat=ym-y0)
                results.append(row)
                if valid:
                    observed.append(side*D)
                elif p in required:
                    complete = False
        if not observed:
            continue
        low = min(abs(v) for v in observed)
        spread = max(observed)-min(observed)
        sign = np.sign(observed[0])
        coherent = all(sign*np.sign(v)>0 for v in observed)
        # A change under Q2 interpolation counts even if exact quadrature is used.
        sampling = max(errors) if np.isfinite(errors).all() else np.inf
        false = flat.get((label,x,tag),np.inf)
        threshold = 2*(spread+false+sampling+bias[label])
        passed = bool(complete and coherent and low>threshold and label!="ridge_mm")
        tests.append(dict(tag=tag,measure=label,x=x,sides=len(observed),min_abs=low,
                    minimum=min(observed),maximum=max(observed),spread=spread,flat=false,
                    sampling=sampling,manufactured=bias[label],threshold=threshold,
                    coherent=int(coherent),complete=int(complete),clears=int(passed)))
    if results:
        save(dest/"pairs.csv",results)
    if tests:
        save(dest/"steering.csv",tests)


if __name__=="__main__":
    data = Path(sys.argv[1])
    progress(data)
    steering(data)
