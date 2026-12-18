"""Certify native histories and compare fixed-β pairs separately from mirrors."""
from pathlib import Path
import sys

import numpy as np

from archive import archived,jobs,previous,table,save,verify
from campaign import digest
from records19b2 import certificate,opposite,check_physics
from summary19 import cost
import decisions19

tags = ("t40","t44","u70")


def matched_flat(name):
    grid,bend,beta,*suffix = name.split("_")
    if bend=="f":
        return name
    if suffix==["q"]:
        assert grid=="3" and beta=="0"
        return "3_f_0_split_q"
    assert not suffix
    if beta!="0":
        return grid+"_f_"+beta
    return "3_f_0_split" if grid=="3" else grid+"_f_0_ref"


def check_mirror(row,name,steps):
    assert row["plus"]==name and row["minus"]==opposite(name)
    assert int(row["stages"])==2*(steps+1) and int(row["step"])==steps
    for tol,keys in [(1.e-7,"d central_d theta"),(1.e-11,"ux uy central_u local slip travel central_slip"),
                     (1.,"pressure field_normal field_T central_p f"),(1.e-12,"birth time"),(1.e-6,"V")]:
        assert max(float(row[k]) for k in keys.split())<tol,(name,keys)


def certify(root,out):
    verify()
    data = root/"data"
    names = archived+list(jobs.values())
    states = {r["name"]:int(r["steps"]) for r in table(previous/"data/native.csv")}
    native,physical,costs,failures,entries = [],[],[],[],[]
    for index,name in jobs.items():
        record = certificate(root,index)
        saved, = table(data/("verified-"+name+".csv"))
        assert all(str(v)==saved[k] for k,v in record.items())
        states[name] = int(record["steps"])
        folder = root/"work"/name
        native.append({k:v for k,v in record.items() if not k.endswith("_hash")})
        physical.append(check_physics(folder))
        costs.append(dict(**cost(folder),check_cpu_s=saved["check_cpu_s"]))
        release = table(folder/"release.csv")
        entries.append(dict(name=name,births=len(set(r["step"] for r in release)),rows=len(release),
                            width=max(float(r["width"]) for r in release),
                            max_low=max(float(r["low"]) for r in release),
                            max_high=max(float(r["high"]) for r in release),
                            min_C=min(float(r["min_C"]) for r in release),
                            min_age=min(float(r["min_age"]) for r in release)))
        if costs[-1]["retries"]:
            attempts = table(folder/"retries.csv")
            assert len(attempts)==costs[-1]["retries"]
            stages = table(folder/"audit.csv")
            for j,r in enumerate(attempts,1):
                step = int(r["step"])
                end = stages[2*step-1]
                parent = folder/f"split{j}.npz"
                failures.append(dict(name=name,**r,retry_time=end["time"],ratio=end["ratio"],
                                     work=end["wall_error"],parent=digest(parent)))
    mirrors = []
    for name in states:
        if name not in names or ("_p_" not in name and not name.endswith(("_f_1","_split","_split_q"))):
            continue
        fresh = name not in archived
        path = (data if fresh else previous/"data")/("mirror-"+name+".csv")
        if fresh:
            receipt, = table(data/("checked-"+name+".csv"))
            assert receipt==dict(plus=name,minus=opposite(name),sha=digest(path))
        row, = table(path)
        assert states[name]==states[opposite(name)]
        check_mirror(row,name,states[name])
        mirrors.append(row)
    assert len(mirrors)==13
    for key,rows in (("native",native),("physical",physical),("cost",costs),("failure",failures),
                     ("release",entries),("mirror",mirrors)):
        if rows:
            save(out/(key+".csv"),rows)
    return names


def combine(root,out,names):
    scratch = root/"combined"
    scratch.mkdir(exist_ok=True)
    for key in ("samples","passages","profiles","centroid"):
        file = key+".csv"
        rows = [r for r in table(previous/"data"/file) if r["name"] in names]
        for name in names:
            if name not in archived:
                rows.extend(table(root/"work"/name/file))
        assert set(r["name"] for r in rows)==set(names)
        save(scratch/file,rows)
    # Reuse the original definitions, replacing only its comparator lookup.
    decisions19.straight = lambda name,available:matched_flat(name)
    decisions19.progress(scratch)
    save(out/"extension.csv",table(scratch/"extension.csv"))
    save(out/"matched.csv",table(scratch/"matched.csv"))
    markers = table(scratch/"progress.csv")
    index = {(r["name"],r["side"],r["x"]):r for r in markers}
    passage = []
    for r in markers:
        if float(r["x"]) in (2.25,2.4,2.5,2.75):
            flat = matched_flat(r["name"])
            f = index[flat,r["side"],r["x"]]
            delay = float(r["upper"])-float(f["upper"]) if r["upper"] and f["upper"] else ""
            passage.append(dict(**r,flat=flat,delay=delay))
    save(out/"passage.csv",passage)
    return scratch


def observations(root,scratch,names):
    data = root/"data"
    manufactured = table(data/"manufactured.csv")
    bias = dict(mass=max(abs(float(r["even_mm_12"])) for r in manufactured),
                center_mm=max(float(r["profile_mm_96"]) for r in manufactured),ridge_mm=0.,
                normal=max(float(r["normal_mm"]) for r in manufactured),
                normal020=max(float(r["normal_center_mm"]) for r in manufactured))
    cart = {}
    for r,label,x,value,fine in decisions19.points(scratch):
        if label=="mass":
            bias[label] = max(bias[label],abs(r["even_mm"]))
        key = (r["tag"],label,x)
        cart.setdefault(key,{}).setdefault((r["name"],int(r["side"])),{})[fine] = value
    values = {}
    for key,rows in cart.items():
        for identity,pair in rows.items():
            assert set(pair)=={False,True}
            sampling = abs(pair[True]-pair[False])
            values.setdefault(key,{})[identity] = ([pair[True]],sampling)
    for name in names:
        for r in table(data/("parts-"+name+".csv")):
            if r["tag"] not in tags:
                continue
            tag,identity = r["tag"],(name,int(r["side"]))
            y,error = values[tag,"mass",0.][identity]
            gap = abs(y[0]-float(r["y_mm"]))
            assert gap<1.e-5 and float(r["equal_mm2"])>0 and float(r["mass_mm2"])>0
            values[tag,"mass",0.][identity] = (y,max(gap,error,float(r["err_y_mm"])))
            values.setdefault((tag,"normal",0.),{})[identity] = ([float(r["normal"])],float(r["err_normal"]))
        for r in table(data/("feet-"+name+".csv")):
            if r["where"]!="exact" or r["tag"] not in tags:
                continue
            key = (r["tag"],"normal020",float(r["x"]))
            identity = (name,int(r["side"]))
            traces,_ = values.setdefault(key,{}).get(identity,([],0.))
            traces.append(float(r["center"]) if r["center"] and float(r["mass_mm"])>0 else np.nan)
            values[key][identity] = (traces,np.ptp(traces))
    return bias,values


def decide(out,names,bias,values):
    tests,pairs = [],[]
    positive = [n for n in names if "_p_" in n]
    assert len(positive)==9
    for (tag,label,x),rows in sorted(values.items()):
        key = dict(tag=tag,measure=label,x=x)
        errors,false,response = [],[],[]
        complete = True
        for name in names:
            for side in (1,-1):
                data,error = rows.get((name,side),([np.nan],np.nan))
                if np.isfinite(data).all() and np.isfinite(error):
                    errors.append(error)
                    if "_f_" in name:
                        false.extend(abs(np.array(data)))
                else:
                    complete = False
        for p in positive:
            m,f = p.replace("_p_","_m_"),matched_flat(p)
            for side in (1,-1):
                samples = [rows.get((n,side),([np.nan],np.nan))[0] for n in (p,m,f)]
                if len(set(map(len,samples)))!=1:
                    complete = False
                    continue
                for j,(a,b,c) in enumerate(zip(*samples)):
                    d = side*(a-b)/2
                    pairs.append(dict(**key,plus=p,minus=m,flat=f,side=side,trace=j,
                        yp=a,ym=b,yf=c,plus_flat=a-c,minus_flat=b-c,common=(a+b)/2,oriented=d))
                    if np.isfinite([a,b,c]).all():
                        response.append(d)
                    else:
                        complete = False
        low,high = (min(response),max(response)) if response else (np.nan,np.nan)
        coherent = low*high>0
        amplitude = min(map(abs,response),default=np.nan)
        sampling = max(errors,default=np.nan)
        baseline = max(false,default=np.nan)
        threshold = 2*(high-low+sampling+baseline+bias[label])
        passed = complete and coherent and amplitude>threshold and label!="ridge_mm"
        tests.append(dict(**key,samples=len(response),minimum=low,maximum=high,
                          min_abs=amplitude,spread=high-low,flat=baseline,sampling=sampling,
                          manufactured=bias[label],threshold=threshold,coherent=int(coherent),
                          complete=int(complete),clears=int(passed)))
    save(out/"tests.csv",tests)
    save(out/"pairs.csv",pairs)


def refinement(out):
    """Isolate one numerical change at a time using matched comparators."""
    rows = table(out/"pairs.csv")
    results = []
    for base,changed,label in (("3_p_0","3h_p_0","time"),("3_p_0","4_p_0","mesh"),
                               ("4_p_0","4s_p_0","strike"),("3_p_0","3_p_0_q","quadrature"),
                               ("3_p_1","4_p_1","mesh_beta_p"),("3_p_-1","4_p_-1","mesh_beta_m"),
                               ("3_p_0","3_p_1","warp_p"),("3_p_0","3_p_-1","warp_m"),
                               ("4_p_0","4_p_1","fine_warp_p"),("4_p_0","4_p_-1","fine_warp_m")):
        for tag in tags:
            for measure in ("mass","normal"):
                for side in ("1","-1"):
                    def point(n):
                        sample, = [r for r in rows if r["tag"]==tag and r["measure"]==measure
                                   and r["side"]==side and r["plus"]==n]
                        return sample
                    a,b = point(base),point(changed)
                    delta = {k:float(b[k])-float(a[k]) for k in
                             ("oriented","yp","ym","yf","plus_flat","minus_flat","common")}
                    results.append(dict(test=label,tag=tag,side=side,measure=measure,base=base,
                                        changed=changed,flat_a=a["flat"],flat_b=b["flat"],**delta))
    save(out/"refinement.csv",results)


if __name__=="__main__":
    root = Path(sys.argv[1])
    out = root/"review"
    out.mkdir(exist_ok=True)
    names = certify(root,out)
    scratch = combine(root,out,names)
    decide(out,names,*observations(root,scratch,names))
    refinement(out)
