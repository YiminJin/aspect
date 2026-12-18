"""Paired contrasts from frozen offsets. SI except where marked."""
from collections import defaultdict
import csv
from pathlib import Path
import sys

import numpy as np

primary = ("3","4","4s","3h","5","4h")
wide_box = ("w3","w4")
levels = ("s002","r002","s020","r020")
amplitudes = ("M","W","A","F","T","G")
ledgers = ("wall","bulk","spring","AT1","friction","radiation","defect")
increments = (*amplitudes, *("U"+s for s in amplitudes[:-1]), *levels, "hold", *ledgers)
channels = ("W","A","UW","T","F","G",*levels)
models = ("base","I-","I+","P-","P+")


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    with path.open("w") as stream:
        names = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream,names,lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k:format(v,".13g") if isinstance(v,float) else v for k,v in row.items()})


def role(row, frozen):
    if row["mode"] == "I":
        return {1.:"base", .1:"I-", 10.:"I+"}[float(row["k"])]
    z = float(row["z"])
    return {0.:"zero", -1.:"equal-", 1.:"equal+", frozen[.1]:"P-", frozen[10.]:"P+"}[z]


def collect(root, grids):
    data = root/"data"
    frozen = {float(r["k"]):float(r["z"]) for r in read(data/"frozen.csv")}
    tables = defaultdict(list)
    for path in sorted((root/"checks").glob("*/paths.csv")):
        summary, = read(path)
        grid = summary["grid"]
        if grid not in grids:
            continue
        meta = dict(grid=grid, model=role(summary,frozen))
        assert (path.parent/"probe_cost.csv").is_file()
        for f in sorted(path.parent.glob("*.csv")):
            tables[f.stem].extend(dict(**r,model=meta["model"]) if "grid" in r else dict(**meta,**r)
                                  for r in read(f))
    expected = {(grid,name) for grid in grids for name in models}
    expected.update(("3",name) for name in ("zero","equal-","equal+"))
    assert {(r["grid"],r["model"]) for r in tables["paths"]} == expected
    for key,rows in tables.items():
        write(data/(key+".csv"), rows)


def measurements(data):
    values, changes = {}, []
    for row in read(data/"markers.csv"):
        values[row["grid"],row["model"],row["tag"]] = {k:float(row[k]) for k in increments}
    for grid,name in sorted({key[:2] for key in values}):
        for reg in ("u","x"):
            for low,high in ((60,70),(60,65),(65,70)):
                tag = f"{reg}{low}_{high}"
                lo,hi = (values[grid,name,reg+str(n)] for n in (low,high))
                delta = {k:hi[k]-lo[k] for k in increments}
                assert abs(delta["wall"]) < 1.e-9
                for field in amplitudes[:-1]:
                    assert delta[field]+1.e-16 >= abs(delta["U"+field])
                values[grid,name,tag] = delta
                changes.append(dict(grid=grid,model=name,tag=tag,**delta))
    write(data/"increments.csv",changes)
    return values


def differences(data, grids, values):
    rows, contrasts, local = [], [], []
    for grid in grids:
        for sign in ("-","+"):
            for tag in ("u60","u65","u70","u60_70","u60_65","u65_70","x60_70","x60","x65","x70"):
                base,I,P = (values[grid,name,tag] for name in ("base","I"+sign,"P"+sign))
                info = dict(grid=grid,sign=sign,tag=tag)
                for field in increments:
                    delta = P[field]-I[field]
                    percent = None
                    if field in amplitudes and base[field] > 1.e-10:
                        percent = 100*delta/base[field]
                    practical = (int(abs(delta)>.05) if field in levels else
                                 int(abs(percent)>2) if percent is not None else None)
                    contrasts.append(dict(**info,field=field,base=base[field],I=I[field],P=P[field],
                                          difference=delta,percent=percent,exceeds=practical))
                if tag not in ("u60_70","x60_70"):
                    continue
                E, den = P["M"]-I["M"], P["M"]-base["M"]
                assert abs(den) > 1.e-12
                for field in ("W","A","UW"):
                    D = P[field]-I[field]
                    slope = (P[field]-base[field])/den
                    rows.append(dict(**info,field=field,M0_nm=1.e9*base["M"],I_M_nm=1.e9*I["M"],
                        P_M_nm=1.e9*P["M"],E_nm=1.e9*E,fraction=E/base["M"],transfers=int(abs(E)<=.001*base["M"]),
                        W0_nm=1.e9*base[field],I_nm=1.e9*I[field],P_nm=1.e9*P[field],
                        D_nm=1.e9*D,percent=100*D/base[field],den_nm=1.e9*den,slope=slope,
                        leakage_nm=1.e9*slope*E,corrected_nm=1.e9*(D-slope*E)))
                    if grid == "3" and tag == "u60_70":
                        outer = values[grid,"equal"+sign,tag]
                        for origin,label in ((base,"zero_to_outer"),(P,"fit_to_outer"),(base,"zero_to_fit")):
                            end = P if label == "zero_to_fit" else outer
                            width = end["M"]-origin["M"]
                            assert abs(width)>1.e-12
                            s = (end[field]-origin[field])/width
                            local.append(dict(sign=sign,field=field,pair=label,den_nm=width*1.e9,
                                slope=s,leakage_nm=1.e9*s*E,corrected_nm=1.e9*(D-s*E)))
    write(data/"differences.csv",contrasts)
    write(data/"paired.csv",rows)
    write(data/"local_slopes.csv",local)
    return rows


def signed(x):
    """Apply the prespecified twice-range test within one specimen."""
    a,b = min(x),max(x)
    if a > 2*(b-a):
        return 1
    if -b > 2*(b-a):
        return -1
    return 0


def decision(data, groups, rows):
    results, sensitivity = [], []
    slopes = read(data/"local_slopes.csv")
    for box,grids in groups.items():
        for sign in ("-","+"):
            for tag in ("u60_70","x60_70"):
                for field in ("W","A","UW"):
                    subset = [r for r in rows if r["grid"] in grids and r["tag"] == tag
                              and r["field"] == field and r["sign"] == sign]
                    assert len(subset) == len(grids)
                    def column(name):
                        return np.array([r[name] for r in subset])
                    E,D,C,L,I,P = map(column,("E_nm","D_nm","corrected_nm","leakage_nm","I_nm","P_nm"))
                    s = max(abs(column("slope")))
                    clear = min(abs(D)) > 2*max(abs(L))
                    resolved = signed(D) != 0 and signed(D) == signed(C) and clear
                    if field == "W" and tag == "u60_70":
                        for fit in slopes:
                            if fit["sign"] == sign and fit["field"] == field:
                                trial = D-float(fit["slope"])*E
                                sensitivity.append(dict(box=box, sign=sign, pair=fit["pair"],
                                    slope=fit["slope"], minimum_nm=min(trial), maximum_nm=max(trial),
                                    twice_nm=2*np.ptp(trial), sign_test=signed(trial)))
                    for what,x,y in (("raw",D,P),("corrected",C,P-L)):
                        gap = max(min(y)-max(I),min(I)-max(y))
                        allowance = max(0.,gap/2)
                        results.append(dict(box=box,sign=sign,field=field,tag=tag,comparison=what,
                            count=len(grids),E_min=min(E),E_max=max(E),E_range=np.ptp(E),
                            minimum=min(x),maximum=max(x),span=np.ptp(x),twice=2*np.ptp(x),
                            max_leak=max(abs(L)),max_slope=s,sign_test=signed(x),resolved=int(resolved),
                            I_min=min(I),I_max=max(I),P_min=min(y),P_max=max(y),gap=gap,
                            wake_error_limit=allowance,joint_error_limit=allowance/(1+s)))
    write(data/"decision_nm.csv",results)
    write(data/"slope_sensitivity.csv",sensitivity)


def numerical_changes(data, groups, values):
    ranges, changes = [], []
    for box,grids in groups.items():
        for name in models:
            for tag in ("u60","u65","u70","u60_70","u60_65","u65_70","x60_70"):
                for field in (*amplitudes,*levels,"hold"):
                    y = [values[m,name,tag][field] for m in grids]
                    spread = max(y)-min(y)
                    pct = 100*spread/min(y) if min(y)>1.e-12 else None
                    test = int(spread>.05) if field in levels else (
                        int(pct>2) if field in amplitudes and pct is not None else None)
                    ranges.append(dict(box=box,model=name,tag=tag,field=field,low=min(y),high=max(y),
                                       spread=spread,percent=pct,exceeds=test))
        pairs = [("mesh","3","4"),("mesh","4","5"),("mesh","3h","4h"),("alignment","4","4s"),
                 ("time","3","3h"),("time","4","4h"),("mesh","w3","w4")]
        pairs.extend(("registration",m,m) for m in grids)
        for kind,m,n in pairs:
            if m not in grids or n not in grids:
                continue
            for tag in ("u60","u65","u70","u60_70","u65_70"):
                target = tag.replace("u","x") if kind == "registration" else tag
                for field in (*amplitudes,*levels,"hold"):
                    def change(model):
                        return values[n,model,target][field]-values[m,model,tag][field]
                    for sign in ("-","+"):
                        i,p = change("I"+sign),change("P"+sign)
                        changes.append(dict(box=box,kind=kind,first=m,second=n,sign=sign,tag=tag,
                                            field=field,base=change("base"),I=i,P=p,paired=p-i))
    write(data/"ranges.csv",ranges)
    write(data/"changes.csv",changes)


def intervals(data, groups):
    """Union all native core knots. Bound nonlinear front locations by monotonicity."""
    paths = defaultdict(list)
    for row in read(data/"knots.csv"):
        paths[row["grid"],row["model"]].append(row)
    rows = []
    for box,grids in groups.items():
        for low in (60,65):
            nodes = [low*1.e-6,65.e-6,70.e-6]
            samples = {}
            for m in grids:
                for name in models:
                    p = paths[m,name]
                    u = np.array([float(r["core"]) for r in p])
                    assert min(np.diff(u))>0 and u[0] <= nodes[0] and u[-1] >= nodes[2]
                    nodes.extend(u[(u>nodes[0]) & (u<nodes[2])])
                    samples[m,name] = u
            U = np.unique(nodes)
            for name in models:
                for field in (*amplitudes,*levels):
                    lower,upper = [],[]
                    for m in grids:
                        u = samples[m,name]
                        y = np.array([float(r[field]) for r in paths[m,name]])
                        if field in levels:
                            assert min(np.diff(y))>=-1.e-12
                            j = np.searchsorted(u,U[1:])
                            assert np.all(j == np.searchsorted(u,U[:-1],side="right"))
                            lower.append(y[j-1])
                            upper.append(y[j])
                        else:
                            v = np.interp(U,u,y)
                            lower.append(v)
                            upper.append(v)
                    bottom = np.min(lower,axis=0)
                    spread = np.max(upper,axis=0)-bottom
                    relative = field in amplitudes
                    if relative:
                        assert min(bottom)>0
                    metric = spread/bottom if relative else spread
                    j = metric.argmax()
                    rows.append(dict(box=box,start=low,knots=len(U),model=name,field=field,
                                     worst=U[j],spread=spread[j],percent=100*metric[j] if relative else None,
                                     exceeds=int(metric[j]>(.02 if relative else .05))))
    write(data/"interval.csv",rows)


def mechanism(data,grids):
    direct = {}
    for row in read(data/"sites.csv"):
        direct[row["grid"],row["model"],row["tag"],row["site"]] = row
    rows = []
    for grid in grids:
        for site in ("150","175","225"):
            for tag in ("u60","u65","u70"):
                for sign,key in (("-","low"),("+","high")):
                    base,I,P = [direct[grid,m,tag,site] for m in ("base","I"+sign,"P"+sign)]
                    ri,rp,equal = (float(base[m+key]) for m in ("I","P","unitP"))
                    rows.append(dict(grid=grid,site=site,sign=sign,tag=tag,replay_I=ri,replay_P=rp,
                                     replay_equal_P=equal,replay_difference=rp-ri,
                                     coupled_difference=float(P["R"])-float(I["R"]),
                                     speed_difference=float(P["V"])-float(I["V"]),
                                     clock_I=I["theta"],clock_P=P["theta"],
                                     fraction_I=I["fraction"],fraction_P=P["fraction"]))
    write(data/"mechanism.csv",rows)


def pilot(data,values):
    rows = []
    def record(model,field,value,expected):
        rows.append(dict(model=model,field=field,observed=value,reference=expected,
                         discrepancy=value-expected))
    for name,target in zip(("base","I-","I+","equal-","equal+"),
                           (2.00719,2.09660,1.91019,2.12585,1.89471)):
        record(name,"M_um",values["3",name,"u60_70"]["M"]*1.e6,target)
    for sign,z,e,d,g,r in (("-",-.753562,-.65,51.8,.16,-.162),("+",.862373,-.26,-67.5,-.13,.184)):
        row, = [v for v in read(data/"frozen.csv") if (float(v["z"])<0) == (sign=="-")]
        record(sign,"z",float(row["z"]),z)
        base,I,P = [values["3",m,"u60_70"] for m in ("base","I"+sign,"P"+sign)]
        record(sign,"E_nm",(P["M"]-I["M"])*1.e9,e)
        record(sign,"D_nm",(P["W"]-I["W"])*1.e9,d)
        record(sign,"gain_pct",100*(P["G"]-I["G"])/base["G"],g)
        site, = [v for v in read(data/"mechanism.csv") if v["grid"]=="3" and v["sign"]==sign
                 and v["tag"]=="u70" and v["site"]=="150"]
        record(sign,"friction_MPa",float(site["coupled_difference"])*1.e-6,r)
    write(data/"pilot.csv",rows)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    data = root/"data"
    groups = {"6x4":primary}
    if sys.argv[2:] == ["wide"]:
        groups["8x4"] = wide_box
    elif sys.argv[2:] == ["pilot"]:
        groups = {"6x4":("3",)}
    grids = sum(groups.values(),())
    collect(root,grids)
    values = measurements(data)
    pairs = differences(data,grids,values)
    mechanism(data,grids)
    pilot(data,values)
    if len(grids)>1:
        decision(data,groups,pairs)
        numerical_changes(data,groups,values)
        intervals(data,groups)
