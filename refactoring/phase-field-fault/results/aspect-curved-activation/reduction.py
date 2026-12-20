"""Offline interval summaries from the archived station traces. All quantities in SI."""
from collections import defaultdict
import csv
import gzip
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
data = here/"data"
tips = (3689,4007,4086,3768)
names = "C D Cf U f V theta travel".split()
text = {"run","case","source","method","probe","other","group"}


def rows(name):
    file = data/(name+".csv")
    with (file.open() if file.exists() else gzip.open(str(file)+".gz","rt")) as stream:
        return [{k:(x if k in text or x in ("native","recovered") else (float(np.longdouble(x)) if k in ("new_f","new_rate") else float(x)))
                 for k,x in r.items() if x} for r in csv.DictReader(stream)]


def paths():
    result = defaultdict(list)
    for r in rows("stages"):
        result[r["source"]+"-"+r["run"]].append(r)
    return result


def trace(name):
    with np.load(data/"traces"/(name+".npz")) as archive:
        return archive["keys"],archive["trace"]


def switches(stages):
    # The interval ends at the first positive coefficient, including midpoints.
    first = next(i for i,r in enumerate(stages) if r["births"])
    new = stages[first]
    left = new["time"]-new["dt"]/2
    moved = next((i for i,r in enumerate(stages) if r["d4007"]>0),None)
    if moved is None or moved==first:
        return left,None,None
    return left,stages[moved-1]["time"],stages[moved]["time"]


def summary(name,stages):
    keys,a = trace(name)
    origin,lower,upper = switches(stages)
    end = stages[-1]
    grant = next((r["established"] for r in stages if r["grant"] and r["stage"]),0.)
    result = dict(run=name,n=len(stages)//2,time=end["time"],start=origin,lower=lower,upper=upper,
                  formed=int(end["births"]),length=end["width"],established=end["established"],
                  from_low=end["established"]-grant,rate_all=max(r["speed_all"] for r in stages),
                  increment=max(r["new_increment"] for r in stages),
                  wall_work=sum(r.get("external",0.) for r in stages),
                  defect=sum(r.get("defect",0.) for r in stages))
    result.update({f"peak_{k}_{label}":np.max(abs(a[j::2,i]))
                   for label,j in (("mid",0),("end",1)) for i,k in enumerate(names)})
    if 1304 in keys and a[-1,6,keys==1304][0]>0:
        f = a[:,4,keys==1304].ravel()
        result.update(final1304=f[-1],peak1304=max(abs(f[1::2])))
    return result


def common(runs,left,right):
    """Compare endpoint fields and per-key interval peaks. A shared key is required."""
    ids,a = trace("fe-"+left)
    other,b = trace("fe-"+right)
    assert np.array_equal(ids,other)
    lhs,rhs = [runs["fe-"+n][1::2] for n in (left,right)]
    assert abs(lhs[-1]["time"]-rhs[-1]["time"])<=4*np.spacing(rhs[-1]["time"])
    compare = []
    for i,x in enumerate(lhs):
        j = min(range(len(rhs)),key=lambda j:abs(x["time"]-rhs[j]["time"]))
        if abs(x["time"]-rhs[j]["time"])<=4*np.spacing(x["time"]) and x["births"]:
            assert np.array_equal(a[2*i+1,6]>0,b[2*j+1,6]>0)
            compare.append((2*i+1,2*j+1))
    p,q = np.array(compare).T
    assert p[-1]==len(a)-1 and q[-1]==len(b)-1
    final = abs(a[-1]-b[-1]).max(axis=1)
    error = abs(a[p]-b[q]).max(axis=(0,2))
    peak = abs(abs(a[1::2]).max(axis=0)-abs(b[1::2]).max(axis=0)).max(axis=1)
    result = dict(run=left,other=right,shared=len(p))
    for label,values in (("end",final),("common",error),("peaks",peak)):
        result.update({f"{label}_{key}":val for key,val in zip(names,values)})
    return result


def comparisons(runs):
    pairs = ([(f"e{n}",f"s{n}") for n in (1,2,4,8,16,32,64)]
             +[(f"e{n}",f"e{2*n}") for n in (1,2,4,8,16,32)]
             +[(f"l{n}",f"g{n}") for n in (8,16,32)]
             +[("l8","l16"),("l16","l32"),("u4","u8"),("u8","u16"),("u16","u32"),
               ("u8","v8"),("u16","v16"),("u32","v32"),("u8","normal")])
    return [common(runs,x,y) for x,y in pairs]


def write(name,records):
    with (data/(name+".csv")).open("w") as stream:
        w = csv.DictWriter(stream,list(dict.fromkeys(k for r in records for k in r)),lineterminator="\n")
        w.writeheader()
        w.writerows(records)


if __name__=="__main__":
    cases = paths()
    write("intervals",[summary(name,stages) for name,stages in cases.items()])
    write("differences",comparisons(cases))
