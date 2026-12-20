"""Shared-clock comparisons of observations. No interpolation or phase alignment."""
from functools import lru_cache
import csv
import numpy as np

from timing_paths import baseline, root, prior
from clock_errors import ids, young, history as recent, History, fields, read, tips

work = ("external","friction","radiation","obstacle","raw","numerical")
ramps = ("r1","r2","r4","r8x","r8")
arrivals = [s+"_u64-4" for s in ramps]
refs = ("a128","v128","a256","v256")


def series(source):
    return [source+"_"+label for label in refs]


def directory(name):
    return (root if (root/"fe"/name).is_dir() else prior)/"fe"/name


def file(name,step):
    if not step:
        return directory(name)/"start.npz"
    fmt = "04" if name in ramps else "03"
    return directory(name)/f"step{step:{fmt}}.npz"


@lru_cache(None)
def track(name):
    if name in ramps:
        with np.load(root/"audit"/(name+".npz")) as z:
            v = History.__new__(History)
            v.name,v.x = name,z["trace"]
        v.rows = read(root/"audit"/(name+".csv"))
        v.t = np.array([row["time"] for row in v.rows])
        return v
    if (root/"audit"/(name+".npz")).exists():
        return recent(name)
    return History(name,baseline/"data/audit")


def write(name,records):
    rows = list(records)
    assert rows,name
    path = root/(name+".csv")
    with path.open("w") as f:
        w = csv.DictWriter(f,sorted(set().union(*rows)),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def column(a,key):
    return np.array([r[key] for r in a.rows])


def ledger(a,key):
    """The g contribution starts from n. The e contribution includes g."""
    w = column(a,key)
    return w+np.repeat(np.r_[0.,np.cumsum(w[1:-1:2])],2)


def match(a,b):
    j = b.t.searchsorted(a.t)
    right = np.minimum(j,len(b.t)-1)
    left = np.maximum(j-1,0)
    j = np.where(abs(b.t[left]-a.t)<abs(b.t[right]-a.t),left,right)
    i = np.flatnonzero(abs(b.t[j]-a.t)<=4*np.spacing(a.t))
    assert len(set(j[i]))==len(i)
    return i,j[i]


def differences(x,y,mask):
    result = {}
    for k,key in enumerate(fields):
        error = abs(x[k,mask]-y[k,mask])
        result[key] = error.max()
        result[key+"_key"] = ids[mask][error.argmax()]
    return result


def controls():
    """Keep both stages and identify the first dominant rate and force discrepancies."""
    pairs = (("r1","r2"),("r2","r4"),("r4","r8x"),("r4","r8"),("r8x","r8"))
    for left,right in pairs:
        a,b = track(left),track(right)
        i,j = match(a,b)
        ledger_error = {k:ledger(a,k)[i]-ledger(b,k)[j] for k in work}
        f = read(directory(left)/"cost.csv")
        for h,(p,q) in enumerate(zip(i,j)):
            row = dict(run=left,other=right,time=a.t[p],step=p//2+1,other_step=q//2+1,
                       stage=p%2,knot=f[p//2]["knot"],common=f[p//2]["common"],
                       dt=a.rows[p]["dt"],other_dt=b.rows[q]["dt"],
                       **differences(a.x[p],b.x[q],~young))
            with np.load(file(left,p//2+1)) as l,np.load(file(right,q//2+1)) as r:
                for k,key in (("d","phase"),("rows","row"),("u","mixed")):
                    delta = abs(l["me"[p%2]+k]-r["me"[q%2]+k])
                    row[key],row[key+"_index"] = max(delta),delta.argmax()
            row.update({k:v[h] for k,v in ledger_error.items()})
            row.update(gate=a.rows[p]["minimum"],gate_other=b.rows[q]["minimum"])
            yield row


def timing(a):
    groups = list(a.brackets())
    # A replay may just sample one side. Do not infer an event from a restart.
    for j in (0,2):
        stop,release = tips[j],tips[j+1]
        r = [x for x in groups if x["row"]==release]
        s = [x for x in groups if x["row"]==stop]
        assert len(r)==len(s)==1 and r[0]["case"]=="release" and s[0]["case"]=="stop",a.name
        r,s = r[0],s[0]
        z = dict(run=a.name,origin=a.start,release_row=release,stop_row=stop,
                 overlap_low=s["start"]-r["end"],overlap_high=s["end"]-r["start"])
        for event,bracket in (("release",r),("stop",s)):
            for key in ("start","end","last"):
                at = bracket[key]
                z[event+"_"+key] = at
                z[event+"_delay_"+key] = at-a.start
            z[event+"_width"] = bracket["width"]
            z[event+"_before"] = bracket["before"]
            z[event+"_after"] = bracket["after"]
        yield z
