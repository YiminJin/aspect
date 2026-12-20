"""Wall-time evidence. Report joint reactions and both directional perturbations separately."""
from functools import lru_cache
from types import SimpleNamespace
import numpy as np
from timing_paths import root
from trajectories import (ids, young, tips, work, track, file, ledger, match,
                          differences, read, series)

limit = 2.4e-13


def comparisons(source):
    first,offset,fine,shift = series(source)
    group = (["pending_e64-4","s64-4","pending_w64"] if source=="pending"
             else ["r8_u64-4","r8_v64-4","r8_w64"])
    for name in group:
        for reference in (fine,shift):
            yield "candidate",name,reference
    for reference in (fine,shift):
        yield "control","deep_"+group[0],reference
    for name,reference in ((first,fine),(offset,shift),(fine,shift),(first,offset)):
        yield "reference",name,reference
    for name in (["e64","s64","e32-7","e32-4"] if source=="pending" else ["r8_u64"]):
        yield "ordinary",name,fine


def controls():
    for start in ("cparent","cref"):
        for left in ("e64-4","s64-4"):
            yield left,start
            yield left,"after_"+start
    yield from [("e32-7","same16"),("e32-7","other16"),("s64","s64-4"),("v64","edge"),
                ("u64-4","edge"),("v64-4","edge"),("e64-4","s64-4"),("u64-4","v64-4")]


@lru_cache(None)
def tests(name):
    tag = "at_"+name
    folder = root/"probes"/tag
    if not (folder/"fields.npz").exists():
        return {},None
    m = read(root/(tag+".csv"))
    index = {(r["run"],int(r["index"])):2*int(r["probe"])-1 for r in m}
    with np.load(folder/"fields.npz") as data:
        z = SimpleNamespace(name=tag,x=data["trace"],sens=data["phase"],rows=read(folder/"stages.csv"))
    z.t = np.array([r["time"] for r in z.rows])
    z.moving = np.array([[r[f"move{j}"] for j in tips] for r in z.rows],bool)
    z.margin = np.array([[r[f"r{j}"] for j in tips] for r in z.rows])
    return index,z


def clocks(a,b):
    p,q = match(a,b)
    lookup = dict(zip(p,q))
    probes,z = tests(b.name)
    for i,t in enumerate(a.t):
        if i in lookup:
            yield i,b,lookup[i]
        elif (a.name,i) in probes:
            j = probes[a.name,i]
            assert abs(t-z.t[j])<=4*np.spacing(t)
            yield i,z,j


@lru_cache(96)
def original(name,i):
    """All original rows, including neighbors and untouched cells."""
    is_probe = name.startswith("at_")
    step = i//2+1
    if is_probe:
        path = root/"probes"/name/f"p{step:04}.npz"
        assert i%2
    else:
        path = file(name,step)
    stage = "me"[i%2]
    with np.load(path) as record:
        d = record[stage+"d"]
        rows = record[stage+"rows"]
        if i%2:
            prev = record["md"]
    if i%2==0:
        with np.load(file(name,step-1)) as record:
            prev = record["ed"]
    return d,d-prev,rows


def neighbor(a,i,b,j,mass,info,exceptions):
    d,m,r = original(a.name,i)
    D,M,R = original(b.name,j)
    held = (m==0)&(M==0)
    held[list(tips)] = False
    diff = (m>0)!=(M>0)
    diff[list(tips)] = False
    ratio = np.zeros_like(m)
    small = np.minimum(r,R)/mass
    safe = held & (small>0)
    ratio[safe] = abs((r-R)[safe])/np.minimum(r,R)[safe]
    for row in np.flatnonzero(diff | (ratio>=.5) | (held & (small<=10*limit))):
        exceptions.append(dict(**info,row=row,move=int(m[row]>0),other_move=int(M[row]>0),
                               margin=r[row]/mass[row],other_margin=R[row]/mass[row],
                               increment=m[row],other_increment=M[row],ratio=ratio[row]))
    return dict(phase=max(abs(d-D)),increment=max(abs(m-M)),reaction=max(abs((r-R)/mass)),
                other_status=sum(diff),neighbor_ratio=ratio.max(),neighbor_row=ratio.argmax(),
                neighbor_min=min(small[held]),neighbor_near=sum(held&(small<=10*limit)))


def effects(a,i,delta):
    assert not a.sens[i,:2,:,~young].any()
    signed = ((a.sens[i,0]+a.sens[i,1]*delta)*delta).sum(axis=1)
    maximum = abs(delta[young]).max()
    return signed,maximum*(a.rows[i]["linear"]+maximum*a.rows[i]["quadratic"])


def reactions(a,i,b,j,intervals):
    df = a.x[i,5]-b.x[j,5]
    f,n = effects(a,i,df)
    g,m = effects(b,j,-df)
    t = a.t[i]
    for k,row in enumerate(tips):
        r,s = a.margin[i,k],b.margin[j,k]
        u,v = a.moving[i,k],b.moving[j,k]
        which = "stop" if row in (3689,4086) else "release"
        inside = intervals and intervals[which+"_start"]<=t<=intervals[which+"_end"]
        both = not u and not v
        ratio = abs(r-s)/min(r,s) if both and min(r,s)>0 else 0.
        invalid = (not u and r<=0) or (not v and s<=0)
        failure = invalid or u!=v or ratio>=.5
        left = abs(f[k]/r) if not u and r>0 else 0.
        right = abs(g[k]/s) if not v and s>0 else 0.
        near = (not u and abs(r)<=10*limit) or (not v and abs(s)<=10*limit)
        yield dict(row=row,margin=r,other_margin=s,move=int(u),other_move=int(v),both=int(both),
                   near=int(near),inside=int(bool(inside)),different=int(u!=v),ratio=ratio,
                   coupled=int(failure and not inside),original=int(invalid or max(left,right)>=.5),
                   signed=f[k],reverse=g[k],after=r+f[k],reverse_after=s+g[k],fraction=left,
                   reverse_fraction=right,neighbor_bound=max(n,m),
                   own_d=a.rows[i][f"d{row}"],other_d=b.rows[j][f"d{row}"])


def peak_comparison(a,b,label):
    for stage,name in [(0,"internal"),(1,"endpoint"),(None,"both")]:
        index = slice(stage,None,2) if stage is not None else slice(None)
        x,y = [np.abs(s.x[index]).max(axis=0) for s in (a,b)]
        for group,mask in [("all",np.ones(len(ids),bool)),("new",young),("old",~young)]:
            yield dict(run=a.name,other=b.name,case=label,branch=name,source=group,
                       **differences(x,y,mask))


def observe_pair(left,right,label,mass,intervals,exceptions):
    a,b = track(left),track(right)
    records,swaps = [],[]
    A,B = [{k:ledger(x,k) for k in work} for x in (a,b)]
    for i,v,j in clocks(a,b):
        t = a.t[i]
        data = dict(run=left,other=right,case=label,time=t,stage=i%2,other_stage=j%2,
                    step=i//2+1,other_step=j//2+1,probe=int(v is not b))
        x,y = a.x[i],v.x[j]
        support = np.sum((x[3]>0)!=(y[3]>0))
        m = dict(**data,support=support,formed=int(x[3,0]>0 and y[3,0]>0))
        if support==0:
            for k,mask in (("all_",np.ones(len(ids),bool)),("new_",young),("old_",~young)):
                m.update({k+name:value for name,value in differences(x,y,mask).items()})
            if m["formed"]:
                swaps.extend(dict(**data,**s) for s in reactions(a,i,v,j,intervals))
        m.update(neighbor(a,i,v,j,mass,data,exceptions))
        if label!="control":
            for key in work:
                if v is b:
                    total = B[key][j]
                else:
                    step = int(v.rows[j]["step"])
                    total = (B[key][2*step-1] if step else 0.)+v.rows[j][key]
                m[key] = A[key][i]-total
        records.append(m)
    return records,swaps
