"""Compare fields and actual decisions on exact common clocks. Never advance the compared states."""
import argparse
from itertools import combinations

import numpy as np

from hold_fe import (ActivationPlane, G, peak, root, read, restore, recover, trace, write, wide)
from common import compare, limits
from comparison import Frame, differences
from fields import pairs


def frame_pair(o, path, step):
    """step 0 denotes the last accepted pair. This works before or after packing."""
    if not step:
        step = int(read(path/"cost.csv")[0]["steps"])
    assert step>0
    prior = restore(path/"start.npz",o)[0][1]
    if (path/f"pair{step}.npz").exists():
        if step>1:
            prior = restore(path/f"pair{step-1}.npz",o)[0][1]
        pair = restore(path/f"pair{step}.npz",o)[0]
    else:
        for i,pair in enumerate(pairs(o,path),1):
            if i==step:
                break
            prior = pair[1]
        assert i==step
    return prior,pair


def diagnostics(o, left, right, last, same_request):
    s,r = left.state,right.state
    fs,fr = left.fields,right.fields
    row = differences(o,left,right,last,s.birth==0)
    if row["support"]==0:
        row.update(compare(o,s,r,fs,fr))
    ca = o.integral(fs["F"]*o.R)/G
    cb = o.integral(fr["F"]*o.R)/G
    assert np.array_equal(ca>0,s.theta>0) and np.array_equal(cb>0,r.theta>0)
    rel = abs(ca-cb)/np.where(ca+cb>0,np.maximum(ca,cb),1)
    row.update(C_gap=peak(ca-cb),C_relative=peak(rel),C_key=np.argmax(rel))
    row["same_request"] = int(same_request)
    row["over"] = " ".join(k for k,v in limits.items() if k in row and not 0<=row[k]<v)
    row["margin"] = max(row[k] for k in ("actual","rebuilt","left_sub","right_sub"))
    for k in ((287,2084) if o.nx==36 else ()):
        for tag,x,y in (("V",s.V,r.V),("f",s.f,r.f),("slip",s.slip,r.slip),("C",ca,cb)):
            row[f"left_{tag}{k}"] = x[k]
            row[f"right_{tag}{k}"] = y[k]
    return row


def single(o, path, step, alt):
    old,(g,e,rg,re) = frame_pair(o,path,step)
    before,(ga,ea,rga,rea) = frame_pair(o,alt,1)
    assert old.time==before.time and g.time==ga.time and e.time==ea.time
    for k in vars(old):
        assert np.array_equal(getattr(old,k),getattr(before,k)),k
    first = trace(path)
    second = trace(alt)
    for k,(s,r,rs,rr) in enumerate(((g,ga,rg,rga),(e,ea,re,rea))):
        left = Frame(s,g if k else old,rs,recover(o,s),k)
        right = Frame(r,ga if k else before,rr,recover(o,r),k)
        row = diagnostics(o,left,right,(old,before),True)
        for name in ("friction","radiation"):
            x,y = np.zeros((2,o.ns),wide)
            x[first["keys"]] = first[name][2*(step-1)+k]
            y[second["keys"]] = second[name][k]
            row[name+"_delta"] = o.ds@(x-y)
        yield row


def challenge(a):
    o = ActivationPlane(n=a.n)
    path,other = root/a.left,root/a.right
    rows = list(single(o,path,a.step,other))
    write(other/"uniqueness.csv",rows)
    for row in rows:
        print("Same parent",a.left,a.right,*(row[k] for k in
              ("time","speed","force","C_gap","move","margin","over")),flush=True)


def windows():
    o = ActivationPlane()
    paths = ["even0","even1","even2","shift0","shift1"]
    rows = []
    for name,other in combinations(paths,2):
        (left,_),(right,_) = (restore(root/"guarded"/p/"end.npz",o) for p in (name,other))
        start = restore(root/"origin/21/end.npz",o)[0][1]
        frames = [Frame(g[1],g[0],g[3],recover(o,g[1]),1) for g in (left,right)]
        result = diagnostics(o,*frames,(start,start),False)
        result.update(left=name,right=other)
        rows.append(result)
        print(name,other,*(result[k] for k in ("speed","force","C_gap","move","net","margin","over")))
    write(root/"guarded/endpoints.csv",rows)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("left",nargs="?")
    p.add_argument("right",nargs="?")
    p.add_argument("--step",type=int,default=1)
    p.add_argument("--n",type=int,default=3)
    args = p.parse_args()
    if args.left:
        challenge(args)
    else:
        windows()
