"""Reassemble original physical rows after a measured signed swap. SI units throughout."""
from copy import copy
import numpy as np

from audit_tr import ActivationPlane, tips, keys, recover, root, restore, table, all_keys
from clock_errors import history, common, young


def load(o,a,i):
    pair,_ = restore(root/"fe"/a.name/f"step{i//2+1:03}.npz",o)
    return pair[i%2]


def diagnose(o,left,right,k,phase_index,select):
    a,b = map(history,(left,right))
    p,q = common(a,b,k)
    choices = []
    for i,j in zip(p,q):
        if not a.active[i] or (select=="held" and a.moving[i,phase_index]):
            continue
        df = a.x[i,5]-b.x[j,5]
        L,Q = a.sens[i,:2,phase_index]
        change = (df*(L+df*Q)).sum()
        choices.append((abs(change/a.margin[i,phase_index]),i,j))
    if not choices:
        return
    _,i,j = max(choices)
    for u,v,m,n in ((a,b,i,j),(b,a,j,i)):
        state,alternative = load(o,u,m),load(o,v,n)
        fields = recover(o,state)
        changed = copy(state)
        changed.f = state.f.copy()
        changed.f[keys] = alternative.f[keys]
        swapped = recover(o,changed)
        # Include all inherited keys in an additional substitution.
        changed.f = alternative.f
        full = recover(o,changed)
        residual = fields["phase"]/o.mass
        replaced = swapped["phase"]/o.mass
        combined = full["phase"]/o.mass
        delta = (state.f-alternative.f)[all_keys]
        for r,row in enumerate(tips):
            L,Q = u.sens[m,:2,r]
            effect = delta*(L+Q*delta)
            assert abs(residual[row]-u.margin[m,r])<1.e-14
            assert abs(residual[row]+effect.sum()-replaced[row])<1.e-14
            assert abs(replaced[row]-combined[row])<1.e-14
            for index in np.where(young)[0]:
                key = all_keys[index]
                yield dict(run=u.name,other=v.name,stage=m%2,time=state.time,row=row,
                           held=int(not u.moving[m,r]),margin=residual[row],limit=o.tol[row]/o.mass[row],
                           after=replaced[row],full=combined[row],other_margin=v.margin[n,r],
                           other_held=int(not v.moving[n,r]),other_stage=n%2,key=key,
                           force=state.f[key],replacement=alternative.f[key],change=delta[index],
                           linear=delta[index]*L[index],quadratic=Q[index]*delta[index]**2,
                           effect=effect[index])


if __name__=="__main__":
    domain = ActivationPlane()
    results = []
    for args in [("u32","free",0,0),("v64","edge",0,0),("e64","corner",0,0),
                 ("e32-4","corner",0,0),("s32-4","corner",0,0),
                 ("e32-7","corner",1,1),("e32-7","same16",1,1),("e32-7","other16",1,1),("same16","other16",1,1),
                 ("e64-4","cparent",0,0),("e64-4","cref",0,0)]:
        results.extend(diagnose(domain,*args,"any" if args[0]=="e64-4" else "held"))
    table(root/"witness.csv",results)
