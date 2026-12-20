"""Signed reaction substitutions on every phase row reached by a formed section."""
from collections import defaultdict
import sys
import numpy as np

from stages import ActivationPlane, G, magnitude, root, tips, table
from clock_errors import ids, young, history, common, pairs, local_pairs


def matches():
    by_run = defaultdict(lambda:defaultdict(list))
    for left,right,k in [*pairs(),*local_pairs()]:
        a,b = history(left),history(right)
        p,q = common(a,b,k)
        for i,j in zip(p,q):
            if a.active[i]:
                by_run[left][i].append((right,j))
                by_run[right][j].append((left,i))
    return by_run


def check(o,match,worker,total):
    live = np.isin(np.arange(o.ns),ids)
    pick = np.flatnonzero(live[o.station])
    N,B,R = o.N[pick],o.B[pick],o.R[pick]
    index = o.station[pick]-ids[0]
    blocked = ~o.eligible(live)&o.allowed
    affected = (N.T@np.ones(len(index)))>0
    exclusive = (ids<=1067)|(ids>=1304)
    for name in sorted(match)[worker::total]:
        a = history(name)
        folder = root/"fe"/name
        for i,others in match[name].items():
            stage = "e" if i%2 else "m"
            with np.load(folder/f"step{i//2+1:03}.npz") as z:
                d = z[stage+"d"]
                res = z[stage+"rows"]/o.mass
                phi = N@d
                strain = B@z[stage+"u"]+o.metric.cos2[pick]*z[stage+"shear"]/G
                force = z[stage+"f"][ids]
                if stage=="e":
                    before = z["md"]
            if stage=="m":
                prev = folder/(f"step{i//2:03}.npz" if i else "start.npz")
                with np.load(prev) as z:
                    before = z["ed"]
            H = magnitude*phi*(1+phi)/(1-phi)**2
            tau = (G*strain-force[index]*R)/(1+H)
            derivative = o.w[pick]*magnitude*(1+3*phi)/(2*G*(1-phi)**3)
            held = (d==before)&o.allowed
            held[tips] = False
            assert min(res[held])>0
            for label,j in others:
                b = history(label)
                df = a.x[i,5]-b.x[j,5]
                def swap(difference):
                    change = difference[index]*R/(1+H)
                    return -(N.T@(derivative*change*(2*tau+change)))/o.mass
                new = swap(df*young)
                full = swap(df)
                L,Q = a.sens[i,:2]
                effects = df*(L+df*Q)
                error = max(abs(new[tips]-effects.sum(axis=1)))
                assert error<1.e-14 and max(abs(new[tips]-full[tips]))<1.e-14
                row = dict(run=name,other=label,time=a.t[i],row_count=sum(affected),stage=i%2,
                           other_stage=j%2,blocked=min(res[blocked]),after=min((res+new)[blocked]),
                           all_after=min((res+full)[blocked]),change=max(abs(new[blocked])),
                           fraction=max(abs(new[held]/res[held])),complete=max(abs(full[held]/res[held])),
                           identity=error)
                for t,key in enumerate(tips):
                    row["sum%d"%key] = new[key]
                    row["outer%d"%key] = effects[t,exclusive].sum()
                    row["single%d"%key] = effects[t,(1304 if key in (4086,3768) else 1067)-ids[0]]
                yield row
        print(name,len(match[name]),flush=True)


if __name__=="__main__":
    worker,count = map(int,sys.argv[1:])
    table(root/"logs"/f"neighbors{worker}.csv",list(check(ActivationPlane(),matches(),worker,count)))
