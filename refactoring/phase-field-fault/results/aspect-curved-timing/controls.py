"""Observe the actual Cartesian balances and the artificial force substitutions."""
from copy import copy
from functools import lru_cache
import numpy as np

from timing_paths import root, baseline, prior
from stages import (ActivationPlane, restore, table, keys, tips, peak, G, a, b, eta,
                    Dc, compression)
from check_entry import recover
from clock_errors import History, read, ids, young


@lru_cache(None)
def path(name):
    return History(name,baseline/"data/audit")


def screen():
    held = [r for r in read(baseline/"data/swaps.csv.gz") if r["held"]]
    refs = set("fixed free free64 corner edge same4 other4 same16 other16 cparent cref bparent bref".split())
    for group,runs,others in [("fixed",{"e64-4","s64-4"},refs),("free",{"u64-4","v64-4"},refs),
                              ("ordinary",{"s64"},{"s64-4"})]:
        selected = [r for r in held if (r["run"] in runs and r["other"] in others) or
                    (r["other"] in runs and r["run"] in others)]
        both = [r for r in selected if r["other_held"]]
        misses = [r for r in selected if r["fraction"]>=.5]
        yield dict(group=group,both=len(both),fraction=max(r["fraction"] for r in both),
                   different=len(selected)-len(both),misses=len(misses),
                   times=len(set(r["time"] for r in misses)))


def state(o,name,time):
    traj = path(name)
    i = int(np.argmin(abs(traj.t-time)))
    assert abs(time-traj.t[i])<=4*np.spacing(time)
    file = prior/"fe"/name/f"step{i//2+1:03}.npz"
    return restore(file,o)[0][i%2],i


def equations(o,s):
    """Uncondensed checks. Keep U, velocity, pressure and age independent."""
    x = recover(o,s)
    live = s.theta>0
    C = o.integral(x["F"]*o.R)/G
    D = o.integral(x["F"]*x["Z"])
    den = abs(s.slip)+abs(D)+abs(C*s.f)
    relative = np.divide(D-s.slip-C*s.f,den,out=np.zeros_like(den),where=den>0)
    load = o.B.T@(o.w*x["A"])
    pressure = o.pressure_nodes(s.u)
    momentum = o.K0@s.u[:o.nu]+o.C.T@(pressure/G)-load[:o.nu]
    v = s.V[live]
    law = s.f[live]-eta*v-compression*a*np.arcsinh(v*np.exp((.75+b*np.log(s.theta[live]*1.e-6/Dc))/a)/2.e-6)
    return dict(momentum=peak(momentum),section=peak(relative),key=int(np.argmax(abs(relative))),
                mismatch=peak(D-s.slip-C*s.f),law=peak(law),inventory=peak(o.integral(x["A"])-s.slip),
                load=load),x["phase"]/o.mass


def bridge(o,left,right,clock):
    s,i = state(o,left,clock)
    v,k = state(o,right,clock)
    assert s.shear==v.shear and np.array_equal(s.theta>0,v.theta>0)
    A,ra = equations(o,s)
    B,rb = equations(o,v)
    for obs in (A,B):
        assert obs["section"]<1.e-11 and obs["momentum"]<1.e-13 and obs["law"]<1.e-4
    mixed = copy(s)
    mixed.f = s.f.copy()
    mixed.f[keys] = v.f[keys]
    hybrid,rnew = equations(o,mixed)
    # Measure the change directly to avoid subtracting nearly equal bulk loads.
    phi = o.N@s.d
    from stages import magnitude
    H = magnitude*phi*(1+phi)/(1-phi)**2
    dA = (H/(1+H))*o.R*(s.f-mixed.f)[o.station]/G
    resolved = peak(o.B.T@(o.w*dA))
    observed = peak(hybrid["load"]-A["load"])
    mixed.f = v.f
    all_forces,rf = equations(o,mixed)
    mixed.u = v.u
    rfu = recover(o,mixed)["phase"]/o.mass
    mixed.d = v.d
    rfull = recover(o,mixed)["phase"]/o.mass
    only = copy(s)
    only.u = v.u
    ru = recover(o,only)["phase"]/o.mass
    only.u,only.d = s.u,v.d
    rd = recover(o,only)["phase"]/o.mass
    # Pressure has no resolved shear. Slip, age and travel do not enter
    # the fixed-force phase functional.
    assert peak(rb-rfull)<1.e-14
    for idx,row in enumerate(tips):
        item = dict(run=left,other=right,time=s.time,stage=i%2,other_stage=k%2,step=i//2+1,
                    other_step=k//2+1,row=row,moves=int(path(left).moving[i,idx]),
                    other_moves=int(path(right).moving[k,idx]),reaction=ra[row],
                    hybrid=rnew[row],complete=rb[row],new=rnew[row]-ra[row],
                    inherited=rf[row]-rnew[row],displacement=rfu[row]-rf[row],
                    phase=rfull[row]-rfu[row],other_fields=rb[row]-rfull[row],
                    displacement_only=ru[row]-ra[row],phase_only=rd[row]-ra[row],
                    interaction=rb[row]-rf[row]-(ru[row]-ra[row])-(rd[row]-ra[row]),
                    force=peak(v.f-s.f),new_force=peak((v.f-s.f)[keys]),
                    direct_load=resolved,subtracted_load=observed,limit=o.tol[row]/o.mass[row])
        for name,d in (("own",A),("swap",hybrid),("all",all_forces),("peer",B)):
            item.update({name+"_"+key:x for key,x in d.items() if key!="load"})
        yield item


def incoming():
    u,v = map(path,("u32","tu32"))
    for i in range(1,len(u.t),2):
        j = np.argmin(abs(v.t-u.t[i]))
        if abs(u.t[i]-v.t[j])>4*np.spacing(u.t[i]):
            continue
        for label,mask in (("old",~young),("new",young)):
            if label=="new" and not u.active[i]:
                continue
            item = dict(group=label,time=u.t[i])
            for k,name in enumerate(("C","D","U","theta","travel","force","rate")):
                diff = abs(u.x[i,k]-v.x[j,k])[mask]
                item.update({name:max(diff),name+"_key":ids[mask][diff.argmax()]})
            yield item


if __name__=="__main__":
    results = list(screen())
    print(results,flush=True)
    table(root/"screen.csv",results)
    table(root/"incoming.csv",list(incoming()))
    o = ActivationPlane()
    results = []
    for left,right,clock in [
            ("e32-7","same16",5.742906026005907e-6),
            ("e32-7","other16",5.742906026005907e-6),
            ("v64","edge",5.7429408658294985e-6),
            *[(l,r,5.742923846642181e-6) for l in ("e64-4","s64-4") for r in ("cparent","cref")]]:
        for x,y in ((left,right),(right,left)):
            results.extend(bridge(o,x,y,clock))
            table(root/"bridge.csv",results)
            print(x,y,results[-1]["swap_section"],flush=True)
