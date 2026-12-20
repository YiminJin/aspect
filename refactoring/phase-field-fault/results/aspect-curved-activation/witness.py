"""Resolve the force substitution near the second row switch into individual keys."""
import numpy as np
from activation_plane import ActivationPlane
from windows import root,keys,tips
from check_entry import table,recover
from evolution import restore
from plane import G,magnitude


def load(o,name,time):
    for file in sorted((root/"fe"/name).glob("step*.npz")):
        with np.load(file) as values:
            # Use the stage clocks recorded by the independent calculation.
            if float(values["etime"])!=time:
                continue
        pair,_ = restore(file,o)
        if pair[1].time==time:
            return pair[1]
    raise ValueError((name,time))


def resolve(o,base,other,name,comparison):
    f = recover(o,base)
    phi = o.N@base.d
    scale = o.R/(1+f["H"])
    change = scale*(base.f-other.f)[o.station]
    factor = -o.w*magnitude*(1+3*phi)/(2*G*(1-phi)**3)
    contribution = factor*change*(2*f["tau"]+change)
    for i in tips:
        a = np.asarray(o.N[:,[i]].toarray()).ravel()
        delta = np.bincount(o.station,np.asarray(a*contribution,float),minlength=o.ns)/o.mass[i]
        for k in keys:
            yield dict(run=name,other=comparison,time=base.time,row=i,key=k,
                       margin=f["phase"][i]/o.mass[i],reaction=delta[k],force=base.f[k],
                       alternative=other.f[k],damage=base.d[i],change=delta[keys].sum())


if __name__=="__main__":
    domain = ActivationPlane()
    snapshots = {name:load(domain,name,5.7421875e-6) for name in ("u8","u16","u32")}
    table(root/"witness.csv",[r for a,b in (("u8","u16"),("u16","u8"),("u16","u32"),("u32","u16"))
                              for r in resolve(domain,snapshots[a],snapshots[b],a,b)])
