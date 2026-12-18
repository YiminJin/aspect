"""Integration error on the accepted fields. No relabeling or update of station histories."""
from pathlib import Path
import sys
import numpy as np

from chart import loading, save, table, peak, G, ell, magnitude
from propagate import case
from operators import Domain
from physical import recover


def integrate(root,name):
    folder = root/"work"/name
    spec = case(name)
    reference = spec.plane()
    files = [folder/f"step{int(r['step']):04d}.npz" for r in table(folder/"samples.csv")
             if r["tag"] in ("t16","t40","t44") and r["side"]=="1"]
    rows = []
    for i,j,split in ((8,4,False),(8,6,False),(8,8,False),(8,8,True),(10,8,True),(12,10,True)):
        o = Domain(alpha=spec.alpha,order=i,normal=j,split=split)
        for path in files:
            s = loading.read(path)[1]
            phi = o.N@s.d
            H = magnitude*phi*(1+phi)/(1-phi)**2
            F = H/(1+H)
            Z = s.shear/G*o.metric.cos2+o.B@s.u
            # Independently integrate geometry, capacity, and driving terms
            # against a smooth physical line load, independent of stored f.
            weight = 1.+.5*np.cos(o.x.x/ell)
            data = dict(name=name,time=s.time,order=i,normal=j,split=int(split),stations=o.ns,
                        drive=o.ds@(weight*o.integral(F*Z)),
                        compliance=o.ds@(weight*o.integral(F*o.R)/G),
                        projected=o.w@(F*Z*Z)*G/2,
                        at1=.5*s.d@(o.mass+o.direct(s.d)),
                        bulk=.5*G*s.u[:o.nu]@(o.K0@s.u[:o.nu]),
                        inventory="",phase="",spring="",mixed="")
            if np.array_equal(o.x.x,reference.x.x):
                rec = recover(o,s)
                data.update(inventory=peak(o.integral(rec["A"])-s.slip),
                            phase=peak((rec["phase"]-recover(reference,s)["phase"])/o.mass),
                            spring=rec["spring"],mixed=peak(o.K@s.u-o.B.T@(o.w*rec["A"])))
            rows.append(data)
    return rows


if __name__=="__main__":
    root = Path(sys.argv[1])
    save(root/"data/integration.csv",[r for name in sys.argv[2:] for r in integrate(root,name)])
