"""Change only the transverse integration of the constrained endpoint problem.

Keep the physical station coordinates, prescribed U and preceding obstacle
identical. No evolving path, reassignment of cuts, or update of any history.
"""
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np

from chart import G, columns, loading, peak, save, table
from mechanics import Mechanics
from physical import recover
from propagate import case


def probe(root,name):
    spec = case(name)
    folder = root/"work"/name
    selected = [r for r in table(folder/"samples.csv") if r["side"]=="1"
                and r["tag"] in ("t16","t40","t44")]
    stages = []
    for r in selected:
        k = int(r["step"])
        old = loading.read(folder/f"step{k-1:04d}.npz")[1]
        mid,end = loading.read(folder/f"step{k:04d}.npz")
        stages.append((old,mid,end))
    ref = spec.plane()
    for n in (4,6,8):
        o = replace(spec,normal=n).plane()
        assert np.array_equal(o.x.x,ref.x.x) and np.array_equal(o.ds,ref.ds)
        for old,mid,end in stages:
            solver = Mechanics(o,spec.pressure_MPa*1.e6,spec.birth_age)
            u,d,f,_,_,A = solver.stage(old,mid,end.shear,0.,end.slip,columns(mid.d,o))
            # The local history and rates play no role in this static problem.
            fields = recover(o,replace(end,u=u,d=d,f=f))
            check = recover(ref,end)
            ratio = o.violation(d,mid.d,fields["phase"])
            projection = peak(np.minimum(d-mid.d,fields["phase"]/o.mass)[o.allowed])
            mixed = max(peak(o.K@u-o.B.T@(o.w*fields["A"])),peak(o.C@u[:o.nu]))
            inventory = peak(o.integral(fields["A"])-end.slip)
            wall = min((fields["phase"]/o.mass)[~o.allowed])
            assert ratio<1 and projection<5.e-10 and mixed<1.e-13
            assert wall>0 and inventory<1.e-15 and peak(A-fields["A"])<1.e-15
            assert np.array_equal(columns(d,o),columns(end.d,o))
            yield dict(name=name,time=end.time,order=n,ratio=ratio,projection=projection,
                       wall=wall,mixed=mixed,inventory=inventory,phase=peak(d-end.d),
                       u=peak(u[:o.nu]-end.u[:o.nu]),pressure=peak(o.pressure_nodes(u)-o.pressure_nodes(end.u)),
                       reaction=peak(f-end.f),spring=fields["spring"]-check["spring"],
                       fracture=fields["fracture"]-check["fracture"],corrections=solver.corrections)


if __name__=="__main__":
    root = Path(sys.argv[1])
    save(root/"data/equilibrated.csv",[row for name in sys.argv[2:] for row in probe(root,name)])
