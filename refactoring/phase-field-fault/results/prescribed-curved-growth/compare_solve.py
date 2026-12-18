"""Solve identical accepted intervals again with alternative sparse factorizations."""
from pathlib import Path
import ctypes
import sys
import time
import numpy as np

from chart import loading,peak,save
from propagate import case
from mechanics import Mechanics
from sparse19 import central
from physical import recover,audit


def comparison(root,name,steps,library):
    spec = case(name)
    o = spec.plane()
    folder = root/"work"/name
    for step in steps:
        old,release,queue = loading.restore(spec,folder/f"step{step-1:04d}.npz")
        original = loading.read(folder/f"step{step:04d}.npz")
        target = original[1].time
        for backend in ("SuperLU","UMFPACK","central"):
            solver = Mechanics(o,spec.pressure_MPa*1.e6,spec.birth_age)
            if backend != "SuperLU":
                solver.library = library
            if backend == "central":
                solver.lift = central(o)
            t = time.process_time()
            pair = solver.trial(old,target,spec.shear(target),release)[:2]
            elapsed = time.process_time()-t
            checks,work,_ = audit(spec,solver,old,recover(o,old),*pair)
            def error(key):
                return max(peak(getattr(a,key)-getattr(b,key)) for a,b in zip(pair,original))
            assert error("d")<1.e-8 and error("slip")<1.e-12
            yield dict(name=name,step=step,backend=backend,cpu=elapsed,assembly=solver.assembly,
                       factor=solver.factor,symbolic=solver.analysis,solve=solver.backsolve,
                       corrections=solver.corrections,reduced=solver.reduced,phase=error("d"),
                       slip=error("slip"),theta=error("theta"),work=work["identity"],
                       ratio=max(r["ratio"] for r in checks))


if __name__ == "__main__":
    root = Path(sys.argv[1])
    name = sys.argv[2]
    save(root/f"data/linear-{name}.csv",list(comparison(root,name,map(int,sys.argv[4:]),
                                                       ctypes.CDLL(sys.argv[3]))))
