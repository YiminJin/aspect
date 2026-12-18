"""Test an earlier rejection only against an actually exhausted native search."""
from pathlib import Path
import ctypes
import sys
import numpy as np

from chart import table, save, loading
from propagate import case, attempt
from mechanics import Mechanics
from sparse19 import central
from physical import audit, recover


def compare(root,name,lib):
    folder = root/"work"/name
    spec = case(name)
    o = spec.plane()
    solver = Mechanics(o,spec.pressure_MPa*1.e6,spec.birth_age)
    solver.library = ctypes.CDLL(lib)
    solver.lift = central(o)
    solver.stop_cycles = True
    retry = table(folder/"retries.csv")[0]
    step = int(retry["step"])
    assert retry["cause"].startswith("('Newton',")
    parent,release,queue = loading.restore(spec,folder/f"step{step-1:04d}.npz")
    try:
        attempt(spec,solver,parent,queue,release)
    except ArithmeticError as error:
        print("earlier rejection",error,flush=True)
        kind,period,count,S,h,mixed,reaction,row = error.args[0]
        assert kind=="Newton cycle" and solver.unconverged is not None
    else:
        raise AssertionError("expected a rejected proposal")
    result = dict(name=name,step=step,period=period,iterations=count,solves=solver.corrections,
                  mixed=mixed,phase=reaction,row=row)
    queue.insert(0,.5*(parent.time+queue[0]))
    for j in range(2):
        pair,_,events,pending,todo = attempt(spec,solver,parent,queue,release)
        assert not events
        audit(spec,solver,parent,recover(o,parent),*pair[:2])
        file = folder/f"step{step+j:04d}.npz"
        assert all(loading.same(a,b) for a,b in zip(pair[:2],loading.read(file)))
        parent,release,queue = pair[1],pending,todo
    result["identical_halves"] = 2
    save(root/f"data/cycle-{name}.csv",[result])


if __name__=="__main__":
    compare(Path(sys.argv[1]),sys.argv[2],sys.argv[3])
