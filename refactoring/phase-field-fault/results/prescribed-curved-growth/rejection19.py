"""Reconstruct and retain the first exhausted Newton search from its native parent."""
import ctypes
from pathlib import Path
import sys
import numpy as np

from chart import peak, ell, G, loading, table, save
from propagate import case, attempt
from mechanics import Mechanics
from sparse19 import central
from physical import recover, audit


class Trace(Mechanics):
    def correction(self,rm,rd,data,free,reduce=False):
        o = self.o
        k = np.argmax(abs(rd)*free)
        coord = np.unravel_index(k,o.shape)
        sel = o.x.cell==coord[1]
        den = data[4][sel]
        self.log.append(dict(stage=self.calls,iteration=self.iterations,correction=self.corrections,
            reduced=int(reduce),moving=free.sum(),row=k,column=coord[1],row_J_m=rd[k],
            ratio=abs(rd[k])/o.tol[k],mixed=peak(rm),min_den=min(den),max_den=max(den)))
        return super().correction(rm,rd,data,free,reduce)


def run(root,name,library):
    spec = case(name)
    folder = root/"work"/name
    failed = table(folder/"retries.csv")[0]
    step = int(failed["step"])
    o = spec.plane()
    solver = Trace(o,spec.pressure_MPa*1.e6,spec.birth_age)
    solver.library = ctypes.CDLL(library)
    solver.lift = central(o)
    solver.log = []
    parent,release,queue = loading.restore(spec,folder/f"step{step-1:04d}.npz")
    try:
        attempt(spec,solver,parent,queue,release)
    except ArithmeticError as error:
        print("reproduced",error,flush=True)
        assert str(error)==failed["cause"]
    else:
        raise AssertionError("expected the recorded failure")
    state = solver.unconverged
    assert state is not None and not state["h"]
    path = folder/"unconverged1.npz"
    if path.exists():
        with np.load(path) as before:
            assert all(np.array_equal(value,before[key]) for key,value in state.items())
    else:
        np.savez_compressed(path,**state)
    save(folder/"failed_search.csv",solver.log)
    # First correction per Newton iteration, including both extreme capacities.
    first = {}
    for r in solver.log:
        first.setdefault(r["iteration"],r)
    save(root/f"data/search-{name}.csv",list(first.values()))
    k = int(np.unravel_index(solver.log[-1]["row"],o.shape)[1])
    stations = o.x.cell==k
    old = recover(o,parent)
    C = o.integral(old["F"]*o.R)/G
    data = dict(name=name,step=step,column=k,target=queue[0],parent=parent.time,
                failed_corrections=solver.corrections,cpu_factor=solver.factor,
                GC_min=min(G*C[stations]),GC_max=max(G*C[stations]),
                pivot=np.sqrt(np.finfo(float).eps)*ell,
                phase=max(parent.d.reshape(o.shape)[:,k].ravel()),
                slip=max(abs(parent.slip[stations])))
    for j in range(2):
        pair = loading.read(folder/f"step{step+j:04d}.npz")
        rows,work,old = audit(spec,solver,parent,old,*pair)
        data["end"+str(j)] = pair[1].time
        data["ratio"+str(j)] = max(r["ratio"] for r in rows)
        data["work"+str(j)] = work["identity"]
        parent = pair[1]
    assert parent.time==queue[0]
    save(root/f"data/retry-{name}.csv",[data])


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2],sys.argv[3])
