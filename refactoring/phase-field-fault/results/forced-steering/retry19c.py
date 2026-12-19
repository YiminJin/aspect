"""Cold replay of a rejected search, then both clean half increments."""
from pathlib import Path
import ctypes
import os
import sys
import time
import numpy as np
from steering import Steering
from parents import parent
from evolve import key, attempt
from chart import table, save, loading, peak, G
from balance19c import recover, audit


def check(root,name,dose):
    spec,_,_ = parent(root,name,dose)
    o = spec.plane()
    solver = Steering(o,spec)
    solver.library = ctypes.CDLL(os.environ["UMFPACK"])
    folder = root/"work"/key(name,dose)
    results = []
    for j,r in enumerate(table(folder/"retries.csv"),1):
        start = time.process_time()
        i = int(r["step"])
        old,release,queue = loading.restore(spec,folder/f"step{i-1:04d}.npz")
        restored,mask,targets = loading.restore(spec,folder/f"split{j}.npz")
        assert loading.same(old,restored) and np.array_equal(release,mask)
        assert targets[1:]==queue and targets[0]==(old.time+queue[0])/2
        with np.load(folder/f"unconverged{j}.npz") as data:
            assert data["h"]>0
            rm,rd,f,V,aux = solver.evaluate(old,data["pressure_and_displacement"],data["phase"],
                                            data["shear"],data["h"],None)
            free = data["phase"]>data["obstacle"]
            residual = np.where(free,abs(rd),np.maximum(0,-rd))
            row = int(np.argmax(np.where(o.allowed,residual/o.tol,0.)))
            col = np.unravel_index(row,o.shape)[1]
            cap = o.integral(aux[1]*o.R)/G
            detail = dict(row=row,column=col,phase=residual[row],ratio=residual[row]/o.tol[row],
                          mixed=peak(rm),capacity=max(cap[o.x.cell==col]),
                          birth_us=old.birth[np.flatnonzero(o.x.cell==col)[0]]*1.e6)
        solver.stop_cycles = False
        before = solver.corrections
        try:
            attempt(spec,solver,old,queue,release)
        except ArithmeticError as exc:
            assert exc.args[0][0]=="Newton"
            print("Exhausted",exc,flush=True)
        else:
            raise AssertionError("inspect a convergent full search")
        failed = solver.corrections-before
        assert loading.same(old,restored)
        solver.stop_cycles = True
        for k in (i,i+1):
            trial,_,entries,mask,todo = attempt(spec,solver,restored,targets,mask)
            assert not entries
            a,b = loading.read(folder/f"step{k:04d}.npz")
            assert loading.same(a,trial[0]) and loading.same(b,trial[1])
            audit(spec,solver,restored,recover(solver,restored),a,b)
            restored,targets = b,todo
        assert restored.time==queue[0]
        results.append(dict(name=folder.name,step=i,failed_corrections=failed,
                            split_corrections=solver.corrections-before-failed,
                            cpu=time.process_time()-start,**detail))
    print(results,flush=True)
    save(root/"data"/f"cycle-{folder.name}.csv",results)


if __name__=="__main__":
    check(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
