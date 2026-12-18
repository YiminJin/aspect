"""Recover rejected rows and prove the split attempts start at the accepted parent."""
from pathlib import Path
import sys
import numpy as np

from archive import jobs, case, table, save, loading
from chart import peak,ell
from mechanics import Mechanics
from physical import audit, recover
from campaign import digest


def failures(root,name):
    folder = root/"work"/name
    if not (folder/"retries.csv").exists():
        return
    spec = case(name)
    o = spec.plane()
    solver = Mechanics(o,spec.pressure_MPa*1.e6,spec.birth_age)
    for j,r in enumerate(table(folder/"retries.csv"),1):
        step = int(r["step"])
        parent,release,queue = loading.restore(spec,folder/f"step{step-1:04d}.npz")
        split = folder/f"split{j}.npz"
        old,mask,todo = loading.restore(spec,split)
        assert loading.same(parent,old) and np.array_equal(mask,release)
        assert todo[1:]==queue and todo[0]==.5*(parent.time+queue[0])
        assert abs(float(r["target"])-queue[0])<1.e-17
        file = folder/f"unconverged{j}.npz"
        with np.load(file) as f:
            assert "Newton cycle" in r["cause"]
            d,u = f["phase"],f["pressure_and_displacement"]
            rm,rd,_,_,data = solver.evaluate(parent,u,d,f["shear"],f["h"],f["target"])
            eligible = o.allowed & np.broadcast_to(f["permitted"][None,:,None,None],o.shape).ravel()
            free = eligible & ((d>f["obstacle"])|(rd<-.5*o.tol))
            k = np.argmax(abs(rd)*free)
            cell = np.unravel_index(k,o.shape)
            col = cell[1]
            width = data[4][o.x.cell==col]
            assert str(k) in r["cause"] and abs(rd[k])>o.tol[k]
            row = dict(name=name,step=step,stage="mid" if f["h"] else "end",target_us=queue[0]*1.e6,
                       row=k,column=col,xi0=o.x.edges[col]/ell,xi1=o.x.edges[col+1]/ell,
                       phase=d[k],increment=d[k]-f["obstacle"][k],residual=rd[k],tol=o.tol[k],
                       mixed=peak(rm),min_den_m=min(width),max_den_m=max(width),
                       switch_m=np.sqrt(np.finfo(float).eps)*ell,rejected=digest(file))
        for n in (1,2):
            mid,end = loading.read(folder/f"step{step+n-1:04d}.npz")
            assert end.time==todo[n-1]
            stages,work,_ = audit(spec,solver,old,recover(o,old),mid,end)
            row["accepted_us_"+str(n)] = end.time*1.e6
            row["ratio_"+str(n)] = max(s["ratio"] for s in stages)
            row["wall_"+str(n)] = work["wall_error"]
            old = end
        yield row


if __name__=="__main__":
    root = Path(sys.argv[1])
    rows = [r for name in sys.argv[2:] or jobs.values() for r in failures(root,name)]
    if rows:
        save(root/"review/search.csv",rows)
