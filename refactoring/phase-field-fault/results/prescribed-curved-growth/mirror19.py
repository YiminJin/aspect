"""Test the two independent signed histories, including both stages of every step."""
import sys
from pathlib import Path

import numpy as np

from chart import loading, table, save, peak
from physical import recover
from propagate import case


def mirror(root,plus,minus):
    spec,ref = case(plus),case(minus)
    assert spec.alpha == -ref.alpha and spec.beta == -ref.beta
    o,q = spec.plane(),ref.plane()
    assert np.array_equal(o.x.x,q.x.x)
    def paths(name):
        folder = root/"work"/name
        return [folder/"start.npz",*sorted(folder.glob("step*.npz"))]
    a,b = paths(plus),paths(minus)
    assert len(a)==len(b)
    def pressure(domain,s):
        return domain.pressure_nodes(s.u).reshape(o.ny+1,o.nx+1)
    def shear(x):
        return x.reshape(-1,o.ns)[::-1].ravel()
    def velocity(s):
        return s.u[:o.nu].reshape(2,2*o.ny-1,-1)
    def phase(s):
        return s.d.reshape(o.shape)
    rows = []
    for step,(left,right) in enumerate(zip(a,b)):
        for j,(s,r) in enumerate(zip(loading.read(left),loading.read(right))):
            active = np.isfinite(s.birth)
            assert np.array_equal(active,np.isfinite(r.birth)),(plus,minus,step,j)
            u,v = velocity(s),velocity(r)
            P = pressure(o,s)
            row = dict(step=step,stage=j,time=abs(s.time-r.time),
                       d=peak(phase(s)[::-1,:,::-1]-phase(r)),
                       ux=peak(u[0,::-1]+v[0]),uy=peak(u[1,::-1]-v[1]),
                       pressure=peak(P[::-1]+pressure(q,r)),
                       local=peak(shear(s.local)-r.local),
                       birth=peak(s.birth[active]-r.birth[active]),
                       central_d=peak(s.d-s.d[::-1]),central_u=peak(u+u[:,::-1,::-1]),
                       central_p=peak(P-P[::-1,::-1]),
                       central_slip=peak(s.slip-s.slip[::-1]),
                       **{k:peak(getattr(s,k)-getattr(r,k)) for k in ("f","V","theta","slip","travel")})
            if j and round(s.time*1.e6,8) in (0,8,16,24,28,40,44):
                A,B = recover(o,s),recover(q,r)
                for k,sign in (("normal",-1),("pressure",-1),("T",1),("tau",1),("A",1)):
                    row["field_"+k] = peak(shear(A[k])-sign*B[k])
                for k in ("bulk","spring","fracture"):
                    row[k] = abs(A[k]-B[k])
            rows.append(row)
    out = dict(plus=plus,minus=minus,stages=len(rows),
               **{k:max(r.get(k,0) for r in rows) for k in rows[1] if k!="stage"})
    print(out,flush=True)
    save(root/f"data/mirror-{plus}.csv",[out])
    # Floors for a scientific discrepancy in the full histories, including
    # sensitivity to the last bit of the clock at tiny capacities.
    assert max(out[k] for k in ("d","central_d","theta")) < 1.e-7
    assert max(out[k] for k in ("ux","uy","central_u","local","slip","travel","central_slip")) < 1.e-11
    assert max(out[k] for k in ("pressure","field_normal","field_T","central_p","f")) < 1.
    assert max(out[k] for k in ("birth","time")) < 1.e-12 and out["V"]<1.e-6


if __name__=="__main__":
    mirror(Path(sys.argv[1]),*sys.argv[2:])
