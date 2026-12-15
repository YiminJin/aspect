"""Independent continuous Q2 weak solve of the held walls, with the intact host meshed."""
from pathlib import Path
import sys
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from history import Slab, ramp, branch, G, check, save


def global_hold(slab,parent,mid,project):
    s = slab.s
    n = 2*s.cells
    q = s.order
    x = (1+slab.xi)/2
    derivative = np.column_stack((4*x-3,4-8*x,4*x-1))/s.dz
    columns = 2*np.repeat(np.arange(n),q)[:,None]+np.arange(3)
    # End nodes have exactly zero displacement increment. Internal vertices are shared.
    D = sparse.csr_matrix((np.tile(derivative,(n,1)).ravel(),
                           (np.repeat(np.arange(n*q),3),columns.ravel())),
                          shape=(n*q,2*n+1))[:,1:-1]
    def full(v,c):
        return np.pad(v,q*s.cells//2,constant_values=c)
    H = full(mid["H"],0.)
    old = full(parent["a"],0.)
    stress = full(parent["t"],parent["T"])
    weight = np.tile(slab.w*s.dz,n)
    if project:
        P = np.polynomial.legendre.legvander(slab.xi,2)
        stress = (((stress.reshape(-1,q)@(P*slab.w[:,None]))*np.array([1,3,5]))@P.T).ravel()
    stiffness = D.T@sparse.diags(np.asarray(G*weight/(1+H),float))@D
    solver = splu(stiffness.tocsc())
    v = np.zeros(D.shape[1],np.longdouble)
    for j in range(3):
        t = (stress+G*(old+D@v))/(1+H)
        residual = D.T@(weight*t)
        if j!=2:
            v -= solver.solve(np.asarray(residual,float))
    a = t*H/G
    delta = 2*(a-old)
    return dict(change=weight@delta,local=weight@abs(delta),weak=max(abs(residual)),
                error_t=max(abs(t-full(mid["t"],mid["T"]))),error_a=max(abs(a-full(mid["a"],0.))))


if __name__=="__main__":
    folder,out = map(Path,sys.argv[1:3])
    rows = []
    for name in ("base-128","base-512","base-1024","fine-2048"):
        slab = Slab(folder,name,"Q2")
        loaded,_ = ramp(slab,.1)
        def check_hold(i,parent,mid,end,row):
            if i!=1:
                return
            for project in (False,True):
                result = global_hold(slab,parent,mid,project)
                rows.append(dict(name=name,project=project,**result))
                save(out,"velocity",rows)
                check(result["weak"],0.)
                if not project:
                    check([result["error_t"],result["error_a"]],0.)
                    check(result["change"],row["change"],1.e-13,0.)
        branch(slab,loaded,"wall",1,4,record=check_hold)
