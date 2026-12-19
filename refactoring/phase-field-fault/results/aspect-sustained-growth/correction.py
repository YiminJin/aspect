"""Diagnose the saved free-row solve with independent sparse factors and residuals."""
from pathlib import Path
import sys
import numpy as np
from scipy.sparse import coo_matrix, eye, bmat
from scipy.sparse.linalg import splu


def check(path):
    with path.open() as stream:
        n,phase,stations,threshold = next(stream).split()
        n,phase,stations = map(int,(n,phase,stations))
        index,physical,scale,load,fixed = np.loadtxt(stream,max_rows=n).T
        row,col,value = np.loadtxt(stream).T
    assert np.array_equal(index,np.arange(n))
    free = np.flatnonzero(fixed==0)
    active = free[free>=phase]
    assert (load[fixed!=0]==0).all()
    stiff = active[scale[active]<float(threshold)]
    print("Free phase rows",len(active),"stiff physical indices",physical[stiff].astype(int)-phase)
    print("Free load norm",np.linalg.norm(load))
    matrix = coo_matrix((value,(row,col)),shape=(n+stations,)*2).tocsr()
    a = matrix[:n,:n][free,:][:,free]
    b = matrix[:n,n:][free,:]
    c = matrix[n:,:n][:,free]
    assert not matrix[n:,n:].nnz and (b+c.T).nnz==0
    factors = splu(bmat([[a,b],[c,eye(stations)]],format="csc"))

    def solve(defect):
        rhs = np.r_[-np.array(defect,float),np.zeros(stations)]
        return factors.solve(rhs)[:len(free)]

    def polish(dtype):
        d = solve(load[free]).astype(dtype)
        for i in range(4):
            trial = d.astype(np.longdouble)
            residual = load[free]+a@trial-b@(c@trial)
            relative = np.linalg.norm(residual)/np.linalg.norm(load)
            worst = np.argmax(abs(residual))
            print(dtype.__name__,i,"relative",float(relative),"row",free[worst],
                  "physical phase",int(physical[free[worst]])-phase)
            if i<3:
                d += solve(residual)
        return relative,d

    first,x = polish(np.float64)
    second,y = polish(np.longdouble)
    assert second < 8.e-13 < first
    print("Relative change of direction",np.linalg.norm(x-y)/np.linalg.norm(y))


if __name__=="__main__":
    check(Path(sys.argv[1]))
