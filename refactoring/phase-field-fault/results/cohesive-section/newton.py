"""Private fixed-slip active set. The accepted phase is immutable in a solve."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from equilibrium import precision


def step(state,r,free,prescribed):
    """Border the sparse phase matrix by the derivative of the section reaction."""
    B,b = state["fixed"],state["coupling"]
    rhs = -(r+B@prescribed+b*(b@prescribed))
    column = b[free,None]
    matrix = sparse.bmat([[B[free][:,free],column],[column.T,sparse.csr_matrix([[-1.]])]],
                         format="csc")
    correction = prescribed.copy()
    correction[free] = spsolve(matrix,np.r_[rhs[free],0.].astype(float),permc_spec="NATURAL")[:-1]
    return correction


def solve(s,u,lower,initial):
    assert not lower.flags.writeable
    D = np.maximum(initial,lower).astype(precision)
    D[0] = 0.
    if D.max()>=1.:
        D = lower+(D-lower)*.5*np.min((1-lower)/np.maximum(D-lower,1.e-30))
    trace = []
    for it in range(60):
        state = s.evaluate(D,u,True)
        p = s.projected(state,lower)
        i = np.argmax(abs(p))
        R = state["R"]
        gap = D[s.ids]-lower[s.ids]
        low = gap==0
        low[0] = low[-1] = False
        free_error = np.max(abs(R[gap>0]),initial=0.)
        reaction = np.min(R[low],initial=np.inf)
        trace.append(dict(u=u,iteration=it,peak=D.max(),t=state["t"],row=i,
                          phase=D[s.ids[i]],residual=R[i],kkt=abs(p[i]),free_error=free_error,
                          reaction=reaction,free=np.count_nonzero(gap>0)))
        if abs(p[i])<5.e-10 and free_error<1.e-10 and reaction>=-1.e-10:
            return state,trace
        r = s.fold.T@R
        trial = D-r*s.dz/(8*s.Kf*s.ell**2)
        free = trial>lower
        free[0] = False
        if not free.any():
            break
        delta = step(state,r,free,np.where(free,0.,lower-D))
        alpha = 1.
        while np.max(D+alpha*delta)>=1. and alpha>1.e-9:
            alpha *= .5
        if alpha<=1.e-9:
            break
        D = np.maximum(lower,D+alpha*delta)
        if not D.any():
            break
    return None,trace
