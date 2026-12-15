"""Independent simultaneous solution of the same consistent nodal equations.

Static condensation of the elastic *bulk*, including free pressure, gives
a small symmetric positive definite addition to the surface law. No data
from the ASPECT solution are required here. This is a check only.
"""
from functools import lru_cache

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from extended import extended_surface
from audit import load, moments, peak
import reference as r


def dofs(n):
    i,j = np.meshgrid(np.arange(n),np.arange(n//2))
    def local(degree):
        dx,dy = np.meshgrid(np.arange(degree+1),np.arange(degree+1))
        return ((degree*j.ravel()[:,None]+dy.ravel())*(degree*n+1)
                +degree*i.ravel()[:,None]+dx.ravel())
    u = local(2)
    count = (2*n+1)*(n+1)
    wall = np.ones((n+1,2*n+1),dtype=bool)
    wall[1:-1,1:-1] = False
    fixed = np.r_[wall.ravel(),wall.ravel(),np.zeros((n//2+1)*(n+1),dtype=bool)]
    fixed[2*count] = True
    return np.c_[u,u+count,2*count+local(1)],fixed


@lru_cache(1)
def elastic(n,q):
    x,dx = r.gauss(q)
    y,dy = r.gauss(4)
    X,Xp = r.basis(x)
    Y,Yp = r.basis(y)
    # Flatten each shape in (x,y), support-point ordering y first, x fast.
    def shape(A,B):
        return np.einsum("iy,jx->xyij",A,B).reshape(q*4,-1)
    gx,gy = n*shape(Y,Xp),n*shape(Yp,X)
    zeros = np.zeros_like(gx)
    ex,ey = np.c_[gx,zeros],np.c_[zeros,gy]
    shear,div = np.c_[gy,gx],ex+ey
    pressure = shape(np.array([1-y,y]),np.array([1-x,x]))
    weight = np.outer(dx,dy).ravel()/n**2
    def product(A,B):
        return A.T@(weight[:,None]*B)
    elastic = 2*(product(ex,ex)+product(ey,ey)-product(div,div)/3)
    mixed = -product(div,pressure)
    ids,fixed = dofs(n)
    col,row = np.meshgrid(np.arange(n),np.arange(n//2))
    col,row = col.ravel(),row.ravel()
    active = (col>=n//8)&(col<7*n//8)&(row>=3*n//16)&(row<5*n//16)
    blocks = np.empty((len(ids),22,22))
    for mask,fraction in [(active,r.fraction),(~active,0.)]:
        A = elastic+(1.-fraction)*product(shear,shear)
        blocks[mask] = np.block([[A,mixed],[mixed.T,np.zeros((4,4))]])
    i = np.broadcast_to(ids[:,:,None],blocks.shape)
    matrix = coo_matrix((blocks.ravel(),(i.ravel(),i.transpose(0,2,1).ravel())),
                        shape=(len(fixed),len(fixed))).tocsc()
    factor = splu(matrix[~fixed,:][:,~fixed])
    return ids,fixed,factor,active,(col[active,None]+x)/n,weight,shear


def graph(n,e,q,amplitude):
    ids,fixed,factor,active,x,weight,shear = elastic(n,q)
    values = np.zeros((len(fixed),e+2))
    np.add.at(values[:,0],ids[:,:18],load(n,amplitude).reshape(-1,18))
    shapes = moments(x.ravel(),e).reshape(len(x),q,e+1).repeat(4,axis=1)
    mapping = r.fraction/r.G*np.einsum("cqj,q,qi->cij",shapes,weight,shear,optimize=True)
    np.add.at(values[:,1:],ids[active,:18],mapping)
    mobility = r.fraction/(r.G*r.h)*np.einsum("cqi,q,cqj->ij",shapes,weight,shapes,optimize=True)
    # A z + B f = L,   M V + K f = (G/h) B^T z.
    fields = np.zeros_like(values)
    fields[~fixed] = factor.solve(values[~fixed])
    effect = r.G/r.h*values[:,1:].T@fields
    compliance = mobility+effect[:,1:]
    np.testing.assert_allclose(compliance,compliance.T,atol=1.e-22)
    mass = .75/(6*e)*(np.diag([2]+[4]*(e-1)+[2])+np.diag(np.ones(e),1)+np.diag(np.ones(e),-1))
    return mass,compliance,effect[:,0],fields,ids


def stations(e,panels):
    x,w = r.gauss(8)
    s = .125+.75*((np.arange(e*panels)[:,None]+x)/(e*panels)).ravel()
    return s,np.tile(w*.75/(e*panels),e*panels)


def solve_surface(linear, rhs, N, ds, ages, half_step, record):
    """Symmetric Newton with a diagonal change of units at each iteration.
    Compute the law derivative independently via the closed aging integral.
    """
    def evaluate(x):
        v = N@x
        reaction = r.resistance(v,ages,half_step)
        return linear@x+N.T@(ds*reaction)-rhs
    x = np.zeros_like(rhs)
    for iteration in range(500):
        residual = evaluate(x)
        if peak(residual)<5.e-8:
            return x,peak(residual),iteration
        v = N@x
        z = np.abs(v)*half_step/1.e-6
        age = r.advance(v,ages,half_step)
        change = -ages*z*np.exp(-z)+half_step*(np.exp(-z)-np.divide(
            -np.expm1(-z),z,out=np.ones_like(z),where=z!=0))
        k = np.exp((.75+.01*np.log(age))/.0137)/2.e-6
        derivative = 4203173.4+70.e6*k*(.0137+.01*change/age)/np.hypot(1.,k*v)
        A = linear+N.T@((ds*derivative)[:,None]*N)
        scale = 1/np.sqrt(np.diag(A))
        try:
            delta = scale*np.linalg.solve(A*np.outer(scale,scale),-scale*residual)
        except np.linalg.LinAlgError:
            break
        # A residual decrease in the Euclidean norm bounds the search.
        for reduction in range(54):
            trial = x+delta*.5**reduction
            if np.linalg.norm(evaluate(trial))<np.linalg.norm(residual):
                x = trial
                break
        else:
            break
    return extended_surface(x,linear,rhs,N,ds,ages,half_step,iteration,record)


def solve(n,e,q,panels,amplitude,record=None):
    if record is None:
        record = []
    M,S,b,fields,ids = graph(n,e,q,amplitude)
    s,ds = stations(e,panels)
    N,age = moments(s,e),r.incoming(s)
    operator = M@np.linalg.inv(S)
    V,residual,iterations = solve_surface(operator@M,operator@b,N,ds,age,r.h,record)
    f = np.linalg.solve(S,b-M@V)
    solution = fields[:,0]-fields[:,1:]@f
    age1 = r.advance(N@V,age,2*r.h)
    # Fixed linear elastic endpoint equilibrium and full inventory imply
    # b_e=2b and M(2 V) as the target for the endpoint fields.
    fe = np.linalg.solve(S,2*b-2*M@V)
    try:
        instant,error,count = solve_surface(np.zeros_like(M),M@fe,N,ds,age1,0.,record)
        rounded = peak(M@fe-N.T@(ds*r.resistance(N@instant,age1,0.)))
    except (ArithmeticError, np.linalg.LinAlgError):
        instant,error,count,rounded = np.nan,np.nan,0,np.nan
    return np.c_[V,f],solution[ids],dict(balance=peak(M@V+S@f-b),
                                         law=peak(M@f-N.T@(ds*r.resistance(N@V,age))),
                                         iterations=iterations,solve_residual=residual,instant_law=error,
                                         rounded_law=rounded,instant_m_s=peak(instant),instant_iterations=count,
                                         work_J_m=2*r.h*(V@M@f))


if __name__ == "__main__":
    for i in (4,8,16):
        print(i,solve(16,i,4,4,110.e6)[2])
