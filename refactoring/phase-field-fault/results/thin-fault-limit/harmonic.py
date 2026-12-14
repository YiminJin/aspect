"""Mixed Taylor-Hood harmonic solve. No reference values enter the system.

Divide velocities by V and stresses by kappa*V, leaving z in metres.
The harmonic is exact in the tangential direction. Here p=1/m and I=1 m.
"""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from numpy.polynomial.legendre import leggauss

from common import check, density, phase, compliance, kappa

p = 1.
speed = .001


def interpolation(values,cells,stride):
    width = values.shape[1]
    nodes = stride*cells[:,None]+np.arange(width)
    return sparse.csr_matrix((values.ravel(),nodes.ravel(),np.arange(len(nodes)+1)*width),
                             shape=(len(nodes),stride*(max(cells)+1)+1))


def quadrature(n,ell,cut,order):
    step = 2*ell/n
    count = n*cut
    xi,w = leggauss(order)
    cell = np.repeat(np.arange(count),order)
    x = np.tile((1+xi)/2,count)
    z = (cell-count/2+x)*step
    area = np.tile(w*step/2,count)
    N = interpolation(np.column_stack(((1-x)*(1-2*x),4*x*(1-x),x*(2*x-1))),cell,2)
    D = interpolation(np.column_stack((4*x-3,4-8*x,4*x-1))/step,cell,2)
    M = interpolation(np.column_stack((1-x,x)),cell,1)
    return z,area,N,D,M


def solve(ell,n,law,order=8,cut=2,deviator=False,robin=1.,m_scale=1.,corrections=2):
    z,w,N,D,M = quadrature(n,ell,cut,order)
    d = phase(density(z/ell)/ell,ell)
    H = m_scale*compliance(d,ell)
    I = w@H
    check(I,m_scale,1.e-13,0.)
    chi = H/I
    mobile = H/(1+H)
    size = N.shape[1]
    shear = sparse.hstack([D,p*N],format="csr")
    div = sparse.hstack([-p*N,D],format="csr")

    def gram(A,weight):
        return A.T@sparse.diags(w*weight)@A

    block = sparse.block_diag([gram(N,2*p*p),gram(D,2.)],format="csr")
    if deviator:
        block -= gram(div,2/3)
    outward = np.zeros(2*size)
    walls = [0,size-1,size,2*size-1]
    outward[walls] = 2*p*robin
    block += sparse.diags(outward)
    incompressible = -M.T@sparse.diags(w)@div
    zeros = np.zeros(M.shape[1])
    if law=="L":
        # q/V=mobile*(gamma+C/I). Solve for -f/(kappa V) alongside X,Z,pressure.
        bulk = block+gram(shear,1-mobile)
        column = -(shear.T@(w*mobile))[:,None]
        system = sparse.bmat([[bulk,incompressible.T,column],
                              [incompressible,None,None],
                              [column.T,None,sparse.csr_matrix([[-w@mobile]])]],format="csc")
        rhs = np.r_[np.zeros(2*size),zeros,-1.]
    else:
        assert law=="R"
        # The prescribed rate supplies a volume load. Its conjugate
        # reaction is evaluated with the solved shear, including the spring.
        bulk = block+gram(shear,1.)
        system = sparse.bmat([[bulk,incompressible.T],[incompressible,None]],format="csc")
        rhs = np.r_[shear.T@(w*chi),zeros]
    factor = splu(system)
    solution = factor.solve(rhs)
    # For narrow bands the derivative blocks grow as n/ell. Refine using
    # the weak equations integrated afresh, not a matrix-vector subtraction.
    if corrections:
        solution = solution.astype(np.longdouble)
    for iteration in range(corrections+1):
        X,Z = solution[:size],solution[size:2*size]
        pressure = M@solution[2*size:2*size+len(zeros)]
        ex,ez = -p*(N@X),D@Z
        gamma = D@X+p*(N@Z)
        divergence = ex+ez
        third = divergence/3 if deviator else np.zeros_like(ex)
        axial,normal,out = 2*(ex-third),2*(ez-third),-2*third
        if law=="L":
            force = -solution[-1]
            rate = mobile*(gamma-force)
        else:
            rate = chi
            force = (w*chi)@(gamma-rate)-1/I
        t = gamma-rate
        # Independent uncondensed weak tests and work. Include the normal
        # pressure even though its integrated power should vanish.
        rx = D.T@(w*t)-p*N.T@(w*(axial-pressure))
        rz = p*N.T@(w*t)+D.T@(w*(normal-pressure))
        boundary = [0,-1]
        rx[boundary] += 2*p*robin*X[boundary]
        rz[boundary] += 2*p*robin*Z[boundary]
        if iteration<corrections:
            error = np.r_[rx,rz,-M.T@(w*divergence)]
            if law=="L":
                error = np.r_[error,1-w@rate]
            solution -= factor.solve(error.astype(float))
    residual = max(abs(np.r_[rx,rz]))
    continuity = max(abs(M.T@(w*divergence)))
    active = H>0
    line = w@rate-1
    constraint = (w*chi)@(t-force)-1/I
    local = t[active]-force-rate[active]/H[active]
    assert np.all(rate[~active]==0.)
    C = -I*force
    bulk_power = w@((axial**2+normal**2+out**2)/2+t*t)
    spring = w[active]@(rate[active]**2/H[active])
    exterior = 2*p*robin*sum(X[boundary]**2+Z[boundary]**2)
    pressure_power = w@(pressure*divergence)
    work = I*(bulk_power+spring+exterior-pressure_power)
    shape = (t-force)*I if law=="L" else np.ones_like(t)
    rms = np.sqrt((w*chi)@(shape-1)**2)
    # The last velocity DOFs on the two cuts also test the Robin sign.
    row = dict(s=ell,n=n,order=order,cut=cut,dev=int(deviator),law=law,I_m=I,
               C=C,f_Pa=force*kappa*speed,bulk=I*bulk_power,spring=I*spring,
               exterior=I*exterior,pressure=I*pressure_power,work_defect=work-C,
               momentum=residual,continuity=continuity,div_rms=np.sqrt(w@divergence**2),
               line=line,constraint=constraint,local=max(abs(local)),rms=rms)
    return row,dict(z=z,w=w,d=d,H=H,X=X,Z=Z,ex=ex,ez=ez,gamma=gamma,
                    pressure=pressure,t=t,q=rate,force=force,shape=shape)


def verify(row):
    for key in ("momentum","continuity","line","constraint","pressure"):
        check(row[key],0.,1.e-10,0.)
    if row["law"]=="L":
        check(row["local"],0.)
    assert row["f_Pa"]<0
    check(row["C"]+row["work_defect"],row["C"])
