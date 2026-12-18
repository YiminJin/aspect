"""Geometry, energy pairing and stationary labels, without propagation."""
from pathlib import Path
import sys
import numpy as np
from scipy.sparse.linalg import eigsh

from chart import Chart, ell, L, H, G, save, peak, guide
from operators import Domain


def geometry(o):
    m = o.metric
    chart = o.chart
    x = np.linspace(-L,L,265)
    y = np.linspace(-H,H,47)
    Y,p,dd = guide(x,chart.alpha)
    outer = chart.at(x[None,:],y[:,None])
    assert np.all(np.diff(outer.x,axis=1) > 0) and np.all(np.diff(outer.y,axis=0) > 0)
    assert peak(outer.x[:,[0,-1]]-[-L,L]) < 1.e-15
    assert peak(outer.y[[0,-1],:]-np.array([[-H],[H]])) < 1.e-15
    inverse = [chart.foot(a,b) for a,b in zip(outer.x.ravel()[::97],outer.y.ravel()[::97])]
    err = peak(inverse-np.tile(x,len(y))[::97])
    assert err < 1.e-14 and peak(chart.ordinate(x,outer.y)-y[:,None]) < 1.e-14
    assert peak(outer.x-x+p*outer.z/outer.g) < 1.e-14 and peak(outer.y-Y-outer.z/outer.g) < 1.e-14
    arc = abs(sum(o.ds)-2*chart.arc(L))
    area = abs(sum(o.w.astype(np.longdouble))-4*H*L)
    assert arc < 1.e-12 and area < 1.e-12 and m.J.min() > .595
    normal = peak(np.sum(o.weights*m.J.reshape(-1,o.ns),axis=0)-2*H*m.g[:o.ns])
    assert normal < 1.e-13
    # Test the chain rule on exact lifts of translations, rotation, extension
    # and simple shear. Treat physical x analytically, without projecting it.
    from scipy.sparse import csr_matrix
    x_xi = m.base-m.p*m.yx
    dx,dy = m.gradients(csr_matrix(np.c_[x_xi,m.yx]),csr_matrix(np.c_[-m.p*m.yr,m.yr]))
    inverse_gradient = max(peak(dx.toarray()-[1,0]),peak(dy.toarray()-[0,1]))
    assert inverse_gradient < 1.e-13
    n = np.c_[-m.p, np.ones_like(m.p)]/m.g[:,None]
    t = np.c_[n[:,1],-n[:,0]]
    for matrix,reference in ((np.zeros((2,2)),0.),(np.array([[0.,-1],[1,0]]),0.),
                             (np.diag([1.,-1]),-2*m.sin2),(np.array([[0.,1],[0,0]]),m.cos2)):
        grad = np.stack([dx@matrix.T,dy@matrix.T],axis=2)
        assert peak(np.trace(grad,axis1=1,axis2=2)) < 1.e-13
        strain = grad+grad.transpose(0,2,1)
        shear = lambda a,b: np.einsum("ij,ijk,ik->i",a,strain,b)
        assert peak(shear(t,n)-reference) < 1.e-13
    assert peak(shear(n,n)+m.sin2) < 1.e-13
    assert peak((o.K-o.K.T).data) < 1.e-12
    assert peak((o.L-o.L.T).data) < 1.e-10
    return dict(inverse=err,area=area,arc=arc,normal=normal,J_min=m.J.min(),chain=inverse_gradient)


def pairing(o):
    m = o.metric
    f = .75+np.cos(4*o.x.x/ell)
    force = f[o.station]
    mask = (np.abs(m.x+m.p*m.z/m.g) > 1.8*ell) & (abs(m.x+m.p*m.z/m.g)<3.7*ell)
    v = mask*(.7+.25*np.sin(7*m.y/ell)+.5*m.y/H)
    q = v*(np.cos(m.x/ell)+1.3*m.y/H)
    total = o.ds@(f*o.integral(q))
    norm = o.w@abs(q*force*o.R)
    right = o.w@(q*force*o.R)
    bad = abs(total-o.w@(q*force))/norm
    if o.chart.alpha:
        assert bad > 1.e-4
    # Constrained birth. Both signs of local motion with zero inventory.
    Z = .1*m.y/H+.25*m.cos2
    ratio = o.integral(v*o.R)
    star = np.divide(o.integral(v*Z),ratio,out=np.zeros(o.ns),where=ratio>0)
    mode = v*(Z-star[o.station]*o.R)
    cancel = peak(o.integral(mode))/peak(o.integral(abs(mode)))
    assert peak(star) > .1 and cancel < 1.e-11
    dz = np.repeat(o.y.w,o.ns)*m.g*m.yr
    F = v/(1+v)
    independent = np.sum((F*dz/m.J**3).reshape(-1,o.ns),axis=0)
    compliance = peak(o.integral(F*o.R)-independent)/peak(independent)
    assert max(compliance,abs(total-right)/norm) < 1.e-11
    return dict(adjoint=abs(total-right)/norm,wrong=bad,cancel=cancel,compliance=compliance)


def run(folder):
    rows = []
    for alpha in (0.,.08,-.08):
        for beta in (0,1,-1):
            o = Domain(alpha=alpha,beta=beta)
            if beta == 0:
                xi,ds = o.x.x,o.ds
            if alpha:
                assert np.array_equal(xi,o.x.x) and np.array_equal(ds,o.ds)
            # The complete Schur numerator must have just one constant mode.
            C = o.C
            modes = np.sort(eigsh(C@C.T,k=2,which="SM",return_eigenvectors=False,
                                  v0=np.random.default_rng(43).normal(size=C.shape[0])))
            assert abs(modes[0]) < 1.e-15 and modes[1] > 1.e-8
            rows.append(dict(alpha=alpha,beta=beta,stations=o.ns,**geometry(o),**pairing(o),
                             null=modes[0],next_mode=modes[1]))
            print(rows[-1],flush=True)
    save(folder/"geometry.csv",rows)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
