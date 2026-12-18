"""Discriminating directional tests on fixed bent material labels."""
from pathlib import Path
import sys

import numpy as np

from chart import ell, G, magnitude, save, peak, wide, a,b,Dc,eta
from operators import Domain
from mechanics import Mechanics, initial

points,weights = np.polynomial.legendre.leggauss(12)


def force(v,h,N):
    z = h*abs(v)/Dc
    theta = np.exp(-z)+h/2*(weights@np.exp(-np.outer(points+1,z)/2))
    return N*a*np.arcsinh(v/2.e-6*np.exp(.75/a)*theta**(b/a))+eta*v


def original(o,u,d,S,f):
    phi = o.N@d
    H = magnitude*phi*(1+phi)/(1-phi)**2
    Z = o.metric.cos2*S/G+o.B@u
    A = (Z-o.R*f[o.station]/G)*H/(1+H)
    t = G*(Z-A)-o.R*f[o.station]
    ru = o.K@u-o.B.T@(o.w*A)
    rd = o.direct(d)-o.N.T@(o.w*magnitude*(1+3*phi)*t*t/(2*G*(1-phi)**3))
    return ru,rd,o.integral(A)


def tangent(o,h):
    rng = np.random.default_rng(51)
    solver = Mechanics(o,6.e6,1.)
    old = initial(o,1.)
    u = rng.normal(size=len(old.u))*2.e-6
    u[o.nu:] *= 100
    du = .5*u
    d = np.zeros_like(o.base)
    s = np.abs(o.x.edges[:-1]+o.x.h/2)/ell
    patch = (s > 1.75) & (s < 3.5)
    cells = (abs(o.y.edges[:-1,None]+o.y.h/2) < 1.5*ell) & patch
    free = np.repeat(cells.ravel(),9)
    d[free] = rng.uniform(.03,.17,free.sum())
    dd = np.zeros_like(d)
    dd[free] = rng.uniform(-.05,.05,free.sum())
    active = patch[o.x.cell]
    S = 60.e6
    target = active*2.e-6
    _,_,f,V,data = solver.evaluate(old,u,d,S,h,target)
    fixed,border = solver.blocks(data,free)
    direction = np.r_[du,dd[free]].astype(float)
    predicted = fixed@direction+border.T@(border@direction)
    assert peak((fixed-fixed.T).data) < 1.e-12
    # Independent fixed-f mixed, phase and station rows. Vary f in Pa.
    df = rng.normal(size=o.ns)*3.e6*active
    phi,F,tau,Hp,den,_ = data
    dZ = o.B@du-df[o.station]*o.R/G
    dphi = o.N@dd
    dtau = (1-F)*(G*dZ-Hp*dphi*tau)
    dA = dZ-dtau/G
    derivative = o.integral(dA)
    V = np.where(active,.7*np.cos(o.x.x/ell),0.) if V is None else V
    dv = .25*V
    z = h*abs(V)/Dc
    theta = np.exp(-z)+h*np.divide(-np.expm1(-z),z,out=np.ones_like(z),where=z!=0)
    slope = eta+solver.N*(a+b*(((1-z)+h)*np.exp(-z)/theta-1))/np.hypot(V,2.e-6*np.exp(-.75/a)*theta**(-b/a))
    exact = (o.K@du-o.B.T@(o.w*dA),
             o.surface@dd-o.N.T@(o.w*(6*magnitude*(1+phi)/(1-phi)**4*dphi*tau**2+2*Hp*tau*dtau)/(2*G)),
             derivative-h*dv,df-slope*dv)

    def sample(e):
        q,w = u+e*du,d+e*dd
        v,r = V+e*dv,f+e*df
        m,p,U = original(o,q,w,S,r)
        _,_,reaction,_,_ = solver.evaluate(old,q,w,S,h,target)
        mech,phase,_ = original(o,q,w,S,reaction)
        return m,p,U-h*v,r-force(v,h,solver.N),np.r_[mech,phase[free]/G]

    for step in (.1,.03,.01,.003,.001,.0003,.0001,.00003,.00001):
        plus,minus = sample(step),sample(-step)
        differences = [(x-y)/(2*step) for x,y in zip(plus,minus)]
        errors = [peak(x-y)/peak(y) for x,y in zip(differences,(*exact,predicted))]
        pressure = peak((differences[0]-exact[0])[o.nu:])/peak(exact[0][o.nu:])
        yield dict(h=h,step=step,pressure=pressure,
                   **dict(zip(("mixed","phase","capacity","law","condensed"),errors)))


def onset(o):
    """One-sided bent coefficient in an unformed column. No smoothing at zero."""
    old = initial(o,1.)
    solver = Mechanics(o,6.e6,1.)
    v = np.zeros_like(o.base)
    i = np.searchsorted(o.x.edges,2.1*ell)-1
    row = np.ravel_multi_index((o.ny//2+3,i,1,1),o.shape)
    v[row] = 1
    p = o.N@v
    S = 82.e6
    Z = o.metric.cos2*S/G
    den = o.integral(p*o.R)
    star = np.divide(G*o.integral(p*Z),den,out=np.zeros_like(den),where=den>0)
    A1 = magnitude*p*(Z-o.R*star[o.station]/G)
    assert peak(o.integral(A1)) < 1.e-11*peak(o.integral(abs(A1)))
    assert min(A1) < 0 < max(A1)
    predicted = o.mass[row]-G/2*o.w@(magnitude*p*Z**2)
    assert predicted > 0
    for e in (1.e-3,1.e-5,1.e-7,1.e-9,1.e-11,1.e-13):
        d = e*v
        _,_,f,_,data = solver.evaluate(old,old.u,d,S,0.,old.slip)
        delta = o.mass@d+.5*d@(o.surface@d)-G/2*o.w@(data[1]*Z**2)
        yield dict(step=e,row=row,xi=o.x.edges[i]/ell,star=peak(star),error=peak(f-star)/peak(star),
                   variation=abs(delta/e-predicted),min_C=min(data[4][den>0])/G,
                   cancellation=peak(o.integral(data[-1]))/peak(o.integral(abs(data[-1]))))


def quadrature(order,normal):
    o = Domain(alpha=.08,beta=1,order=order,normal=normal)
    # Identical coefficients at all orders. Nonzero jumps and tangential flux.
    rng = np.random.default_rng(7)
    d = rng.uniform(.02,.3,len(o.base)).astype(wide)
    u = rng.normal(size=o.K.shape[0])*1.e-6
    f = 5.e6*np.sin(o.x.x/ell)
    rm,rd,U = original(o,u,d,75.e6,f)
    return dict(order=order,normal=normal,stations=o.ns,at1=d@o.variation(d),
                volume=sum(o.w@(D@d)**2 for D in o.grad),
                faces=sum(w@((J@d)*(pen*(J@d)-2*(M@d))) for J,M,w,pen in o.faces),
                mixed=u@rm,phase=d@rd,station=o.ds@(f*U))


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    o = Domain(alpha=.08,beta=1)
    fd = [r for h in (62.5e-9,0.) for r in tangent(o,h)]
    save(dest/"tangent.csv",fd)
    entry = list(onset(o))
    save(dest/"onset.csv",entry)
    rules = [quadrature(n,m) for n,m in ((8,4),(8,6),(8,8),(10,8),(12,10))]
    save(dest/"quadrature.csv",rules)
    for h in (62.5e-9,0.):
        for key in list(fd[0])[2:]:
            assert min(r[key] for r in fd if r["h"] == h) < 1.e-7,key
    assert entry[-1]["error"] < 1.e-10 and entry[-1]["variation"] < 1.e-6
