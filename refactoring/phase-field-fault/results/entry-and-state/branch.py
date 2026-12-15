"""Static reaction used by M, independently checked on the Stage 9B DGQ2 mesh."""
from pathlib import Path
import sys

import numpy as np
from numpy.polynomial.legendre import leggauss
from numpy.polynomial import Polynomial
from scipy.optimize import brentq

from front import save,check

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/"cohesive-section"))
from equilibrium import Section,precision
from newton import solve

# U in micrometres. Integrate the continuum first integral after d=D sin²(angle).
unit = 10000./85.
def curve(peak,order=32):
    xi,w = leggauss(order)
    d = peak*np.sin(np.pi*(1+xi)/4)**2
    r = (1-peak)/np.sqrt(1+peak)
    dx = np.pi/2*w*np.sqrt(1+peak)*(1-d)/np.sqrt(3-peak-(1+peak)*d)
    H = d*(1+d)/(1-d)**2
    u = 1.5*r*(dx@H)
    elastic = .5*r*u
    surface = .75*dx@(2*d-r*r*H)
    return unit*u,r,10000*(elastic+surface)


def coefficients(order=32):
    peak = np.linspace(0.,.008,33)
    U,r,_ = np.array([curve(D,order) for D in peak]).T
    # Anchor the compression exactly at first activation.
    return Polynomial.fit(U[1:],(1-r[1:])/U[1:],6).convert().coef


fit = tuple(map(float,coefficients()))


def reduction(U):
    a,b,c,d,e,f,g = fit
    return U*(a+U*(b+U*(c+U*(d+U*(e+U*(f+U*g))))))


def exact(U,order):
    return curve(brentq(lambda D:curve(D,order)[0]-U,0.,.008,xtol=1.e-60),order)


def monotone_profile(D):
    # Parametrize z/ell = X(phi,D), d=D cos²(phi). Differentiate at fixed z.
    xi,w = leggauss(32)
    phi = np.linspace(0.,np.pi/2,257)
    p = np.cos(phi[:,None]*(1+xi)/2)**2
    q = 3-D-(1+D)*D*p
    jac = 2*np.sqrt(1+D)*(1-D*p)/np.sqrt(q)
    slope = .5/(1+D)-p/(1-D*p)+.5*(1+p+2*D*p)/q
    X_D = .5*phi*((jac*slope)@w)
    d = D*np.cos(phi)**2
    X_phi = 2*np.sqrt(1+D)*(1-d)/np.sqrt(3-D-(1+D)*d)
    derivative = np.cos(phi)**2+D*np.sin(2*phi)*X_D/X_phi
    # Evaluate the unreplaced continuum row from d_phi and X_phi.
    d_phi = -D*np.sin(2*phi)
    log_slope = -1/(1-d)+.5*(1+D)/(3-D-(1+D)*d)
    d_xx = (-2*D*np.cos(2*phi)-log_slope*d_phi**2)/X_phi**2
    raw = 1-2*d_xx-(1-reduction(curve(D)[0]))**2*(1+3*d)/(1-d)**3
    assert min(derivative)>=0 and X_D[-1]>=0
    check(raw,0.)
    return X_D[-1],min(derivative[:-1]),max(abs(raw))


def mesh_check(cells,values,starts):
    # Dimensionless DG model, as in Stage 9B. Row tests in that calibration.
    s = Section(cells)
    lower = np.zeros(s.count,dtype=precision)
    for U in values:
        u = U/unit
        lower.setflags(write=False)
        # Small-d obstacle has a compact cosine limit. This is a guess only.
        guess = np.where(abs(s.control_x)<np.pi/np.sqrt(3),
                         (1+np.cos(np.sqrt(3)*s.control_x))*2*u/(np.pi*np.sqrt(3)),0.)
        state,trace = solve(s,u,lower,guess)
        if U<=1.e-6:
            starts.extend(dict(cells=cells,U=U,**r) for r in trace)
        last = trace[-1]
        ref = exact(U,32)
        if state is not None:
            assert np.all(state["D"]>=lower)
            lower = state["D"]
        yield dict(cells=cells,U=U,passed=int(state is not None),r=last["t"]/1000.,
                   reference=ref[1],stress_difference=85*(last["t"]/1000.-ref[1]),
                   area=last["free"]*s.dx/6,**last)


if __name__=="__main__":
    out = Path(sys.argv[1])
    values = [1.e-8,1.e-7,1.e-6,.0001,.0005,.001,.01,.1,.25,.5,.75,1.]
    checks = []
    for U in values:
        D = brentq(lambda x:curve(x)[0]-U,0.,.008,xtol=1.e-60)
        slip,r,energy = curve(D)
        fine,R,total = curve(D,64)
        approx = 1-reduction(U)
        check(r,approx,1.e-13,0.)
        edge,minimum,raw = monotone_profile(D)
        checks.append(dict(edge_slope=edge,minimum=minimum,raw=raw,U=U,D=D,r=r,fit=approx,energy=energy,slip_error=slip-fine,
                           energy_error=energy-total,fit_MPa=85*(approx-r)))
    save(out,"branch",checks)
    starts = []
    save(out,"rows",[r for n in (128,1024,2048) for r in mesh_check(n,values,starts)])
    save(out,"starts",starts)
    print(fit)
