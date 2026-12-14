"""Physical section observables evaluated on the converged DG field."""
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import brentq

from equilibrium import G, strength, toughness, basis, compliance, check

nodes, weights = leggauss(20)


def traces(s,D):
    return D[s.ids].reshape(-1,3)


def phase(s,D,x):
    """Take the right-hand trace at interior faces."""
    index = np.clip(np.searchsorted(s.nodes,x,side="right")-1,0,s.cells-1)
    y = (x-s.nodes[index])/s.dx
    left,mid,right = np.moveaxis(traces(s,D)[index],-1,0)
    return (1-y)**2*left+2*y*(1-y)*mid+y*y*right


def shear(s,state,x):
    return state["t"]/G*compliance(phase(s,state["D"],x),s.m)


def peak(s,D):
    # Both traces and every interior maximum of the Bernstein polynomial.
    left,mid,right = traces(s,D).T
    curvature = left-2*mid+right
    y = np.divide(left-mid,curvature,out=np.zeros_like(left),where=curvature<0)
    y = np.clip(y,0.,1.)
    values = np.column_stack((left,left+2*y*(mid-left)+curvature*y*y,right))
    cell,j = np.unravel_index(np.argmax(values),values.shape)
    return values[cell,j],s.nodes[cell]+s.dx*(0.,y[cell],1.)[j]


def partial_slip(s,state,lo,hi):
    """Physical slip in one (possibly cut) cell, bounds in x."""
    return s.ell*(hi-lo)/2*(weights@shear(s,state,(lo+hi+(hi-lo)*nodes)/2))


def radius(s,state):
    if state["u"]==0.:
        return np.nan,0.
    # Integrate from -4 up to the first quartile. Reflection gives x50.
    y = (nodes+1)/2
    d = traces(s,state["D"])@basis(y).T
    slip = s.dz/2*state["t"]/G*(compliance(d,s.m)@weights)
    cumulative = np.r_[0.,np.cumsum(slip)]
    target = cumulative[-1]/4
    j = np.searchsorted(cumulative,target)-1
    root = brentq(lambda x: cumulative[j]+partial_slip(s,state,s.nodes[j],x)-target,
                  s.nodes[j],s.nodes[j+1])
    return -root,cumulative[-1]*strength/toughness-state["u"]


def energy(s,D):
    left,mid,right = traces(s,D).T
    a,b = 2*(mid-left)/s.dz,2*(right-mid)/s.dz
    jump = right[:-1]-left[1:]
    face = s.Kf*s.ell**2*np.sum(90/s.dz*jump**2-(b[:-1]+a[1:])*jump)
    integral = s.dz*np.sum((left+mid+right)/3)
    volume = s.Kf*(integral+s.ell**2*s.dz*np.sum((a*a+a*b+b*b)/3))
    full = D[s.ids]
    check(volume+face,s.Kf*(integral+full@(s.stiffness@full)/2))
    support = np.count_nonzero(np.maximum.reduce([left,mid,right])>0)*s.dx/2
    return volume+face,face,np.max(abs(jump)),integral/s.ell,support


def observe(s,state,lower,trace):
    D,t,u = state["D"],state["t"],state["u"]
    assert np.all(lower<=D) and np.max(D)<1.
    surface,face,jump,moment,support = energy(s,D)
    center,location = peak(s,D)
    d = s.P@D
    H = compliance(d,s.m)
    active = d>0.
    a = H*t/G
    assert np.all(a[~active]==0.)
    U = s.weights@a
    check(U,u*toughness/strength)
    spring = s.weights[active]@(G*a[active]**2/(2*H[active]))
    check(spring,t*U/2)
    x50,defect = radius(s,state)
    last = trace[-1]
    increment = (D-lower)[s.ids]
    return dict(u=u,r=t/strength,D=center,x_peak=location,center=phase(s,D,0.),
                dx=s.dx,inner_dx=s.dx/(1-center),x50=x50,slip_check=defect,
                support=support,moment=moment,jump=jump,face=face,
                surface=surface,spring=spring,total=surface+spring,
                obstacle=state["R"]@increment,abs_work=abs(state["R"])@increment,
                kkt=last["kkt"],free_error=last["free_error"],reaction=last["reaction"],
                center_row=state["R"][s.count-1],iterations=last["iteration"])
