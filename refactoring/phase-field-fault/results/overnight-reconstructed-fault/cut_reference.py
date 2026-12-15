"""Independent field integration and log-speed root on each line."""
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"transverse-rsf"))
import sections

G = 80.e9/3
critical = 85.e6
K = 6.e4
h = .125


def smooth(r):
    r = np.minimum(1., np.maximum(0.,r))
    return (3-2*r)*r*r


def load(s, head, amplitude):
    sign = amplitude if amplitude!=2 else 1-2*smooth((s-.61)/.18)
    return 58.e6*sign*smooth((s-head)/.18)


def phase(z):
    return .25*np.minimum(1.,np.maximum(0.,(z-.05)/.1))


def mobility(d):
    H = 2*G*K/critical**2*d*(1+d)/(1-d)**2
    return H/(1+H)/(G*h)


C = quad(lambda z: mobility(phase(z)),.05,.4,points=[.15],epsabs=1.e-25)[0]


def advance(v, age, dt):
    x = abs(v)*dt/1.e-6
    return age+dt if x==0. else age*np.exp(-x)-dt*np.expm1(-x)/x


def reference(b, capacity, s, age=None):
    if age is None:
        age = 1+.25*s
    if not b:
        return 0.,0.,age+2*h
    def resistance(y):
        theta = advance(np.exp(y),age,h)
        return 70.e6*.0137*np.arcsinh(np.exp(y+(.75+.01*np.log(theta))/.0137)/2.e-6)+4203173.4*np.exp(y)

    y = brentq(lambda y: np.exp(y)+capacity*resistance(y)-abs(b),min(-185.,np.log(abs(b))-120.),np.log(abs(b))+1,
               xtol=1.e-14,rtol=1.e-15)
    return np.copysign(np.exp(y),b), np.copysign(resistance(y),b), advance(np.exp(y),age,2*h)


@lru_cache(None)
def physical(s, head, amplitude=1.):
    return reference(C*load(s,head,amplitude),C,s)


@lru_cache(None)
def gauss(n):
    return np.polynomial.legendre.leggauss(n)


def discrete(n, angle, offset, head, s, amplitude, order):
    """Reconstruct Q2 d(u_t)/dz independently with tensor Lagrange polynomials."""
    t = np.array([np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))])
    normal = np.array([-t[1],t[0]])
    shift = np.array([offset,-.7*offset])
    pitch = 2/n
    # Change units from the earlier unit-thickness cuts to 0.8 m here.
    z, w = sections.cuts((s-.5)/.8,t,normal,pitch/.8,shift)
    lo, hi = np.split(.8*z,2)
    xi, weights = gauss(order)
    half = np.split(.8*w,2)[0]
    z = ((lo+hi)[:,None]/2+half[:,None]*xi).ravel()
    dz = (half[:,None]*weights).ravel()
    coordinates = ((s-.5)*t+z[:,None]*normal)/pitch-shift
    indices = np.floor(coordinates)
    x,y = (coordinates-indices).T

    def shapes(r):
        return [(1-2*r)*(1-r),4*r*(1-r),r*(2*r-1)], [4*r-3,4-8*r,4*r-1]
    X,dX = shapes(x)
    Y,dY = shapes(y)
    T, d = 0., 0.
    for i in range(3):
        for j in range(3):
            nodes = pitch*(indices+[i/2,j/2]+shift)
            r = nodes@normal
            if i!=1 and j!=1:
                d += phase(r)*(x if i else 1-x)*(y if j else 1-y)
            u = load(.5+nodes@t,head,amplitude)*np.maximum(r,0.)
            T += u*(normal[0]*dX[i]*Y[j]+normal[1]*X[i]*dY[j])/pitch
    weights = dz*mobility(d)
    b, capacity = weights@T, weights.sum()
    return b,capacity,*reference(b,capacity,s)


def drive(f):
    return ((95.e6-f)/critical)**2


def row(x, w, f, center, span):
    """Interior tensor Bernstein variation B1*B1 on a virgin 4 cm strip."""
    u = (x-center)/span+.5
    test = np.where((u>=0)&(u<=1),2*u*(1-u),0.)
    area = w*test*.04/3
    if not area.sum():
        return np.nan,np.nan
    mean = area@f/area.sum()
    variance = area@((f-mean)**2)/area.sum()
    return K*(area@(1-drive(f))), mean+np.sqrt(critical**2-variance)
