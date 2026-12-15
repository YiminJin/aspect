"""Continuum weak load, signed log-speed roots and independent Q2 basis. SI."""
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq

G = 80.e9/3
K = 6.e4
strength = 85.e6
prestress = 95.e6
H = 2*G*K/strength**2 * .25*1.25/.75**2
fraction = H/(1+H)
half_band = .0625
h = .125
C = 2*half_band*fraction/(G*h)
front = .313
rise = .22
plateau = .60
fall = .20
amplitude = 55.e6
breaks = [front, front+rise, plateau, plateau+fall]


def incoming(x):
    return 1+.4*np.sin(10*np.pi*(x-.125)/.75)


def advance(v, age, duration):
    x = np.abs(v)*duration/1.e-6
    return age*np.exp(-x)+duration*np.divide(-np.expm1(-x), x, out=np.ones_like(x), where=x!=0)


def resistance(v, age, step=h):
    theta = advance(v, age, step)
    return .0137*70.e6*np.arcsinh(v/2.e-6*np.exp((.75+.01*np.log(theta))/.0137))+4203173.4*v


def signed(b, age, step=h, capacity=C):
    """Monotone bisection in log |V|, independent of the Newton derivative."""
    b = np.asarray(b)
    hi = np.log(np.where(b==0, 1., np.abs(b)))+1
    lo = hi-130.
    for _ in range(65):
        mid = (lo+hi)/2
        speed = np.exp(mid)
        upper = speed+capacity*resistance(speed, age, step)>np.abs(b)
        hi, lo = np.where(upper, mid, hi), np.where(upper, lo, mid)
    v = np.sign(b)*np.exp((lo+hi)/2)
    return v, resistance(v, age, step)


def profile(x):
    def ramp(origin, length):
        r = np.clip((x-origin)/length, 0., 1.)
        return np.array([r**3*(10-15*r+6*r*r), 30*r*r*(1-r)**2/length,
                         60*r*(1-r)*(1-2*r)/length**2])
    return ramp(front,rise)-ramp(plateau,fall)


def normal(y):
    # p and p' match at +-a. The mean of p over the band vanishes.
    z = np.abs(y-.25)
    a, width = half_band, 2*half_band
    r = np.clip((z-a)/width, 0., 1.)
    value = a*a/3
    p = np.where(z<=a, z*z/2-a*a/6, value*(1-r)**2*(1+2*r)+width*a*r*(1-r)**2)
    dp = np.where(z<=a, z, value*6*r*(r-1)/width+a*(1-r)*(1-3*r))
    ddp = np.where(z<=a, 1., np.where(r==1., 0., value*(12*r-6)/width**2+a*(6*r-4)/width))
    return p, np.sign(y-.25)*dp, ddp


def physical(x):
    return signed(C*amplitude*profile(x)[0], incoming(x))


threshold = brentq(lambda x: physical(x)[1]-(prestress-strength), front, front+rise)


@lru_cache(None)
def gauss(q):
    x, w = np.polynomial.legendre.leggauss(q)
    return (x+1)/2, w/2


def split(a, b, points, order):
    bounds = np.unique([a, b, *(x for x in points if a<x<b)])
    x, w = gauss(order)
    length = np.diff(bounds)[:,None]
    return (bounds[:-1,None]+length*x).ravel(), (length*w).ravel()


def basis(r):
    return (np.array([(1-2*r)*(1-r), 4*r*(1-r), r*(2*r-1)]),
            np.array([4*r-3, 4-8*r, 4*r-1]))


def weak_load(n, order, panels=30):
    """Integrate (σ*−σ_n):ε(test)/G. Split all nonpolynomial x intervals.
    Four normal points suffice for each piecewise cubic stream function.
    """
    y, wy = gauss(4)
    Y, dY = basis(y)
    p, dp, ddp = normal((np.arange(n//2)[:,None]+y)/n)
    mobile = fraction*(np.abs((np.arange(n//2)+.5)/n-.25)<half_band)
    points = list(np.linspace(front,front+rise,panels+1))+list(np.linspace(plateau,plateau+fall,panels+1))
    load = np.zeros((n//2,n,2,3,3))
    for i in range(n):
        x, wx = split(i/n,(i+1)/n,points,order)
        X, dX = basis(x*n-i)
        phi, dx, dxx = profile(x)
        t = amplitude*(ddp[:,:,None]*phi-p[:,:,None]*dxx)
        shear = (t+mobile[:,None,None]*(physical(x)[1]-t))/G
        normal_stress = 2*amplitude/G*dp[:,:,None]*dx

        def integral(field, A, B):
            return np.einsum('cyx,iy,jx->cij',field,A*wy,B*wx)
        load[:,i,0] = integral(normal_stress,Y,dX)+integral(shear,dY,X)
        load[:,i,1] = integral(shear,Y,dX)-integral(normal_stress,dY,X)
    return load.reshape(-1,18)


if __name__ == "__main__":
    print("F C threshold", fraction, C, threshold)
    for x in (front, threshold, front+rise, .56):
        print(x, physical(x))
    for n in (16,32,64):
        print(n, np.max(np.abs(weak_load(n,24)-weak_load(n,48))))
