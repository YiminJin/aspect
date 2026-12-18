"""Stationary normal sections in a fixed Cartesian box. SI throughout."""
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy import sparse as sp

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent/"loading-timescale"))
import loading
from slab import ell, density, G, magnitude, columns, peak, wide, save
from coupled import State, age, balance, Dc, a, b, eta
from hold import table
sys.path.insert(0,str(here))

L, H = 6*ell, 4*ell
joins = np.array([-4.,-1.5,1.5,4.])*ell


def guide(xi, alpha=.08):
    """Height, slope and second derivative in physical foot abscissa."""
    length = 2.5*ell
    t = np.clip((np.abs(xi)-1.5*ell)/length,0.,1.)
    height = np.sign(xi)*16*alpha*length*t**3*(1/3-t/2+t*t/5)
    slope = 16*alpha*t**2*(1-t)**2
    second = np.sign(xi)*32*alpha*t*(1-t)*(1-2*t)/length
    return height,slope,second


@dataclass(frozen=True)
class Chart:
    alpha: float
    beta: int = 0

    def __post_init__(self):
        assert abs(self.alpha) <= .08 and abs(self.beta) <= 1

    def at(self,xi,rho):
        return Metric(self,xi,rho)

    def foot(self,x,y):
        def residual(xi):
            height,p,_ = guide(xi,self.alpha)
            return xi-p*(y-height)-x
        return brentq(residual,-L,L,xtol=1.e-16)

    def ordinate(self,xi,y):
        # Root inside the box, rationalized at zero mesh displacement.
        shift = self.beta*guide(xi)[0]
        return 2*(y-shift)/(1+np.sqrt(1-4*shift*(y-shift)/H**2))

    def arc(self,xi):
        return quad(lambda t: np.hypot(1,guide(t,self.alpha)[1]),0.,xi,
                    points=joins,epsabs=1.e-14,epsrel=1.e-14)[0]


class Metric:
    def __init__(self,chart,xi,rho):
        Y,p,dd = guide(xi,chart.alpha)
        shift,tilt,_ = guide(xi)
        shape = chart.beta*(1-(rho/H)**2)
        y = rho+shift*shape
        self.x,self.y = xi-p*(y-Y),y
        self.g = np.hypot(1,p)
        self.p = p
        self.z = self.g*(y-Y)
        self.J = 1-dd*self.z/self.g**3
        self.base = self.g**2*self.J
        self.yr = 1-2*chart.beta*shift*rho/H**2
        self.yx = tilt*shape
        self.det = self.base*self.yr
        self.cos2 = (1-p*p)/(1+p*p)
        self.sin2 = 2*p/(1+p*p)

    def gradients(self,dxi,drho):
        dx = scale(1/self.base,dxi-scale(self.yx/self.yr,drho))
        return dx,scale(self.p,dx)+scale(1/self.yr,drho)


def scale(v,A):
    return A.multiply(np.asarray(v).reshape(-1,1)).tocsr()


class Axis:
    """Gauss panels share the cell polynomial and original column identity."""
    def __init__(self,n,extent,order,split=False):
        self.h = h = 2*extent/n
        self.n = n
        self.edges = edges = (np.arange(n+1)-n/2)*h
        nodes,w = np.polynomial.legendre.leggauss(order)
        pieces = []
        for i,(a,b) in enumerate(zip(edges,edges[1:])):
            knots = [a,*[s for s in joins if split and a+1.e-14 < s < b-1.e-14],b]
            for l,r in zip(knots,knots[1:]):
                pieces.append((i,(l+r)/2+nodes*(r-l)/2,w*(r-l)/2))
        self.cell = np.repeat([i for i,_,_ in pieces],order)
        self.x = np.concatenate([x for _,x,_ in pieces])
        self.w = np.concatenate([w for _,_,w in pieces])
        t = (self.x-edges[self.cell])/h
        self.u = self.matrix(self.cell,2,[(1-t)*(1-2*t),4*t*(1-t),t*(2*t-1)])
        self.d = self.matrix(self.cell,2,[(4*t-3)/h,(4-8*t)/h,(4*t-1)/h])
        self.p = self.matrix(self.cell,1,[1-t,t])
        self.P,self.D = self.bernstein(self.cell,t)

    def matrix(self,cell,stride,values):
        m = len(values)
        cols = stride*cell[:,None]+np.arange(m)
        return sp.csr_matrix((np.array(values).T.ravel(),cols.ravel(),np.arange(len(cell)+1)*m),
                             shape=(len(cell),stride*self.n+int(stride<3)))

    def bernstein(self,cell,t):
        t = np.asarray(t,dtype=wide)
        return (self.matrix(cell,3,[(1-t)**2,2*t*(1-t),t**2]),
                self.matrix(cell,3,[2*(t-1)/self.h,2*(1-2*t)/self.h,2*t/self.h]))

    def boundary(self,right):
        return self.bernstein(np.arange(self.n-1)+int(right),np.full(self.n-1,0 if right else 1))


def product(y,x):
    return sp.kron(y,x,format="csr")


def grid(chart,xi,rho):
    return chart.at(np.tile(xi,len(rho)),np.repeat(rho,len(xi)))
