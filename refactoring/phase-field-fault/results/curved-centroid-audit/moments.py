"""Integrate material DG polynomials at true normal offsets, in metres."""
import numpy as np
from scipy.optimize import brentq

import archive
from chart import ell, H, guide, joins
from sections19 import values

limit = 3*ell


def frame(o,xi):
    y,p,second = guide(xi,o.chart.alpha)
    g = np.hypot(1,p)
    return y,p,g,second/g**3


def interfaces(o,xi,control=False):
    """Heights z of the original DG faces, plus known control support edges."""
    if control:
        return np.broadcast_to(np.r_[o.y.edges,-1.5*ell,1.5*ell],np.shape(xi)+(o.ny+3,))
    return o.chart.at(np.asarray(xi)[...,None],o.y.edges).z


def limits(o,xi,side):
    y,p,g,_ = frame(o,xi)
    a,b = sorted([side*2*ell,side*2.5*ell])
    if o.chart.alpha == 0:
        inside = (a<=xi)&(xi<=b)
        return np.where(inside,-limit,0.),np.where(inside,limit,0.)
    left,right = (xi-a)/p,(xi-b)/p
    return g*np.maximum(-limit-y,np.minimum(left,right)),g*np.minimum(limit-y,np.maximum(left,right))


def knots(o,side,control):
    """Subdivide ξ wherever two normal limits exchange order."""
    left,right = sorted([side*1.5*ell,side*3*ell])
    window = [side*2*ell,side*2.5*ell]
    cuts = [*o.x.edges,*joins,*window,left,right]
    for x in window:
        cuts.extend(o.chart.foot(x,y) for y in (-limit,limit))
    if o.chart.alpha or o.chart.beta:
        # Include both face sets against the clipped x and y boundaries,
        # symmetric complete-section limits, and each other. Find crossings
        # in vector batches. The face sum is affine in the monotone Y+.
        def differences(s):
            Y,p,g,_ = frame(o,s[...,None])
            z = interfaces(o,s,control)
            both = np.concatenate((z,-z),axis=-1)
            x,y = s[...,None]-p*both/g,Y+both/g
            terms = [x-v for v in window]+[y-limit,y+limit,both-limit,both+limit]
            if not control:
                terms.append((z[...,None]+z[...,None,:]).reshape(len(s),-1))
            return np.concatenate(terms,axis=-1)
        trial = np.linspace(left,right,65)
        dist = differences(trial)
        # Suppress roundoff on coincident interfaces.
        dist[:,np.max(abs(dist),axis=0)<1.e-14] = 0
        i,j = np.nonzero((dist[1:]*dist[:-1]<0))
        indices = np.arange(len(j))
        a,b = trial[i],trial[i+1]
        for _ in range(45):
            mid = (a+b)/2
            before = differences(mid)[indices,j]*dist[i,j]>0
            a,b = np.where(before,mid,a),np.where(before,b,mid)
        cuts.extend((a+b)/2)
        cuts.extend(trial[1:-1][np.any((dist[1:-1]==0)&(dist[2:]*dist[:-2]<0),axis=1)])
    seq = np.sort([s for s in cuts if left<=s<=right])
    return seq[np.r_[True,np.diff(seq)>1.e-14]]


def panels(breaks,order):
    """Gauss nodes inside each nonempty interval, grouped by foot."""
    t,w = np.polynomial.legendre.leggauss(order)
    span = np.diff(breaks,axis=1)
    row,col = np.nonzero(span>1.e-15)
    length = span[row,col,None]/2
    return (np.repeat(row,order),(breaks[row,col,None]+length*(1+t)).ravel(),
            (length*w).ravel())


def cells(axis,x):
    return np.clip(np.searchsorted(axis.edges,x,side="right")-1,0,axis.n-1)


def support(o,field,side,control=False):
    """Conservative bound for every occupied cell meeting the foot interval."""
    a,b = sorted([side*2*ell,side*2.5*ell])
    mask = (o.x.edges[1:]>a+1.e-14)&(o.x.edges[:-1]<b-1.e-14)
    live = np.any(field[:,mask]!=0,axis=(1,2,3))
    rho = np.maximum(abs(o.y.edges[:-1]),abs(o.y.edges[1:]))[live].max(initial=0.)
    worst = rho if control else np.hypot(1,.08)*(rho+2*guide(2.5*ell)[0])
    assert worst<limit,worst
    return worst


class NormalGrid:
    """Direct and reflected evaluations have the same ξ and distinct ρ."""
    def __init__(self,o,xi,row,z,weights,control=False):
        self.o,self.xi,self.row,self.z,self.w = o,xi,row,z,weights
        Y,p,g,k = frame(o,xi)
        self.Y,self.g,self.k = Y[row],g[row],k[row]
        self.y = self.Y+z/self.g
        self.J = 1-self.k*z
        self.clearance = H-np.max(abs(self.Y)+abs(z)/self.g)
        assert self.clearance>0 and self.J.min()>0
        self.j = cells(o.x,xi)
        self.strike = values((xi-o.x.edges[self.j])/o.x.h).T
        self.maps = []
        for sign in (1,-1):
            rho = sign*z if control else o.chart.ordinate(xi[row],self.Y+sign*z/self.g)
            i = cells(o.y,rho)
            self.maps.append((i,(rho-o.y.edges[i])/o.y.h))

    def evaluate(self,field,reflect=False):
        f = np.asarray(field,float).reshape(self.o.shape)
        c = np.einsum("yijk,ik->yij",f[:,self.j],self.strike)
        i,t = self.maps[int(reflect)]
        a,b,c = c[i,self.row].T
        return (1-t)*((1-t)*a+2*t*b)+t*t*c

    def split(self,D,other):
        w,z = self.w,self.z
        area = w*self.g*self.J
        mass = area@D
        even,odd = (D+other)/2,(D-other)/2
        even_mass = area@even
        assert min(mass,even_mass)>0
        mm = 1000/mass
        raw = (area*self.y)@D*mm
        guide_term = (area*self.Y)@D*mm
        window = (w*z)@even*mm
        curvature = -(w*self.k*z*z)@D*mm
        asymmetry = (w*z)@odd*mm
        first_even = (area*self.y)@even*mm
        first_odd = (area*self.y)@odd*mm
        closure = max(abs(raw-guide_term-window-curvature-asymmetry),abs(raw-first_even-first_odd))
        assert closure<1.e-9
        return dict(mass_mm2=mass*1.e6,y_mm=raw,guide=guide_term,window=window,
                    curvature=curvature,odd=asymmetry,even_mass_mm2=even_mass*1.e6,
                    even_y=first_even*mass/even_mass,raw_even=first_even,raw_odd=first_odd,
                    closure=closure,clearance_mm=self.clearance*1.e3)

    def whole(self,D):
        w,z = self.w*self.g,self.z
        M = w@D
        mJ = (w*self.J)@D
        assert min(M,mJ)>0
        def normal_sum(q):
            return np.bincount(self.row,weights=q)
        m = normal_sum(w*D)
        ok = m>0
        mean = normal_sum(w*D*z)[ok]/m[ok]
        variance = normal_sum(w*D*z*z)[ok]/m[ok]-mean**2
        weighted = normal_sum(w*D*z*self.J)[ok]/normal_sum(w*D*self.J)[ok]
        k = frame(self.o,self.xi)[3][ok]
        error = max(abs(weighted-mean+k*variance/(1-k*mean)))*1.e3
        assert error<1.e-9
        return dict(equal_mm2=M*1.e6,equal_y=(w*self.y)@D*1.e3/M,
                    equal_guide=(w*self.Y)@D*1.e3/M,offset=(w*z/self.g)@D*1.e3/M,
                    normal=(w*z)@D*1.e3/M,physical_mm2=mJ*1.e6,
                    physical_y=(w*self.J*self.y)@D*1.e3/mJ,
                    physical_z=(w*self.J*z)@D*1.e3/mJ,variance_error=error)


def grids(o,side,order,control=False):
    breaks = knots(o,side,control)
    _,xi,weight = panels(breaks[None,:],order)
    for complete in (False,True):
        if complete:
            mask = (side*xi>=2*ell)&(side*xi<=2.5*ell)
            low,high = -limit,limit
        else:
            a,b = limits(o,xi,side)
            mask = b>a
            low,high = a[mask,None],b[mask,None]
        edges = interfaces(o,xi[mask],control)
        both = np.sort(np.c_[edges,-edges],axis=1)
        row,z,w = panels(np.clip(both,low,high),order)
        q = NormalGrid(o,xi[mask],row,z,w*weight[mask][row],control)
        if not complete:
            assert abs(q.w@(q.g*q.J)-3*ell**2)<1.e-12
        yield q
