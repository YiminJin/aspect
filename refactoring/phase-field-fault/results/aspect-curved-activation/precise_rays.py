"""Regenerate prescribed sections from binary box edges, with no exported points as input."""
from bisect import bisect_right
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

from mpmath import mp
import numpy as np

here = Path(__file__).resolve().parent
mp.dps = 65
suspect = (1056,1068,1303,1314,1315)
controls = (1101,1154,1217,1218,1270,1304)
selected = sorted(suspect+controls)


def inputs(path):
    rows = path.read_text().splitlines()
    a,ell,q,n = rows[0].split()
    return float.fromhex(a),float.fromhex(ell),int(q),int(n),*(
        np.array([float.fromhex(x) for x in row.split()]) for row in rows[1:])


@lru_cache(None)
def gauss(order):
    nodes,weights = mp.gauss_quadrature(order,"legendre")
    return list(zip(nodes,weights))


class Chart:
    """All distances in metres. Solve x(foot,y)=face at fixed physical y."""
    def __init__(self, strike=6, normal=6, ideal=False):
        a,h,_,_,x,y,joins = inputs(here/"data/inputs.hex")
        self.ell = mp.mpf(h)
        self.a = mp.mpf(".08") if ideal else mp.mpf(a)
        self.x = [self.ell*j/3 for j in range(-18,19)] if ideal else list(map(mp.mpf,x))
        self.y = [self.ell*j/3 for j in range(-12,13)] if ideal else list(map(mp.mpf,y))
        self.joins = list(map(mp.mpf,joins))
        self.start,self.length = self.joins[2],self.joins[3]-self.joins[2]
        assert self.joins[:2]==[-self.joins[3],-self.start]
        # Mesh edges own coincident joins, including x=4 ell on this binary mesh.
        self.edges = self.split(self.x,self.joins)
        self.edges = self.split(self.edges,[self.inverse(i,j) for i in self.x for j in self.y])
        self.stations = []
        for lo,hi in zip(self.edges,self.edges[1:]):
            curved = self.jet((lo+hi)/2)[1]!=0
            for j,(q,w) in enumerate(gauss(strike if curved else 8)):
                foot = (lo+hi+q*(hi-lo))/2
                self.stations.append((lo,hi,j,foot,w*(hi-lo)/2,normal if curved else 4))

    def split(self,edges,events):
        result = list(edges)
        tol = mp.mpf(2)**(-47)*sum(abs(axis[0])+abs(axis[-1]) for axis in (self.x,self.y))
        for x in sorted(events):
            i = bisect_right(result,x)
            if 0<i<len(result) and min(x-result[i-1],result[i]-x)>tol:
                result.insert(i,x)
        return result

    def jet(self,x):
        d = min(mp.one,max(mp.zero,(abs(x)-self.start)/self.length))
        y = 16*self.a*self.length*mp.sign(x)*d**3*(mp.one/3-d/2+d*d/5)
        p = 16*self.a*d**2*(1-d)**2
        pp = 32*self.a*mp.sign(x)*d*(1-d)*(1-2*d)/self.length
        return y,p,pp

    def inverse(self,x,y):
        a = x
        for _ in range(14):
            h,p,pp = self.jet(a)
            residual = a-p*(y-h)-x
            if abs(residual)<mp.mpf("1e-60"):
                return a
            a -= residual/(1+p*p-pp*(y-h))
        raise ArithmeticError("vertex projection")

    def samples(self,key,rounding="",order=None):
        """High-precision controls. Insert a single rounding operation at a time."""
        lo,hi,j,x,dx,n = self.stations[key]
        if rounding=="foot":
            x = mp.mpf(float(x))
        h,p,pp = self.jet(x)
        g = mp.sqrt(1+p*p)
        cuts = list(self.y)
        if p:
            for face in self.x[1:-1]:
                y = h+(x-face)/p
                if self.y[0]<y<self.y[-1]:
                    cuts.append(y)
        cuts.sort()
        for span,(bottom,top) in enumerate(zip(cuts,cuts[1:])):
            y = (bottom+top)/2
            ix,iy = bisect_right(self.x,x-p*(y-h))-1,bisect_right(self.y,y)-1
            left,right = self.x[ix:ix+2]
            low,high = self.y[iy:iy+2]
            if rounding=="span":
                bottom,top = map(lambda z:mp.mpf(float(z)),(bottom,top))
            for q,w in gauss(order or n):
                y = (bottom+top+q*(top-bottom))/2
                J = 1-pp*(y-h)/(1+p*p)
                # Preserve both small complements. Neither uses a rounded 1-u.
                u = (x-left-p*(y-h))/(right-left)
                v = (y-low)/(high-low)
                U = (right-x+p*(y-h))/(right-left)
                V = (high-y)/(high-low)
                line = w*(top-bottom)*g/(2*J)
                if rounding=="basis":
                    u,U,v,V = [mp.mpf(float(t)) for t in (u,U,v,V)]
                if rounding=="weight":
                    line = mp.mpf(float(line))
                assert min(u,v,U,V)>0 and J>0
                yield (iy*36+ix,span,u,U,v,V,right-left,high-low,(1-p*p)/g**2,
                       2*p/g**2,line,1/J**2,(bottom-h)*g,(top-h)*g)


def extended(items):
    return np.array([str(x) for x in items],np.longdouble)


def ray_grid(chart):
    """Vectorized extended precision from the projected feet through both face distances."""
    axis,levels = extended(chart.x),extended(chart.y)
    stations = list(zip(*chart.stations))
    x,dx = map(extended,stations[3:5])
    curve = [chart.jet(k) for k in stations[3]]
    h,p,pp = map(extended,zip(*curve))
    g = np.sqrt(1+p*p)
    planes = np.tile(levels,(len(x),1))
    crossings = np.full((len(x),len(axis)-2),levels[-1])
    bent = p!=0
    crossings[bent] = h[bent,None]+(x[bent,None]-axis[None,1:-1])/p[bent,None]
    edges = np.sort(np.column_stack((planes,np.clip(crossings,levels[0],levels[-1]))),axis=1)
    ids,j = np.nonzero(np.diff(edges)>0)
    bottom,top = edges[ids,j],edges[ids,j+1]
    mid = (bottom+top)/2
    ix = np.searchsorted(axis,x[ids]-p[ids]*(mid-h[ids]))-1
    iy = np.searchsorted(levels,mid)-1
    n = np.array(stations[5])[ids]
    i = np.repeat(np.arange(len(n)),n)
    k = ids[i]
    first = np.searchsorted(k,np.arange(len(x)+1))
    quad,w = np.empty((2,len(k)),np.longdouble)
    for count in np.unique(n):
        nodes,weights = map(extended,zip(*gauss(int(count))))
        match = n[i]==count
        quad[match],w[match] = np.tile(nodes,match.sum()//count),np.tile(weights,match.sum()//count)
    ix,iy = ix[i],iy[i]
    X,Y = axis[ix+1]-axis[ix],levels[iy+1]-levels[iy]
    delta = top[i]-bottom[i]
    y = bottom[i]+delta*(1+quad)/2
    shift = p[k]*(y-h[k])
    u,U = (x[k]-axis[ix]-shift)/X,(axis[ix+1]-x[k]+shift)/X
    v,V = (y-levels[iy])/Y,(levels[iy+1]-y)/Y
    J = 1-pp[k]*(y-h[k])/(1+p[k]**2)
    assert min(u.min(),U.min(),v.min(),V.min())>0 and J.min()>.595
    return SimpleNamespace(k=k,first=first,foot=x,ds=dx*g,ix=ix,iy=iy,cell=iy*36+ix,
                           span=i-np.searchsorted(ids,k),lo=(bottom[i]-h[k])*g[k],
                           hi=(top[i]-h[k])*g[k],u=u,U=U,v=v,V=V,X=X,Y=Y,
                           J=J,R=1/J**2,line=w*delta*g[k]/(2*J),cos=(1-p*p)/g**2,sin=2*p/g**2)


def bits(path):
    actual = inputs(path)
    for a,b in zip(inputs(here/"data/inputs.hex"),actual,strict=True):
        assert np.asarray(a).tobytes()==np.asarray(b).tobytes()
    return actual
