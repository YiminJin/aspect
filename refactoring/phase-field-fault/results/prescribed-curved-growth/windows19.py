"""Cartesian windows clipped against the chart, independent of mesh alignment."""
import numpy as np
from scipy.optimize import brentq

from chart import ell,guide,H,joins
from sections19 import values

limit = 3*ell


def rule(a,b,order):
    z,w = np.polynomial.legendre.leggauss(order)
    return (a+b)/2+z*(b-a)/2,w*(b-a)/2


def interval(o,x,side):
    """Offset limits at an integration abscissa from the two physical x cuts."""
    l,r = sorted([side*2*ell,side*2.5*ell])
    Y,p,_ = guide(x,o.chart.alpha)
    if p == 0:
        return (-limit,limit) if l <= x <= r else (0.,0.)
    a,b = sorted([Y+(x-l)/p,Y+(x-r)/p])
    return max(-limit,a),min(limit,b)


def subdivisions(o,side):
    """Split at guide joins, element faces, corners and all edge intersections."""
    chart = o.chart
    cut = [side*2*ell,side*2.5*ell]
    left,right = sorted([side*1.5*ell,side*3*ell])
    knots = [*o.x.edges,*joins,left,right]
    for rho in o.y.edges:
        for x in cut:
            knots.append(brentq(lambda s: chart.at(s,rho).x-x,left,right,xtol=1.e-16))
        for y in (-limit,limit):
            def distance(s):
                return chart.at(s,rho).y-y
            if distance(left)*distance(right)<0:
                knots.append(brentq(distance,left,right,xtol=1.e-16))
    for x in cut:
        for y in (-limit,limit):
            knots.append(chart.foot(x,y))
    return sorted(set(t for t in knots if left<=t<=right))


class Window:
    """Precompute physical area and first moment on the same clipped elements."""
    def __init__(self,o,side,order):
        chart = o.chart
        self.area,self.moment = np.zeros((2,*o.shape))
        self.second = 0.
        knots = subdivisions(o,side)
        z,w = np.polynomial.legendre.leggauss(order)
        for a,b in zip(knots,knots[1:]):
            if b-a < 1.e-15:
                continue
            j = np.searchsorted(o.x.edges,(a+b)/2)-1
            for xi,weight in zip(*rule(a,b,order)):
                lo,hi = interval(o,xi,side)
                if hi<=lo:
                    continue
                lower = np.maximum(o.y.edges[:-1],chart.ordinate(xi,lo))
                upper = np.minimum(o.y.edges[1:],chart.ordinate(xi,hi))
                mask = upper > lower
                width = (upper-lower)[mask,None]/2
                rho = lower[mask,None]+width*(1+z)
                m = chart.at(xi,rho)
                assert np.min(side*m.x) >= 2*ell-1.e-14 and np.max(side*m.x) <= 2.5*ell+1.e-14
                W = weight*w*width*m.det
                self.second += np.sum(W*m.y**2)
                normal = values((rho-o.y.edges[:-1][mask,None])/o.y.h)
                strike = values((xi-o.x.edges[j])/o.x.h)
                for array,mass in ((self.area,W),(self.moment,W*m.y)):
                    array[mask,j] += np.sum(normal*mass,axis=2).T[:,:,None]*strike
        assert abs(self.area.sum()-3*ell**2) < 1.e-12
        assert abs(self.moment.sum()) < 1.e-13

    def measure(self,d):
        mass = self.area.ravel()@d
        assert mass>0
        return mass,self.moment.ravel()@d/mass


def even_field(o):
    """DG Bernstein interpolation of an even Cartesian scalar at Q2 nodes."""
    s = o.x.edges[:-1,None]+o.x.h*np.array([0,.5,1])
    r = o.y.edges[:-1,None]+o.y.h*np.array([0,.5,1])
    q = o.chart.at(s[None,:,None,:],r[:,None,:,None])
    f = np.exp(-((q.x/ell)**2/12+(q.y/ell)**2/3))
    transform = np.array([[1.,0.,0.],[-.5,2.,-.5],[0.,0.,1.]])
    return (transform@f@transform.T).ravel()


def cartesian_profile(o,x,order):
    """Fixed x vertical line, clipped at all vertical and horizontal DG faces."""
    chart = o.chart
    cuts = [-H,H]
    for s in o.x.edges:
        Y,p,_ = guide(s,chart.alpha)
        if p and -H < Y+(s-x)/p < H:
            cuts.append(Y+(s-x)/p)
    for r in o.y.edges[1:-1]:
        xi = brentq(lambda s: chart.at(s,r).x-x,-6*ell,6*ell,xtol=1.e-16)
        cuts.append(chart.at(xi,r).y)
    cuts.sort()
    for l,r in zip(cuts,cuts[1:]):
        if r-l < 1.e-14:
            continue
        y = np.linspace(l,r,order+1)
        # Vector Newton, safeguarded by the global monotonicity bound.
        xi = np.full_like(y,x)
        for _ in range(7):
            Y,p,dd = guide(xi,chart.alpha)
            xi -= (xi-p*(y-Y)-x)/(1+p*p-dd*(y-Y))
        rho = chart.ordinate(xi,y)
        m = chart.at(xi,rho)
        assert abs(m.x-x).max()<1.e-13 and abs(m.y-y).max()<1.e-13
        i = np.searchsorted(o.y.edges,rho[order//2])-1
        indices = [np.searchsorted(o.x.edges,xi[order//2])-1]
        if chart.alpha==0 and min(abs(o.x.edges-x))<1.e-14:
            j = np.argmin(abs(o.x.edges-x))
            indices = [j-1,j]
        for j in indices:
            yield y,i,j,values((rho-o.y.edges[i])/o.y.h),values((xi-o.x.edges[j])/o.x.h)


def profile(o,d,x,order):
    """Contour of the interval containing the local peak, with both DG traces."""
    field = np.asarray(d,float).reshape(o.shape)
    records = list(cartesian_profile(o,x,order))
    def trace(record):
        y,i,j,a,b = record
        return y,np.sum(a*(field[i,j]@b),axis=0)
    traces = [trace(row) for row in records]
    if o.chart.alpha==0 and min(abs(o.x.edges-x))<1.e-14:
        traces = [(l[0],np.minimum(l[1],r[1])) for l,r in zip(traces[::2],traces[1::2])]
    y,f = [np.concatenate(v) for v in zip(*traces)]
    i = int(f.argmax())
    rows = dict(peak=f[i],ridge_mm=y[i]*1000,low="",high="",center_mm="",width_mm="",components=0)
    inside = f>=.020
    if inside.any():
        # Crossing by interpolation on the sampled segment. Equal y is a jump.
        rows["components"] = int(np.sum(inside[1:] & ~inside[:-1]))
        def crossing(k,j):
            return 1000*(y[k]+(.02-f[k])/(f[j]-f[k])*(y[j]-y[k]))
        a,b = np.flatnonzero(~inside[:i])[-1],i+np.flatnonzero(~inside[i:])[0]
        low,high = crossing(a,a+1),crossing(b,b-1)
        rows.update(low=low,high=high,center_mm=(low+high)/2,width_mm=high-low)
    return rows
