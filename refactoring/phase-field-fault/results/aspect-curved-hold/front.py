"""Connected phase on the curved guide and on the transverse centreline, in metres."""
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
from numpy.polynomial import Polynomial
from numpy.polynomial.polynomial import polyval, polyroots, polyder
from scipy.optimize import brentq

ell = .0625
entrance = 1.5*ell
outside = 4*ell
levels = (.010,.0125,.015,.0175,.020)


def arclength(distance):
    """Physical distance from the centre along either side of the trace."""
    x = np.asarray(distance)
    assert np.all(x>=0)
    length = outside-entrance
    upper = np.clip((x-entrance)/length,0.,1.)
    t = upper[...,None]*nodes
    slope = 16*.08*t**2*(1-t)**2
    return x+length*upper*((np.hypot(1.,slope)-1)@weights)


q,w = np.polynomial.legendre.leggauss(32)
nodes,weights = (q+1)/2,w/2


def basis(t):
    return [(1-t)**2,2*t*(1-t),t**2]


def restriction(u,v):
    """Tensor Bernstein basis restricted to a quintic curve. Degree at most 12."""
    return np.array([np.pad(p.coef,(0,13-len(p.coef)))
                     for y in basis(v) for x in basis(u) for p in [x*y]])


@lru_cache(None)
def panels(nx,ny,transverse):
    # Rotate the opposite side by pi when evaluating the field. Only this
    # geometric list is shared. The solved fields need not be symmetric.
    h = .75/nx
    assert h==.5/ny and 16*.08*(outside-entrance)/30<h
    cx,cy = nx//2,ny//2
    p = Polynomial([0.,1.])
    zero,one = Polynomial([0.]),Polynomial([1.])
    if transverse:
        return [(j*h,(j+1)*h,[(cy+j,cx,restriction(zero,p)),
                              (cy+j,cx-1,restriction(one,p))]) for j in range(cy)]
    edges = sorted(set([h*j for j in range(cx+1)]+[entrance,outside]))
    intervals = []
    for left,right in zip(edges,edges[1:]):
        j = int(((left+right)/2)/h)
        x = left+(right-left)*p
        u = x/h-j
        if right<=entrance:
            pieces = [(cy,cx+j,restriction(u,zero)),(cy-1,cx+j,restriction(u,one))]
        else:
            # On these two grids the entire rising branch lies inside
            # the first cell row. At a mesh-aligned join, also require
            # the isolated trace of the opposite row in the new cell.
            if left==entrance and j*h==left:
                intervals.append((left,left,[(cy-1,cx+j,restriction(zero,one))]))
            t = (x-entrance)/(outside-entrance) if left<outside else one
            y = 16*.08*(outside-entrance)*t**3*(1/3-t/2+t**2/5)
            pieces = [(cy,cx+j,restriction(u,y/h))]
        intervals.append((left,right,pieces))
    return intervals


def first_below(coeff,level):
    """Examine every monotone piece, including dips with two positive endpoints."""
    if coeff[0]<level:
        return 0.
    roots = polyroots(polyder(coeff))
    critical = sorted(r.real for r in roots if abs(r.imag)<1.e-10 and 0<r.real<1)
    def residual(t):
        return polyval(t,coeff)-level
    previous = 0.
    for end in [*critical,1.]:
        if residual(end)<0:
            return brentq(residual,previous,end,xtol=5.e-15)
        previous = end
    return None


def extent(field,side,transverse=False):
    """First loss from the centre on either DG trace, with no reconnection across a gap."""
    ny,nx = field.shape[:2]
    block = field if side==1 else field[::-1,::-1,::-1,::-1]
    answer = np.full(len(levels),.25 if transverse else .375)
    for left,right,pieces in panels(nx,ny,transverse):
        if max(answer)<=left:
            break
        for i,j,transform in pieces:
            local = block[i,j].ravel()
            floor = min(local)
            if floor>=max(levels):
                continue
            coeff = local@transform
            for k,level in enumerate(levels):
                if answer[k]<=left or level<=floor:
                    continue
                root = first_below(coeff,level)
                if root is not None:
                    answer[k] = min(answer[k],left+(right-left)*root)
    assert np.all(np.diff(answer)<=1.e-13)
    return answer


def front(d,nx,side):
    field = np.asarray(d,dtype=float).reshape(-1,nx,3,3)
    x = extent(field,side)
    return x,arclength(x),extent(field,side,True)


def check(o,d):
    """Compare polynomial roots to the earlier independent Bernstein-hull subdivision."""
    from chart import Chart
    from sections19 import connected,panels as pieces
    from observe import front as transverse
    domain = SimpleNamespace(x=o.x,y=o.y,nx=o.nx,ny=o.ny,shape=o.shape,chart=Chart(.08))
    error = 0.
    for side in (-1,1):
        x,s,r = front(d,o.nx,side)
        grid = list(pieces(domain,side))
        field = np.asarray(d,float).reshape(o.shape)
        if side<0:
            field = field[::-1,::-1,::-1,::-1]
        cy,cx = o.ny//2,o.nx//2
        for k,level in enumerate(levels):
            along = ell*connected(domain,d,side,level,grid)
            across = min(transverse(field[cy:,cx,:,0],level,o.y.h),
                         transverse(field[cy:,cx-1,:,2],level,o.y.h))
            error = max(error,abs(x[k]-along),abs(r[k]-across),abs(s[k]-domain.chart.arc(x[k])))
    assert error<2.e-12,error
    return error


@lru_cache(None)
def marker_stencil(nx,position):
    """All incident DG traces at a comparison point, including joins and vertices."""
    ny = 2*nx//3
    x = ell*position
    t = np.clip((x-entrance)/(outside-entrance),0.,1.)
    y = 16*.08*(outside-entrance)*t**3*(1/3-t/2+t**2/5)
    # Exact quarter multiples of ell. A coordinate on a grid line has
    # both its upper and lower trace, even if only one touches the curve.
    u,v = nx//2+position*(nx/12),ny//2+y*(nx/.75)
    values = []
    for j in range(int(np.ceil(v))-1,int(v)+1):
        for i in range(int(np.ceil(u))-1,int(u)+1):
            weights = np.outer(basis(v-j),basis(u-i))
            values.append((j,i,weights))
    return values


def marker_phase(d,nx,side,position):
    field = np.asarray(d,dtype=float).reshape(-1,nx,3,3)
    if side<0:
        field = field[::-1,::-1,::-1,::-1]
    return min(np.sum(field[j,i]*weights) for j,i,weights in marker_stencil(nx,position))
