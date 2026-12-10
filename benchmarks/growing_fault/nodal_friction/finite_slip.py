"""Independent material-frame reference for the resolved translating spline load."""
import json
from itertools import product
import numpy as np
from numpy.polynomial import Polynomial
from numpy.polynomial.legendre import leggauss, legvander, leg2poly

from run import B, ETA, G, H, KNOT, M, START, shape

CENTERS = np.array([[.78125, .359375], [1.0625, .640625]])
SPACING = np.array([1/16, 1/32])
BREAKS = np.array([-1.5, -.5, .5, 1.5])
CELL = 1/32


def spline(z):
    z = np.abs(z)
    return np.where(z <= .5, 1-4*z*z/3, (2/3)*np.maximum(0., 1.5-z)**2)


def lobes(x, y):
    return [spline((x-cx)/SPACING[0])*spline((y-cy)/SPACING[1]) for cx, cy in CENTERS]


def fields(x, y):
    left, right = lobes(x, y)
    return .04*(left+right), 4*(left-.65*right)


def moments(order):
    z, w = leggauss(order)
    result = np.zeros(4)
    diagonals = sum(START)+np.sqrt(2)*KNOT
    for cx, cy in CENTERS:
        xs = cx+SPACING[0]*BREAKS
        ys = cy+SPACING[1]*BREAKS
        cuts = sorted({*xs, *[k-y for k in diagonals for y in ys if xs[0]<k-y<xs[-1]]})
        for l, r in zip(cuts, cuts[1:]):
            for x, wx in zip((l+r+(r-l)*z)/2, w*(r-l)/2):
                cuts_y = sorted({*ys, *[k-x for k in diagonals if ys[0]<k-x<ys[-1]]})
                for b, t in zip(cuts_y, cuts_y[1:]):
                    y = (t+b+(t-b)*z)/2
                    _, rate = fields(x, y)
                    result += wx*(w*(t-b)/2*rate) @ shape((x+y-sum(START))/np.sqrt(2))
    return result, np.linalg.solve(M, result)


def axis_error(center, spacing):
    """Cell L2 moments and all extrema of the piecewise quadratic error."""
    nodes, weights = leggauss(6)
    breaks = center+spacing*BREAKS
    worst = 0.
    for i in range(int(np.floor(breaks[0]/CELL)), int(np.ceil(breaks[-1]/CELL))):
        left = i*CELL
        cuts = sorted({left, left+CELL, *[v for v in breaks if left<v<left+CELL]})
        modes = np.zeros(3)
        for lo, hi in zip(cuts, cuts[1:]):
            x = (lo+hi+(hi-lo)*nodes)/2
            modes += (legvander(2*(x-left)/CELL-1, 2).T @ (weights*spline((x-center)/spacing))
                      )*(hi-lo)/(2*CELL)*[1, 3, 5]
        for lo, hi in zip(cuts, cuts[1:]):
            x = Polynomial([.5*(lo+hi), .5*(hi-lo)])
            z = (x-center)/spacing
            exact = 1-4*z*z/3 if abs(z(0))<=.5 else (2/3)*(1.5-np.sign(z(0))*z)**2
            if abs(z(0))>=1.5:
                exact = Polynomial([0.])
            diff = exact-Polynomial(leg2poly(modes))(2*(x-left)/CELL-1)
            roots = [r.real for r in diff.deriv().roots() if abs(r.imag)<1e-12 and abs(r.real)<1]
            worst = max(worst, max(abs(diff(np.array([-1., *roots, 1.])))))
    return worst


def bubble_gradient(x, y, x0, y0, dx=CELL, dy=CELL):
    u, v = (x-x0)/dx, (y-y0)/dy
    return 16*(1-2*u)*v*(1-v)/dx


def bubble(shift, dimensions=(CELL, CELL)):
    x0, y0 = np.floor((START+KNOT[1]/np.sqrt(2)+[shift, 0])/dimensions)*dimensions
    cuts = []
    for axis, origin in enumerate([x0, y0]):
        breaks = (CENTERS[:, axis, None]+(shift if axis==0 else 0)+SPACING[axis]*BREAKS).ravel()
        end = origin+dimensions[axis]
        cuts.append(sorted({origin, end, *[v for v in breaks if origin<v<end]}))
    z, w = leggauss(8)
    total = 0.
    for (l,r),(b,t) in product(zip(cuts[0],cuts[0][1:]),zip(cuts[1],cuts[1][1:])):
        x,y = np.meshgrid((l+r+(r-l)*z)/2, (b+t+(t-b)*z)/2)
        total += (r-l)*(t-b)/4*np.sum(np.outer(w,w)*fields(x-shift,y)[1]*bubble_gradient(x,y,x0,y0,*dimensions))
    return G*B*H*total


def preflight():
    low, v8 = moments(8)
    high, v = moments(12)
    work = 2*H*ETA*(v@M@v)
    assert max(abs(low-high))<1e-12 and abs(work-2*H*ETA*(v8@M@v8))<1e-11
    np.testing.assert_allclose(high,[.000064563940972,.0122170610461,-.00346229241456,-.00395822146138],rtol=0,atol=6e-14)
    np.testing.assert_allclose(v,[-.0454840760943,.0929050704178,-.0350196297415,-.0220723997430],rtol=0,atol=6e-14)
    assert abs(work-.4022117791083)<1e-12
    extremes = []
    for center in CENTERS:
        corners = center+np.array(list(product([-1.5,1.5], repeat=2)))*SPACING-START
        s, n = corners.sum(axis=1)/np.sqrt(2), np.diff(corners,axis=1).ravel()/np.sqrt(2)
        assert min(s)>0 and max(s)<.8 and max(abs(n))<.105
        extremes.append([min(s),max(s),min(n),max(n)])
    bounds = []
    for shift in [0., .03, .06]:
        errors = []
        for (cx,cy),weight in zip(CENTERS,[1.,.65]):
            ex, ey = axis_error(cx+shift,SPACING[0]), axis_error(cy,SPACING[1])
            assert ey<1e-13
            errors.append(G*H*4*weight*(ex+(1+ex)*ey))
        bounds.append(max(errors))  # cell supports of the two projections are disjoint
    assert np.all(np.array(bounds)<[1e-8,15,51])
    g,_ = leggauss(6)
    x,y = np.meshgrid(((np.arange(64)[:,None]+(1+g)/2)*CELL).ravel(),
                      ((np.arange(32)[:,None]+(1+g)/2)*CELL).ravel())
    separation = G*H*np.max(abs(fields(x-.03,y)[1]-fields(x-.06,y)[1]))
    assert separation>8000
    rows = [bubble(shift) for shift in [0.,.03]]
    np.testing.assert_allclose(rows,[-18.51759,-17.03619],atol=.00001,rtol=0.)
    return dict(integrals_m2_s=high.tolist(),speeds_m_s=v.tolist(),mass_m=M.tolist(),work_J_m=work,
                order_8_12_moment_difference_m2_s=max(abs(low-high)),order_8_12_work_difference_J_m=abs(work-2*H*ETA*(v8@M@v8)),
                support_smin_smax_nmin_nmax_m=extremes,projection_bounds_Pa=bounds,
                half_vs_full_native_Pa=separation,bubble_terms_Pa_m=rows)


if __name__=='__main__':
    print(json.dumps(preflight(),indent=2))
