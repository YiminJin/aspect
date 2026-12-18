"""Independently challenge gaps, clipping, physical moments and signed heights."""
from pathlib import Path
import sys
import numpy as np

from chart import ell, save
from propagate import case
from sections19 import panels, connected, curve
from windows19 import Window, profile, even_field


def check(name):
    o = case(name).plane()
    # An isolated interior gap [1/4,3/4] of a quadratic on one element.
    field = np.full(o.shape,.03125)
    j = o.nx//2+6
    field[:,j] = [.03125,.00125,.03125]
    right = list(panels(o,1))
    s = connected(o,field,1,.02,right)
    assert abs(s-(o.x.edges[j]+o.x.h/4)/ell)<2.e-11
    # Restore that element and create a discontinuity. Test the opposite
    # trace too when the line lies on the face.
    field[:,j] = .03125
    rho = curve(o,o.x.edges[j]+o.x.h/2)
    i = np.searchsorted(o.y.edges,rho)-1
    field[i,j] = 0.
    jump = connected(o,field,1,.02,right)
    assert abs(jump-o.x.edges[j]/ell)<2.e-11,(name,jump)
    # Exact interpolation of a quadratic in y when beta = 0. At nonzero
    # beta use a mesh-independent linear-in-y field and bound Q2 interpolation
    # errors of the nonpolynomial coefficients with a manufactured even field.
    a = o.x.edges[:-1,None]+o.x.h*np.array([0,.5,1])
    b = o.y.edges[:-1,None]+o.y.h*np.array([0,.5,1])
    metric = o.chart.at(a[None,:,None,:],b[:,None,:,None])
    transform = np.array([[1.,0.,0.],[-.5,2.,-.5],[0.,0.,1.]])
    def project(v):
        return (transform@v@transform.T).ravel()
    linear = project(1+metric.y/(4*ell))
    even = even_field(o)
    row = dict(name=name,gap=s,jump=jump)
    for n in (6,12):
        w = Window(o,1,n)
        area,center = w.measure(linear)
        mass,bias = w.measure(even)
        exact_area = w.area.sum()+w.moment.sum()/(4*ell)
        exact_center = (w.moment.sum()+w.second/(4*ell))/exact_area
        row.update({f"interpolated_y_{n}":abs(center-.75*ell),
                    f"interpolated_mass_{n}":abs(area-3*ell**2),
                    f"linear_{n}":abs(exact_center-.75*ell),f"area_{n}":abs(exact_area-3*ell**2),
                    f"even_mm_{n}":1000*bias})
    assert row["linear_12"]<1.e-12 and row["area_12"]<1.e-13,row
    # Known right-side contour midpoint at 1 mm and half-width 25 mm.
    d = project(.03-.01*((metric.y-.001)/.025)**2)
    for n in (32,96):
        r = profile(o,d,2.25*ell,n)
        row["profile_mm_"+str(n)] = abs(r["center_mm"]-1.)
        row["width_mm_"+str(n)] = abs(r["width_mm"]-50.)
        assert r["components"]==1
    assert row["profile_mm_96"] < .005,row
    return row


if __name__=="__main__":
    rows = [check(f"3_{sign}_{beta}") for sign in "fpm" for beta in (0,1,-1)]
    save(Path(sys.argv[1])/"observation.csv",rows)
