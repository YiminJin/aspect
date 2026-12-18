"""Challenge reflection, contour crossings, physical moments and DG limits."""
from pathlib import Path
import sys
import numpy as np

from archive import archived, case, jobs, save, History
from moments import frame,values,ell
from slices import intervals, column, traces, markers
from test_observation import check
from drive import Points, station, times, offsets, product


def manufactured(name):
    spec = case(name)
    o = spec.plane()
    # Project a strike-independent, symmetric polynomial in z through mapped
    # Q2 nodes. The .020 interval is exactly [-25,25] mm before projection.
    xi = o.x.edges[:-1,None]+o.x.h*np.array([0,.5,1])
    rho = o.y.edges[:-1,None]+o.y.h*np.array([0,.5,1])
    z = o.chart.at(xi[None,:,None,:],rho[:,None,:,None]).z
    transform = np.array([[1.,0.,0.],[-.5,2.,-.5],[0.,0.,1.]])
    d = transform@(.03-.01*(z/.025)**2)@transform.T
    maximum = spread = 0.
    for side in (-1,1):
        for x in markers:
            foot = side*x*ell
            centers = []
            for j in traces(o,foot):
                (a,b), = intervals(o,foot,column(o,d,foot,j))
                centers.append(500*(a+b))
            maximum = max(maximum,max(abs(c) for c in centers))
            spread = max(spread,np.ptp(centers))

    # Two intervals separated by a jump and a quadratic interior gap.
    c = np.zeros((o.ny,3))
    i = o.ny//2
    c[i] = [.03125,.00125,.03125]
    foot = 2.25*ell
    a,b = intervals(o,foot,c)
    expected = o.chart.at(foot,o.y.h*np.array([0,.25,.75,1])).z
    error = np.max(abs(np.r_[a,b]-expected))*1000
    assert error<1.e-10
    c[:] = 0.
    c[i] = c[i+2] = .03
    assert len(intervals(o,foot,c))==2
    assert not intervals(o,foot,c*0)

    # Compact even projection on the solver's mapped DG cells. Its exact
    # continuous normal centroid vanishes. Use ordinary quadrature in rho.
    data = transform@(.08*np.maximum(0.,1-(z/(1.5*ell))**2)**4)@transform.T
    u,w = np.polynomial.legendre.leggauss(12)
    za = (u+1)/2
    rho = o.y.edges[:-1,None]+za*o.y.h
    bias = []
    for side in (-1,1):
        total = moment = 0.
        for j,(a,b) in enumerate(zip(o.x.edges,o.x.edges[1:])):
            l,r = sorted([side*2*ell,side*2.5*ell])
            l,r = max(a,l),min(b,r)
            if r<=l:
                continue
            for s,weight in zip(l+za*(r-l),w*(r-l)/2):
                m = o.chart.at(s,rho)
                c = column(o,data,s,j)
                mass = (c@values(za))*m.g**2*m.yr*weight*w*o.y.h/2
                total += mass.sum()
                moment += (mass*m.z).sum()
        bias.append(1000*moment/total)
    return dict(**check(name),normal_center_mm=maximum,trace_mm=spread,root_mm=error,
                normal_mm=max(abs(np.array(bias))))


def challenge_faces(root,mesh):
    h = History(root,mesh+"_f_0_ref")
    o = h.o
    labels = np.array([station(o,side,x) for side in (-1,1) for x in markers])
    z = ell*np.tile(offsets[:3],len(labels))
    labels = np.repeat(labels,3)
    rows = []
    for us in times:
        _,_,s = h.sample("t"+str(us))
        for trace in (0,-1,1):
            l,u = [Points(o,labels,sign*z,trace=trace).evaluate(s) for sign in (-1,1)]
            values = product(s.f[labels],l,u)
            j = np.argmax(abs(values["delta"]))
            rows.append(dict(mesh=mesh,us=us,trace=trace,xi=o.x.x[labels[j]]/ell,z=z[j]/ell,
                             delta=values["delta"][j]))
    assert max(abs(r["delta"]) for r in rows if r["trace"]==0)>1.e-4
    assert max(abs(r["delta"]) for r in rows if r["trace"]!=0)<1.e-12
    return rows


if __name__=="__main__":
    root = Path(sys.argv[1])
    rows = challenge_faces(root,"4")+challenge_faces(root,"4s")
    save(root/"data/face.csv",rows)
    rows = []
    for name in archived[:9]+list(jobs.values()):
        result = manufactured(name)
        rows.append(result)
        print(name,result["normal_mm"],result["normal_center_mm"],flush=True)
    save(root/"data/manufactured.csv",rows)
