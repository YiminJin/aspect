"""Normal .020 intervals, both traces and like-for-like localization diagnostics."""
from pathlib import Path
import sys

import numpy as np

from archive import History, archived, save
from chart import ell
from moments import limit, frame, interfaces, panels, limits, values
from drive import Points, markers, station
from decompose import tags


def traces(o,xi):
    return np.flatnonzero((o.x.edges[:-1]<=xi+1.e-14)&(o.x.edges[1:]>=xi-1.e-14))


def column(o,field,xi,j):
    b = values(np.clip((xi-o.x.edges[j])/o.x.h,0.,1.))
    return np.asarray(field.reshape(o.shape)[:,j],float)@b


def intervals(o,xi,c):
    """Find all positive-width .020 intervals. Keep the traces at jumps."""
    pieces = []
    for i in np.flatnonzero(c.max(axis=1)>=.020):
        a,b,d = c[i]
        roots = np.roots([a-2*b+d,2*(b-a),a-.020])
        cuts = [0.,*sorted(r.real for r in roots if r.imag==0 and 0<r.real<1),1.]
        for lo,hi in zip(cuts,cuts[1:]):
            if hi-lo<1.e-14 or values((lo+hi)/2)@c[i]<.020:
                continue
            z0,z1 = o.chart.at(xi,o.y.edges[i]+o.y.h*np.array([lo,hi])).z
            if pieces and abs(pieces[-1][1]-z0)<1.e-14:
                pieces[-1][1] = z1
            else:
                pieces.append([z0,z1])
    return pieces


def marker(o,state,prep,xi,j,order=12):
    c = column(o,state.d,xi,j)
    D = c-column(o,prep,xi,j)
    pieces = intervals(o,xi,c)
    # Separate ρ quadrature, including the actual dz derivative.
    t,w = np.polynomial.legendre.leggauss(order)
    a = (1+t)/2
    m = o.chart.at(xi,o.y.edges[:-1,None]+o.y.h*a)
    weight = m.g*m.yr*(w*o.y.h/2)*(D@values(a))
    mass = weight.sum()
    record = dict(cell=j,components=len(pieces),mass_mm=mass*1000,normal="",physical="",
                  rms_width="",low="",high="",center="",width="",fraction="",center_fraction="",
                  crossings="|".join(f"{a*1e3:.10g}/{b*1e3:.10g}" for a,b in pieces))
    if mass>0:
        mean = (weight*m.z).sum()/mass
        var = (weight*(m.z-mean)**2).sum()/mass
        weighted = (weight*m.z*m.J).sum()/(weight*m.J).sum()
        k = frame(o,xi)[3]
        assert abs(weighted-mean+k*var/(1-k*mean))<1.e-13
        record.update(normal=1000*mean,physical=1000*weighted,rms_width=2000*np.sqrt(var))
    if len(pieces)==1 and mass>0:
        a,b = pieces[0]
        record.update(low=1000*a,high=1000*b,center=500*(a+b),width=1000*(b-a),
                      fraction=mean/(b-a),center_fraction=(a+b)/(2*(b-a)))
    return record


def fixed_feet(h):
    o = h.o
    records = []
    for tag in tags:
        i,f,s = h.sample(tag)
        for side in (1,-1):
            for x in markers:
                xi = side*x*ell
                near = np.argmin(abs(o.x.x-xi))
                outward = station(o,side,x)
                feet = [("exact",xi),("nearest",o.x.x[near]),("outward",o.x.x[outward])]
                for label,foot in feet:
                    for j in traces(o,foot):
                        r = marker(o,s,h.prepared,foot,j)
                        coarse = marker(o,s,h.prepared,foot,j,6)
                        error = abs(r["normal"]-coarse["normal"]) if r["mass_mm"]>0 else ""
                        records.append(dict(name=h.name,side=side,tag=tag,x=x,where=label,
                                            xi=foot/ell,err=error,**r))
    return records


def integrate(q,row,w,n):
    return np.bincount(row,weights=np.asarray(q*w,float),minlength=n)


def averages(P,z,w,row,D,A,motion,net):
    """Return zeroth and first moments per foot, with identical masks per field."""
    n = P.o.ns
    for measure,metric in [("equal",1.),("area",P.m.J),("slip",1/P.m.J)]:
        for name,v in (("D",D),("A",abs(A)),("motion",motion),("net",net)):
            mass,normal,vertical = [integrate(v*t,row,w*metric,n) for t in (1.,z,P.m.y)]
            yield measure,name,mass,normal,vertical


def section_set(o,side,order,window):
    """Use native station weights. No invented friction states at nonnative feet."""
    xi = o.x.x
    if window:
        mask = (side*xi>1.5*ell)&(side*xi<3*ell)
        a,b = limits(o,xi[mask],side)
        labels = np.flatnonzero(mask)[b>a]
        low,high = a[b>a,None],b[b>a,None]
    else:
        labels = np.flatnonzero((side*xi>=1.8*ell)&(side*xi<=2.8*ell))
        low,high = -limit,limit
    edges = interfaces(o,xi[labels])
    row,z,w = panels(np.clip(edges,low,high),order)
    points = Points(o,labels[row],z)
    return points,z,w


def localization(h,order):
    o = h.o
    band,stations = [],[]
    for side in (1,-1):
        for window in (False,True):
            p,z,w = section_set(o,side,order,window)
            labels = p.label
            eligible = np.ones(o.ns,bool) if window else ((side*o.x.x>=2*ell)&(side*o.x.x<=2.5*ell))
            weights = o.ds*eligible
            for tag in tags:
                if tag=="u70":
                    continue
                i,_,end = h.sample(tag)
                old,mid = h.read(i-1)[1],h.read(i)[0]
                a,b,c = [p.evaluate(s)["A"] for s in (old,mid,end)]
                motion = abs(b-a)+abs(c-b)
                D = p.phase(end.d-h.prepared)
                d = p.phase(end.d)
                # Local storage vanishes in intact material at every stage.
                assert not np.any((d==0)&((c!=0)|(motion!=0)))
                key = dict(name=h.name,side=side,tag=tag,domain="B" if window else "section")
                check = integrate(c/p.m.J,labels,w,o.ns)
                slip_error = "" if window else np.max(abs(check[eligible]-end.slip[eligible]))
                for measure,field,mass,normal,height in averages(p,z,w,labels,D,c,motion,abs(c-a)):
                    total = weights@mass
                    assert total>0
                    band.append(dict(**key,measure=measure,field=field,mm2=total*1.e6,
                                     z_mm=1000*(weights@normal)/total,y_mm=1000*(weights@height)/total,
                                     slip_error=slip_error))
                    if window:
                        continue
                    for x in markers:
                        for which,j in (("outward",station(o,side,x)),
                                        ("nearest",np.argmin(abs(o.x.x-side*x*ell)))):
                            stations.append(dict(**key,measure=measure,field=field,x=x,where=which,
                                xi=o.x.x[j]/ell,mm=mass[j]*1.e3,
                                z_mm=1000*normal[j]/mass[j] if mass[j]>0 else "",
                                y_mm=1000*height[j]/mass[j] if mass[j]>0 else ""))
    return band,stations


def calculate(h):
    records = fixed_feet(h)
    coarse = localization(h,8)
    fine = localization(h,16)
    for a,b in zip(coarse,fine):
        for left,right in zip(a,b,strict=True):
            assert all(left[k]==right[k] for k in ("name","tag","side","domain","measure","field"))
            for k in ("z_mm","y_mm"):
                right["err_"+k] = abs(left[k]-right[k]) if right[k]!="" else ""
    return records,*fine


if __name__=="__main__":
    root = Path(sys.argv[1])
    for n in sys.argv[2:]:
        for name in archived if n=="archive" else [n]:
            for key,records in zip(("feet","band","station"),calculate(History(root,name))):
                save(root/"data"/(key+"-"+name+".csv"),records)
            print(name,flush=True)
