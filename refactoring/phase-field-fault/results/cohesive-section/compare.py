"""Postprocess completed paths only. No continuum data enter the FE solves."""
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import brentq

from equilibrium import check, save, tangent_check
from paths import marks, read

meshes = [f"base-{n}" for n in (64,128,256,512,1024,2048,2049,4096)]
tests = ["coarse","fine","quad","other","wide","thin","wrong"]
primary = "base-2048"


@lru_cache(None)
def quadrature(order):
    return leggauss(order)


def integral(D,order,angle=np.pi/2):
    """From peak to angle, substituting d=D cos²(theta) in the first integral."""
    xi,w = quadrature(order)
    d = D*np.cos(angle*(1+xi)/2)**2
    dx = angle*w*np.sqrt(1+D)*(1-d)/np.sqrt(3-D-(1+D)*d)
    r = (1-D)/np.sqrt(1+D)
    h = d*(1+d)/(1-d)**2
    P = d-r*r*h
    return np.array([dx.sum(),2*dx@d,1.5*r*(dx@h),.75*dx@(d+P),1.5*dx@P])


def reference(u,order):
    D = brentq(lambda d: integral(d,order)[2]-u,0.,.995,xtol=1.e-14)
    B,moment,slip,surface,J = integral(D,order)
    r = (1-D)/np.sqrt(1+D)
    angle = brentq(lambda a: integral(D,order,a)[2]-u/2,0.,np.pi/2,xtol=1.e-14)
    x50 = integral(D,order,angle)[0]
    check(slip,u)
    check(surface+r*u/2,J+r*u)
    return dict(D=D,r=r,x50=x50,surface=surface,spring=r*u/2,total=J+r*u,
                work=J+r*u,moment=moment,support=B)


def table(folder,name):
    return np.genfromtxt(folder/(name+".csv"),delimiter=",",names=True,dtype=None,encoding="utf8")


def comparisons(folder):
    names = meshes+[key+"-2048" for key in tests]
    curves = {name:table(folder,name) for name in names}
    scalar,changes,errors,summary = [],[],[],[]
    for name,data in curves.items():
        summary.append(dict(name=name,steps=len(data),corrections=sum(data["iterations"]),
                            max_corrections=max(data["iterations"]),projection=max(data["kkt"]),
                            free=max(data["free_error"]),minimum=min(data["reaction"]),
                            center=max(abs(data["center_row"])),offset=max(abs(data["x_peak"])),
                            work=sum(data["obstacle"]),absolute=sum(data["abs_work"]),
                            closure=max(abs(data["work"]-data["total"])),
                            slip=max(abs(data["slip_check"]))))
    for u in marks:
        ref = reference(u,192)
        coarse = reference(u,96)
        records = {name:data[np.searchsorted(data["u"],u)] for name,data in curves.items()}
        for name,row in records.items():
            assert row["u"]==u
            scalar.append(dict(name=name,**{key:row[key] for key in row.dtype.names}))
        for key,value in ref.items():
            measured = records[primary][key]
            def shift(name):
                return abs(records[name][key]-measured)
            terms = dict(coarser=shift("base-1024"),finer=shift("base-4096"),
                         offset=shift("base-2049"),quadrature=shift("quad-2048"),
                         larger_step=shift("coarse-2048"),smaller_step=shift("fine-2048"),
                         guess=shift("other-2048"),reference=abs(coarse[key]-value))
            estimate = sum(terms.values())+1.e-12
            changes.append(dict(u=u,quantity=key,**terms))
            errors.append(dict(u=u,quantity=key,FE=measured,continuum=value,
                               error=measured-value,estimate=estimate,
                               relative=abs(measured-value)/value,relative_estimate=estimate/value))
            if key in ("r","work","total","x50"):
                limit = .05*value if key=="x50" else .01
                assert max(abs(measured-value),estimate)<limit,(u,key)
            for width in ("wide","thin"):
                check(records[width+"-2048"][key],measured)
        wrong = records["wrong-2048"]
        check(wrong["r"],(1-wrong["D"])/np.sqrt(2*(1+wrong["D"])),1.e-5,0.)
    assert abs(curves["wrong-2048"][1]["r"]-curves[primary][1]["r"])>.1
    save(folder,"selected",scalar)
    save(folder,"changes",changes)
    save(folder,"errors",errors)
    save(folder,"summary",summary)


def profiles(folder):
    data = table(folder,primary+"-points")
    rows = []
    for u in marks:
        D = reference(u,192)["D"]
        B = integral(D,192)[0]
        for row in data[data["u"]==u]:
            x = row["x"]
            if x>=B:
                d = 0.
            else:
                angle = brentq(lambda a: integral(D,192,a)[0]-x,0.,np.pi/2)
                d = D*np.cos(angle)**2
            a = .024*(1-D)/np.sqrt(1+D)*d*(1+d)/(1-d)**2
            rows.append(dict(u=u,x=x,d=row["d"],a=row["a"],phase_error=row["d"]-d,
                             shear_error=row["a"]-a))
    save(folder,"profile_errors",rows)


def matched_errors(folder):
    # Values printed by the supplied companion, used only after solving.
    targets = dict(u90=2.54692356,u95=2.86887735,x5090=.08178244,x5095=.04399864,
                   crossing=.07625149847101152,inner=.7517162782098206,
                   outer=-.42976248458917254,net=.321953793620648)
    results = {row["name"]:row for row in table(folder,"redistribution")}
    variants = ["base-1024","base-4096","base-2049","quad-2048",
                "coarse-2048","fine-2048","other-2048"]
    errors = []
    for key,value in targets.items():
        measured = results[primary][key]
        terms = {name:abs(results[name][key]-measured) for name in variants}
        estimate = sum(terms.values())+1.e-8
        errors.append(dict(quantity=key,FE=measured,companion=value,error=measured-value,
                           estimate=estimate,**terms))
        if key.startswith("x50"):
            assert max(abs(measured-value),estimate)<.05*value
    for name in variants+[primary]:
        row = results[name]
        assert row["inner"]>0. and row["outer"]<0. and row["net"]>0.
        check(row["defect"],0.)
    save(folder,"matched_errors",errors)


def directions(folder):
    s,u,fields = read(folder,"base-128")
    rows = []
    for load in (1.,2.55,2.87,3.2):
        i = np.searchsorted(u,load)
        rows.extend(tangent_check(s,fields[i],u[i]))
    save(folder,"loaded_actions",rows)
    for row in rows:
        if row["eps"]==1.e-5:
            assert row["error"]<1.e-10+1.e-9*row["norm"]<row["frozen_error"]


if __name__=="__main__":
    folder = Path(sys.argv[1])
    directions(folder)
    comparisons(folder)
    profiles(folder)
    matched_errors(folder)
