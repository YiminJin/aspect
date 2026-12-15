"""Independently reconstruct the Cartesian replay, including the coupled solve."""
from pathlib import Path
from math import fsum
import sys

import numpy as np
from scipy.optimize import brentq
from scipy.integrate import quad

from reference import Kf, strength, stress, check, rule, save, speed
from columns import age_trial, resistance, gauss


def state(field,x):
    # Analytic transverse moments in metres. A mobile pair occupies 0.4 m.
    active = (x>.75) if field=="edge" else np.ones_like(x,bool)
    varying = field in ("aged","solve","back","arrest")
    age = 1.+x if varying else np.ones_like(x)
    mobility = np.zeros_like(x)
    load = speed*np.maximum(x-.7389,0.)*active
    local = None
    if field=="constant":
        load[:] = speed
    if field=="arrest":
        load[:] = 0.
        local = np.full_like(x,speed)
    if field=="cross":
        load = speed*(x-.5)
    if field=="tiny":
        load = np.where(x>.7389,1.e-38,0.)
    if field in ("solve","back"):
        G = 80.e9/3
        H = 2*G*Kf/strength**2*.25*1.25/.75**2
        mobility[x>.7389] = .4*H/(1.+H)/G
        sign = 1 if field=="solve" else -1
        trial = sign*(55+3*x)*1.e6
        load = mobility*trial

    # Invert in traction with a different independent variable and bracket.
    V = load.copy()
    for i in np.flatnonzero(mobility):
        def residual(force):
            return force-resistance(load[i]-mobility[i]*force,age[i])[0]
        root = brentq(residual,-80.e6,80.e6,xtol=1.e-10)
        V[i] = load[i]-mobility[i]*root
    f,tangent = resistance(V,age)
    if np.any(mobility):
        local = mobility*(abs(trial-6.e6-f)+abs(trial+6.e6-f))/2
    if local is None:
        local = abs(V)
    derivative = tangent/(1+mobility*tangent)
    return V,f,derivative,load,mobility,local,active


def physical_work(field):
    def density(x):
        V,f,*_ = state(field,np.array([x]))
        return V[0]*f[0]
    return quad(density,0.,1.,points=[.5,.7389,.75],epsrel=5.e-13,epsabs=1.e-12)


def parse(folder, ranks):
    cases = {}
    for rank in range(ranks):
        for line in (folder/f"column-{rank}.txt").read_text().splitlines():
            tag,field,*data = line.split()
            cases.setdefault(field,{}).setdefault(tag,[]).append(list(map(float,data)))
    assert len(cases)==11
    return cases


def cancellation(data, cells, ranks, field, x, w):
    # Keep the disagreement with both the continuum and a correctly
    # rounded sum of the supplied weighted products. Do not renormalize.
    z = np.array(data["Z"])
    _,X,W,thickness,load,C,V,R,action,fd,_ = np.array(data["C"]).T
    sums = np.array([fsum(row[3:]) for row in z])
    best = resistance(sums)[0]
    check(X,x)
    check(W,w)
    check(V,load,0.,0.)
    check(R,resistance(load)[0])
    check(fd,action)
    work = np.array(data["W"])
    check(sum(work[:,1]),w@(R*V))
    check(sum(work[:,3]),work[0,4])
    check(work[:,4],w@(R*speed*(np.sin(7*x+4)-np.sin(7*x))/5))
    G = 80.e9/3
    H = 2*G*Kf/strength**2*.25*1.25/.75**2
    mobility = .4*H/(1.+H)/G
    coupled_v,coupled_f = z[:,1:3].T
    check(coupled_v+mobility*coupled_f,load,0.,1.e-12)
    check(coupled_f,resistance(coupled_v)[0],0.,1.e-12)
    # Independent small-signal solution. Cubic terms are negligible here.
    check(coupled_v,load/(1+mobility*resistance(0.)[1]),0.,1.e-12)
    _,mass,raw,growth,frozen = np.array(data["P"]).reshape(ranks,2,-1).sum(axis=0)[1]
    s = (x-.875)/.125
    shape = np.where((s>0)&(s<1),2*s*(1-s),0.)
    def row(f):
        return .2*Kf*(w@(shape*(1-((stress-f)/strength)**2)))
    check(raw,row(R))
    assert frozen==0
    return dict(field=field,cells=cells,ranks=ranks,net=min(load),net_max=max(load),
                sum_error=max(abs(load-sums)),min_f=min(R),max_f=max(R),
                force_error=max(abs(best-R)),failed=int(np.sum(abs(best-R)>1.e-10+1.e-9*abs(best))),
                row=raw,projected=growth,frozen=frozen,exact=row(0.),fsum=row(best),
                wrong=int(raw>=0.),paired=work[0,2],virtual=work[0,4],
                mobile_max=max(abs(coupled_f)),mobile_row=row(coupled_f))


def audit(folder, cells, ranks, failures):
    n = 2*cells//3
    x,w = gauss(np.linspace(0.,1.,n+1),8)
    # Analytic integral of the arbitrary virtual strain rate over 0.8 m.
    direction = speed*(np.sin(7*x+4)-np.sin(7*x))/5
    for field,data in parse(folder,ranks).items():
        if "Z" in data:
            failures.append(cancellation(data,cells,ranks,field,x,w))
            continue
        V,f,A,load,C,local,active = state(field,x)
        i,X,W,height,b,mobility,rate,force,action,fd,corrections = np.array(data["C"]).T
        check(i,np.arange(len(x)))
        check(X,x)
        check(W,w*active)
        check(sum(W),.25 if field=="edge" else 1.)
        check(height,.8*active)
        check(b,load,0.,1.e-11)
        check(mobility,C,0.,1.e-11)
        check(rate,V,0.,1.e-11)
        check(force,f)
        check(action,A*direction*active)
        check(fd,action)
        check(rate+mobility*force,b,0.,1.e-12)
        if field=="tiny":
            assert np.all(force[x>.7389]>0.)
            check(force[x>.7389],f[x>.7389],0.,1.e-12)
        work = np.array(data["W"])
        areas,bulk,line,bulk_var,line_var,variation = work.T
        if field!="edge":
            assert min(areas)>0.
        check(sum(areas),w@(.8*active))
        check(sum(bulk),line[0])
        check(sum(bulk_var),line_var[0])
        check(line,w@(V*f))
        check(line_var,w@(direction*f))
        check(sum(variation),w@local)

        phase = np.array(data["P"]).reshape(ranks,2,-1).sum(axis=0)
        report = {}
        for j,(a,thickness) in enumerate(((.25,.8),(.875,.2))):
            _,mass,raw,growth,fixed = phase[j]
            s = (x-a)/.125
            shape = np.where((s>0)&(s<1),2*s*(1-s),0.)
            expected = Kf*thickness*(w@(shape*(1.-((stress-f)/strength)**2)))
            check(mass,.125*thickness/3)
            check(raw,expected)
            assert fixed==0. and (growth<0.)==(raw<0.)
            label = "left" if j==0 else "fresh"
            report[label] = raw
            report[label+"_drive"] = 1.-raw/(mass*Kf)
            report[label+"_projected"] = growth
            report[label+"_fixed"] = fixed
            report[label+"_error"] = abs(raw-expected)

        travel = age_error = rate_error = None
        if "H" in data:
            k,s,age,v,trial = np.array(data["H"]).T
            t,_ = rule(8)
            labels = ((np.arange(4)[:,None]+t)/4).ravel()
            check(k,np.arange(32))
            check(s,labels)
            check(age,1.+labels)
            boundaries = np.cumsum(w)
            boundaries[7::8] = np.arange(1,n+1)/n
            idx = np.searchsorted(boundaries,s)
            check(v,V[idx],0.,1.e-11)
            check(trial,age_trial(age,v))
            physical = state(field,labels)[0]
            travel = .25*max(abs(v))
            rate_error = max(abs(v-physical))
            age_error = max(abs(trial-age_trial(age,physical)))
        nonzero = action!=0.
        physical,uncertainty = physical_work(field)
        yield dict(cells=cells,segments=cells//6+1,ranks=ranks,field=field,
                   columns=len(x),min_owned=min(areas),min_R=min(force),max_R=max(force),
                   rate_error=max(abs(rate-V)),force_error=max(abs(force-f)),
                   balance=max(abs(rate+mobility*force-b)),corrections=sum(corrections),
                   max_corrections=max(corrections),power=line[0],physical=physical,
                   integration=line[0]-physical,uncertainty=uncertainty,work_error=abs(sum(bulk)-line[0]),
                   virtual=line_var[0],virtual_error=abs(sum(bulk_var)-line_var[0]),
                   absolute_rate=sum(variation),fd=max(abs(fd[nonzero]/action[nonzero]-1)),
                   travel=travel,station_error=rate_error,age_error=age_error,**report)


if __name__=="__main__":
    root,out = map(Path,sys.argv[1:3])
    result,failures = [],[]
    for n in (12,24,48):
        serial = {}
        for ranks in (1,2):
            for row in audit(root/f"columns-{n}-{ranks}/output",n,ranks,failures):
                name = row["field"]
                if ranks==1:
                    serial[name] = row
                else:
                    for k in ("power","left","fresh","virtual","min_R","max_R","travel"):
                        if row[k] is None:
                            assert k=="travel" and serial[name][k] is None
                        else:
                            check(row[k],serial[name][k])
                result.append(row)
    assert len(result)==54 and len(failures)==12
    save(out,"operators",result)
    save(out,"cancellation",failures)
