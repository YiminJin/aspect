"""Signed physical projection and AT1 availability on actual diagnostic cells."""
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
from history19c import History
from balance19c import recover
from calibrate import evaluate
from chart import ell, G, peak, magnitude, density, save
from sections19 import station
from drive import paired, product, offsets, Points
from fronts import times


def decompose(o,s,fields):
    """Assemble the surface terms separately and the drive using E and W."""
    d = s.d
    scale = 2*density*ell**2
    terms = dict(mass=o.mass,gradient=scale*sum(D.T@(o.w*(D@d)) for D in o.grad))
    for axis,(jump,flux,w,penalty) in zip(("xi","rho"),o.faces):
        terms[axis+"_flux"] = -scale*(jump.T@(w*(flux@d)))
        terms[axis+"_adjoint"] = -scale*(flux.T@(w*(jump@d)))
        terms[axis+"_penalty"] = scale*(jump.T@(w*(penalty*(jump@d))))
    phi = o.N@d
    W = magnitude*(1+3*phi)/(2*G*(1-phi)**3*(1+fields["H"])**2)
    E = G*fields["Z"].astype(np.longdouble)-s.f[o.station]*o.R
    terms["driving"] = -(o.N.T@(o.w*W*E**2))
    return terms


def compare(p,s,neutral,P):
    """Exact product differences at one physical point, current minus neutral."""
    v = evaluate(p,s,P)
    n = evaluate(p,neutral,0.)
    analytic = v["load_shear"]+v["load_diagonal"]
    elastic = G*(v["shear"]+v["normal"]-n["shear"]-n["normal"])-analytic
    state = (neutral.f[p.label]-s.f[p.label])*v["R"]
    weight = (v["E"]**2+n["E"]**2)*(v["W"]-n["W"])/(2*density)
    factor = (v["E"]+n["E"])*(v["W"]+n["W"])/(2*density)
    assert peak(weight+factor*(analytic+elastic+state)-v["drive"]+n["drive"])<1.e-12
    return v,dict(mode=analytic/1.e6,induced=elastic/1.e6,df=state/1.e6,
                  drive_mode=factor*analytic,drive_induced=factor*elastic,
                  drive_f=factor*state,drive_W=weight)


def diagnose(h,neutral):
    o = h.o
    out = defaultdict(list)
    feet = [(side,x,station(o,side,x)) for side in (-1,1) for x in (2.,2.25,2.4,2.5)]
    samples = {j:paired(o,j,12) for _,_,j in feet}
    local = np.isin(o.station,list(samples))
    check = Points(o,o.station[local],o.metric.z[local])
    for us in times:
        if us==28 or us>h.times[-1]+1.e-9:
            continue
        i,n = h.index(us),neutral.index(us)
        previous = h.end(i-1)
        for stage,s,ref in zip(("mid","end"),h.read(i),neutral.read(n)):
            fields = recover(h.solver,s)
            terms = decompose(o,s,fields)
            weak = sum(terms.values())
            row_error = peak((weak-fields["phase"])/o.tol)
            ratio = o.violation(s.d,previous.d,weak)
            P = h.spec.amplitude(s.time)
            direct = evaluate(check,s,P)
            err = max(peak(direct["A"]-fields["A"][local]),
                      peak(direct["shear"]+direct["normal"]-fields["Z"][local]))
            assert err<1.e-14 and row_error<.001 and ratio<1
            stamp = dict(name=h.tag,us=us,stage=stage,time_us=s.time*1.e6)
            moving = s.d>previous.d
            matched = abs(s.time-ref.time)<1.e-16
            out["weak"].append(dict(**stamp,ratio=ratio,error_tol=row_error,err_ZA=err,
                     moving=sum(moving),min_bound=min(weak[o.allowed & ~moving]/o.mass[o.allowed & ~moving]),
                     matched=int(matched)))
            for side,x,j in feet:
                z,w,pair = samples[j]
                values = [compare(p,s,ref,P) for p in pair]
                split = product(s.f[j],values[0][0],values[1][0])
                visible = dict(**stamp,side=side,x=x,xi=o.x.x[j]/ell,f_MPa=s.f[j]/1.e6)
                for suffix,p,(v,change) in zip(("lo","hi"),pair,values):
                    v = dict(d=v["d"],dd=p.phase(s.d-previous.d),
                             shear=G*v["shear"]/1.e6,diagonal=G*v["normal"]/1.e6,
                             return_MPa=s.f[j]*v["R"]/1.e6,A=v["A"],E=v["E"]/1.e6,
                             analytic_shear=v["load_shear"]/1.e6,analytic_diagonal=v["load_diagonal"]/1.e6,
                             **{k:t if matched else np.full_like(t,np.nan) for k,t in change.items()})
                    split.update({k+"_"+suffix:t for k,t in v.items()})
                    if us in (32,40,44):
                        for distance in (.25,.5):
                            index = offsets.index(distance)-2*len(offsets)
                            cell = 9*(p.i[index]*o.nx+p.j[index])
                            for r in range(cell,cell+9):
                                out["rows"].append(dict(**visible,half=suffix,distance=distance,row=r,
                                    d=s.d[r],increment=s.d[r]-previous.d[r],moving=int(moving[r]),
                                    reaction=weak[r],normalized=weak[r]/o.mass[r],tol=o.tol[r],
                                    **{k:v[r] for k,v in terms.items()}))
                take = z[:len(w)]<.5*ell
                def mean(t):
                    return (w[take]@t[:len(w)][take])/(.5*ell)
                for mode,action in (("half",mean),("point",lambda v:v[-2*len(offsets)])):
                    out["drive"].append(dict(**visible,mode=mode,**{k:action(v) for k,v in split.items()}))
            previous = s
    for k,rows in out.items():
        save(h.root/"data"/f"{k}-{h.tag}.csv",rows)
    print(h.tag,len(out["rows"]),flush=True)


if __name__=="__main__":
    root,name,dose = Path(sys.argv[1]),sys.argv[2],int(sys.argv[3])
    h = History(root,name,dose)
    diagnose(h,History(root,name,0) if dose else h)
