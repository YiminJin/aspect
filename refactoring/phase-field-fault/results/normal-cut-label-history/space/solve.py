"""Spatial study at fixed FE and material resolution in the adaptive time limit.

Run at the checkout root. Use the author's BDF model when available or the
in-tree time study with a passive work integral. Both use the same observers.
"""
import os
from pathlib import Path
import resource
import sys
import time
from types import SimpleNamespace

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

here = Path(__file__).resolve()
supplied = (here.parents[3]/"stage12b_time_check.py").is_file() and os.getenv("SPACE_USE_SECTION") != "1"
if supplied:
    sys.path.insert(0, str(here.parents[3]))
    import stage12b_time_check as review
    from stage12b_time_check import c, ind, r, rate_law
else:
    sys.path.insert(0, str(here.parents[1]/"time"))
    import section_work
    from section import Model, c, independent as ind, r, inverse as rate_law


def state(model,own,y):
    n=model.L
    nl=len(model.sx)
    f=y[:n].T
    theta=np.exp(y[n:n+nl].T)
    # The supplied solver evolves a correction to the polynomial. The
    # in-tree ODE evolves the full station reaction when history is carried.
    if own and not supplied:
        station=y[n+nl:-1].T
    else:
        station=f@model.I.T
        if own:
            station+=y[n+nl:-1].T
    cuts=rate_law(f,theta@model.P.T)[0]
    labels=rate_law(station,theta)[0]
    return f,station,theta,cuts,labels


def series(model,own,segments):
    """Sample peaks at BDF knots and a common grid. Check line travel by
    Gauss integration over the adaptive substeps, split at every snapshot.
    """
    n=model.L
    nl=len(model.sx)
    visible=model.P.max(axis=0)>0
    peak=np.zeros(3)
    snapshots=[]
    signed=np.zeros(n)
    absolute=np.zeros(n)
    vs=np.zeros(nl)
    va=np.zeros(nl)
    external=0.
    energy_error=cut_error=station_error=coarse_error=0.
    coarse=np.zeros(nl)
    for segment,slope in zip(segments,(8.,-8.)):
        bounds=np.linspace(segment.t[0],segment.t[-1],129)
        for a,b in zip(bounds[:-1],bounds[1:]):
            knots=segment.t[(segment.t>a)&(segment.t<b)]
            times=np.unique(np.r_[knots,np.linspace(a,b,41)[1:]])
            y=segment.sol(times)
            f,station,theta,cuts,labels=state(model,own,y)
            peak=np.maximum(peak,[abs(cuts).max(),abs(labels).max(),abs(labels[:,visible]).max()])
            slip=8*min(b,.5-b)*model.load-model.S@f[-1]
            work=y[-1,-1]
            inventory=model.I@slip-c*(station[-1]-model.I@f[-1])

            # U = L lambda - S f gives f^T D dU = f^T D L d(lambda)
            # - d(f^T D S f/2). Only cut work is counted in this identity.
            intervals=np.r_[a,knots,b]
            lengths=np.diff(intervals)
            for q in (2,4):
                x,w=r.gauss(q)
                grid=(intervals[:-1,None]+x*lengths[:,None]).ravel()
                weights=(lengths[:,None]*w).ravel()
                force,_,_,v,vl=state(model,own,segment.sol(grid))
                if q==2:
                    coarse+=weights@vl
                    continue
                signed+=weights@v
                absolute+=weights@abs(v)
                vs+=weights@vl
                va+=weights@abs(vl)
                external+=slope*((weights@force)@(model.ds*model.load))
            energy=.5*((model.ds*f[-1])@(model.S@f[-1]))
            energy_error=max(energy_error,abs(work-external+energy))
            cut_error=max(cut_error,abs(signed-slip).max())
            station_error=max(station_error,abs(vs-inventory).max())
            coarse_error=max(coarse_error,abs(coarse-vs).max())
            snapshots.append((b,f[-1].copy(),slip,absolute.copy(),theta[-1].copy(),
                              station[-1].copy(),vs.copy(),va.copy(),inventory,work))
    result=dict(zip(("t","f","u","abs_u","age","fl","signed","travel","inventory","work"),
                    map(np.array,zip(*snapshots))))
    # MPa, micrometres, seconds and J/m. Speeds below in mm/s.
    result.update(peak=peak/1000,energy_error=energy_error,cut_error=cut_error,
                  station_error=station_error,coarse_error=coarse_error,s=model.s,ds=model.ds,sx=model.sx)
    return result


def run(directory,n,q,labels,own,tolerance):
    key=f"{'own' if own else 'cut'}-{n}-{q}-{labels}-{tolerance:g}"
    output=directory/(key+".npz")
    if output.exists():
        print("Using",output,flush=True)
        return
    print("Starting",key,flush=True)
    t0=time.process_time()
    if supplied:
        model=review.Model(55,n,q,labels//64)
        build=time.process_time()-t0
        _,segments=review.continuous(model,own,tolerance)
    else:
        section=Model(55,own,n,q,labels//64)
        build=time.process_time()-t0
        segments=section_work.continuous(section,tolerance)
        # Match the supplied model's names for the observation code only.
        model=SimpleNamespace(L=section.size,s=section.x,sx=section.labels,I=section.J,
                              load=section.L,S=section.S,P=section.P,ds=section.ds)
    solve=time.process_time()-t0-build
    result=series(model,own,segments)
    post=time.process_time()-t0-build-solve
    np.savez(output,**result,n=n,q=q,labels=labels,own=own,tolerance=tolerance,
             build=build,solve=solve,post=post,knots=sum(len(s.t)-1 for s in segments),
             peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    print(key,"peak",result["peak"],"W",result["work"][-1],
          "CPU",build,solve,post,flush=True)


if __name__=="__main__":
    print("Using", "stage12b_time_check.py" if supplied else "time/section.py")
    directory=Path(sys.argv[1]).resolve()
    directory.mkdir(exist_ok=True)
    for case in sys.argv[2:]:
        rule,n,q,labels,tol=case.split("-",4)
        run(directory,int(n),int(q),int(labels),rule=="own",float(tol))
