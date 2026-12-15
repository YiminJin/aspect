"""Verification requiring more than one evaluation, step, grid or process."""
from pathlib import Path
import re
import sys

import numpy as np

import reference as r
from audit import Trial, cell_data, gradients, peak, read, table


def cost(case):
    n,e,q,cut,fd = np.loadtxt(case/"case.txt",dtype=int)
    deck = (case/"band.prm").read_text()
    tolerance = float(deck.split("Nonlinear solver tolerance = ")[1].split()[0])
    ranks,elapsed,status = np.loadtxt(case/"cost")
    log = (case/"run.log").read_text(errors="replace")
    def extract(pattern):
        return list(map(float,re.findall(pattern,log)))
    iterations = extract(r"Midpoint iteration \d+, mechanics ([^,]+)")
    linear = extract(r"final condensed free residual ([^,]+)")
    if status==0:
        reason = "accepted"
    elif status==124:
        reason = "time limit"
    elif "Native friction work disagrees" in log:
        reason = "work"
    elif "ExcNonlinearSolverNoConvergence" in log:
        reason = "Newton"
    else:
        raise ValueError(case)
    history = np.loadtxt(case/"accepted.txt",ndmin=2) if (case/"accepted.txt").exists() else []
    assert (len(history)>0)==(status==0)
    inner = np.loadtxt(case/"inner.txt",ndmin=2) if (case/"inner.txt").exists() else []
    times = np.loadtxt(case/"time.txt",ndmin=2) if (case/"time.txt").exists() else None
    if status==0:
        assert times.shape[0]==ranks
        assert all(row[4]<tolerance and row[5]==0 for row in history)
    return dict(case=case.name,route="cut" if cut else "nodal",n=n,edges=e,order=q,
                stations=8*e*int((case/"panels").read_text()),MPa=float((case/"amplitude").read_text())/1.e6,
                ranks=int(ranks),fd=fd,tolerance=tolerance,status=reason,
                accepted=len(history),rejected=log.count("Repeating the current time step")+int(status!=0),
                directions=int(sum(extract(r"work: directions=(\d+)"))),
                factor=int(sum(extract(r"UMFPACK factorizations (\d+)"))),
                solves=int(sum(extract(r"prescribed solves (\d+)"))),
                backtracks=int(sum(extract(r"backtracks=(\d+)"))),inner_failures=len(inner),
                mechanics=iterations[-1] if iterations else np.nan,
                max_condensed=max(linear,default=np.nan),polishes=int(sum(extract(r"residual polishes (\d+)"))),
                elapsed_s=elapsed,cpu_s=np.sum(times[:,1:3]) if times is not None else np.nan,
                rss_MiB=np.max(times[:,3])/1024 if times is not None else np.nan)


def work(case):
    if not (case/"work.txt").exists():
        return
    for t,h,area,line,gate in np.loadtxt(case/"work.txt",ndmin=2):
        yield dict(case=case.name,time_s=t,dt_s=2*h,area_J_m=area,line_J_m=line,defect_J_m=area-line,
                   gate_J_m=gate,passed=int(abs(area-line)<=gate))


def trajectory(case):
    # Preserve the last accepted Newton iterate before a failed trial.
    attempt = 0
    for line in (case/"run.log").read_text(errors="replace").splitlines():
        iteration = re.search(r"Midpoint iteration (\d+), mechanics ([^,]+), projected phase (\S+)",line)
        if iteration:
            k,mechanics,phase = iteration.groups()
            attempt += int(k=="0")
            yield dict(case=case.name,attempt=attempt,iteration=k,mechanics=mechanics,projected=phase)


def tangent(case):
    rows = np.loadtxt(case/"tangent.txt")
    for group in range(3):
        part = rows[rows[:,1]==group]
        assert np.min(part[:,3]/part[:,2])<1.e-8
        if group!=1:
            assert np.min(part[:,4]/part[:,2])>1.e-3
        for delta,_,scale,error,dropped in part:
            yield dict(case=case.name,row=["momentum","divergence","phase"][group],
                       delta=delta,scale=scale,error=error,relative=error/scale,omitted=dropped/scale)


def publication(root,first,second,step):
    for key in ("fields","state","vertices","stations","ages","columns","instant"):
        def values(case):
            if key in ("fields","state"):
                return cell_data(root/case,key,16,step)
            if key=="ages":
                files = list((root/case).glob(f"ages-{step}-*.txt"))
                for f in files:
                    np.testing.assert_array_equal(np.loadtxt(files[0]),np.loadtxt(f))
                return np.loadtxt(files[0])
            return read(root/case,key,step)
        a,b = values(first),values(second)
        delta = np.abs(a-b)
        normalized = delta/(1.e-10+1.e-9*np.abs(a))
        yield dict(first=first,second=second,step=step,field=key,identical=int(np.array_equal(a,b)),
                   absolute=peak(delta),gate_ratio=peak(normalized),outside=int(np.sum(normalized>1)))


def endpoint(case,step):
    n,e,q,_,_ = np.loadtxt(case/"case.txt",dtype=int)
    age = np.loadtxt(case/f"ages-{step}-0.txt")
    theta,v,force = read(case,"instant",step).T
    s,ds,incoming,b,C,speed,f,fe,_ = read(case,"columns",step).T
    sx,_,parent,_,_,sv,_ = read(case,"stations",step).T
    h = np.loadtxt(case/"accepted.txt",ndmin=2)[-1,2]/2
    np.testing.assert_allclose(theta,np.interp(s,sx,age),rtol=1.e-12)
    np.testing.assert_allclose(age,r.advance(sv,parent,2*h),rtol=1.e-12)
    np.testing.assert_allclose(fe,r.resistance(v,theta,0.),rtol=2.e-12,atol=2.e-7)
    # Rebuild the physical inventory directly from both native endpoints.
    active = slice(n//8,7*n//8)
    state = cell_data(case,"state",n,step).reshape(n//2,n,q,4,4)
    if step==1:
        old = np.zeros_like(state)
        old[...,0] = r.prestress
        old[3*n//16:5*n//16,active,:,:,1] = r.H*r.prestress/r.G
    else:
        old = cell_data(case,"state",n,step-1).reshape(state.shape)
        np.testing.assert_array_equal(parent,np.loadtxt(case/f"ages-{step-1}-0.txt"))
    x,_ = r.gauss(q)
    y,dy = r.gauss(4)
    z = cell_data(case,"fields",n,step)[:,:,:18].reshape(n//2,n,2,3,3)
    gamma = gradients(z,n,x,y)[2]
    shear = state[...,1]-old[...,1]
    stored = state[...,0]-old[...,0]-r.G*(2*gamma-shear)
    section = lambda a: np.sum(a[:,active]@dy,axis=0).ravel()/n
    # At a stationary section the unresisted inventory is determined by
    # the previous native tensors and the newly solved Q2 increment.
    F = np.zeros_like(shear)
    F[3*n//16:5*n//16,active] = r.fraction
    reconstructed = section(F*(old[...,0]/r.G+gamma)-(1-F)*old[...,1])/h
    np.testing.assert_allclose(reconstructed,b,rtol=0,atol=1.e-16)
    np.testing.assert_allclose(speed+C*f,b,rtol=0,atol=1.e-16)
    np.testing.assert_allclose(f,r.resistance(speed,incoming,h),rtol=1.e-12,atol=1.e-7)
    # Off-grid label loads use the degree q-1 interpolation on that cell.
    xx = sx*n-n//8
    cell = xx.astype(int)
    # Stable independent inversion in a Legendre basis.
    polynomials = np.polynomial.legendre.legvander
    weights = polynomials(2*(xx-cell)-1,q-1)@np.linalg.inv(polynomials(2*x-1,q-1))
    label_load = np.einsum('ij,ij->i',weights,reconstructed.reshape(-1,q)[cell])
    recorded = read(case,"stations",step)
    np.testing.assert_allclose(recorded[:,3],label_load,rtol=1.e-10,atol=1.e-16)
    increment = section(shear)
    signed = state[...,2]-old[...,2]
    travel = state[...,3]-old[...,3]
    np.testing.assert_allclose(increment,2*h*speed,atol=1.e-17)
    np.testing.assert_allclose(travel,np.abs(signed),atol=1.e-17)
    # Compare advancement with the artificial choice of using V_end.
    return dict(case=case.name,step=step,max_stage_m_s=peak(speed),max_instant_m_s=peak(v),
                inventory_m=peak(increment-2*h*speed),travel=peak(travel-np.abs(signed)),
                integrated_m=peak(section(signed)-2*h*speed),elastic_Pa=peak(stored),
                instantaneous_Pa=peak(fe-r.resistance(v,theta,0.)),wrong_rate_m=peak(increment-2*h*v),
                age_s=peak(age-r.advance(sv,parent,2*h)),native_b_m_s=peak(b-reconstructed),
                label_b_m_s=peak(recorded[:,3]-label_load),law_Pa=peak(f-r.resistance(speed,incoming,h)))


def main(root):
    out = root/"measure"
    cases = sorted(c.parent for c in root.glob("*/cost"))
    table(out/"cost.csv",[cost(case) for case in cases])
    table(out/"trajectory.csv",[row for case in cases for row in trajectory(case)])
    table(out/"work.csv",[row for case in cases for row in work(case)])
    table(out/"tangent.csv",[row for case in cases if (case/"tangent.txt").exists() for row in tangent(case)])
    pairs = [("clean","retry",1),("history","restart",2),("cut-p4","two",1),
             ("history","changed-ranks",2),("fd","cut-p4",1)]
    table(out/"publication.csv",[row for a,b,k in pairs if (root/b/"accepted.txt").exists()
                                 for row in publication(root,a,b,k)])
    table(out/"endpoint.csv",[endpoint(c,k) for c in cases if (c/"accepted.txt").exists()
                              and (c/"instant-1-0.txt").exists() for k in ([1,2] if c.name=="history" else [1])])


if __name__=="__main__":
    main(Path(sys.argv[1]))
