"""Audit the semidiscrete limit and the midpoint trajectories at common times."""
import csv
import pickle
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import minimize_scalar

from section import ODE, Model, c, inverse, maximum, multiplier
from steps import energy
from integrate import table, plans, prefix


def rates(ode, sol, t):
    f, theta, fl = ode.unpack(sol.sol(t))
    m = ode.m
    v = inverse(f, m.P@theta)[0]
    vl = inverse(fl,theta)[0]
    return f,theta,fl,v,vl


def peaks(m, solutions, test):
    # Locate peaks using dense trajectories and the accepted adaptive mesh,
    # then optimize locally in the neighboring accepted time intervals.
    ode = ODE(m)
    coupled = m.P.max(axis=0)>0
    best = {}
    profile = []
    for sol in solutions:
        grid = np.linspace(sol.t[0],sol.t[-1],5001)
        times = np.unique(np.r_[sol.t,grid])
        for t in np.array_split(times, (len(times)+511)//512):
            f, theta, fl, v, vl = rates(ode,sol,t)
            for name,u in (("cut",v),("station",vl),("used",vl*coupled[:,None])):
                i,j = np.unravel_index(abs(u).argmax(),u.shape)
                if name not in best or abs(u[i,j])>best[name][0]:
                    best[name] = abs(u[i,j]),i,t[j],sol
            if test=="fine":
                for j in np.flatnonzero(np.isin(t,grid[::5])):
                    profile.append(dict(case=prefix(m), t=t[j],cut_mm_s=maximum(v[:,j])/1000,
                                        all_mm_s=maximum(vl[:,j])/1000,used_mm_s=maximum(vl[coupled,j])/1000))
    records = []
    for name,(raw,i,sample,sol) in best.items():
        k = np.searchsorted(sol.t,sample)
        interval = sol.t[max(0,k-2)],sol.t[min(k+2,len(sol.t)-1)]
        def objective(t):
            state = rates(ode,sol,t)
            return -abs(state[3 if name=="cut" else 4][i])
        result = minimize_scalar(objective,bounds=interval,method="bounded",options=dict(xatol=1.e-13))
        t = result.x if -result.fun>raw else sample
        f, theta, fl, v, vl = rates(ode,sol,t)
        if name=="cut":
            x,force,speed = m.x[i],f[i],v[i]
            station = np.argmax(m.P[i])
            cut = i
        else:
            x,force,speed = m.labels[i],fl[i],vl[i]
            station = i
            cut = np.argmax(m.P[:,i]) if coupled[i] else np.argmin(abs(x-m.x))
        J = m.J[station]
        age_weight = m.P[cut,station]
        sampled = m.P[cut]@theta
        # Sensitivity at fixed cut reaction. Replace only the selected age
        # by the complementary interpolating value for that cut.
        without = (sampled-age_weight*theta[station])/(1-age_weight)
        alternative = inverse(f[cut],without)[0]
        fmt = lambda values: " ".join(f"{x:.12g}" for x in values)
        records.append(dict(case=prefix(m),test=test,group=name,t=t,index=i,x_m=x,
                            speed_mm_s=speed/1000,raw_mm_s=raw/1000,force_MPa=force,
                            station=station,station_age_s=theta[station],label_MPa=fl[station],
                            polynomial_MPa=J@f,history_MPa=fl[station]-J@f,
                            J_weights=fmt(J[J!=0]),cut_MPa=fmt(f[J!=0]),
                            cut=cut,age_weight=age_weight,cut_age_s=sampled,remaining_age_s=without,
                            cut_mm_s=v[cut]/1000,remaining_mm_s=alternative/1000,
                            U_um=m.L[cut]*multiplier(t)-m.S[cut]@f))
    return records,profile


def reference(m, solutions, query, order=4):
    """Independent work and travel by Gauss integration on adaptive intervals.

    Split the dense interpolant again at the requested output times so that
    every reported cumulative integral ends at the exact requested time.
    """
    ode = ODE(m)
    n, l = m.size, len(m.labels)
    nodes, weights = np.polynomial.legendre.leggauss(order)
    previous = np.zeros(2*n+2*l+3)
    records = []
    for sol, slope in zip(solutions,(8.,-8.)):
        active = query[(query>sol.t[0])&(query<=sol.t[-1])]
        times = np.unique(np.r_[sol.t,active])
        for j in range(0,len(times)-1,128):
            edges = times[j:j+129]
            widths = np.diff(edges)
            t = (edges[:-1,None]+.5*widths[:,None]*(1+nodes)).ravel()
            f, _, fl, v, vl = rates(ode,sol,t)
            df = m.inverse@(m.L[:,None]*slope-v)
            native = m.local@np.vstack((np.full(len(t),slope),df))
            absolute = m.w@abs(native)
            power = m.ds@(f*v)
            station = m.dl@(fl*vl)
            external = multiplier(t)*(m.stiffness*slope-(m.ds*m.L)@df)
            integrand = np.vstack((v,absolute,vl,abs(vl),power,external,station))
            delta = (integrand.reshape(len(integrand),len(widths),order)@weights)*(.5*widths)
            values = previous[:,None]+np.cumsum(delta,axis=1)
            selected = np.isin(edges[1:],active)
            if np.any(selected):
                records.append(values[:,selected])
            previous = values[:,-1]

    signed, travel, slip, absolute, work, external, station = np.split(
        np.hstack(records),[n,2*n,2*n+l,2*n+2*l,2*n+2*l+1,2*n+2*l+2])
    yc = np.hstack([s.sol(query[(query>s.t[0])&(query<=s.t[-1])]) for s in solutions])
    f, theta, fl = ode.unpack(yc)
    U = m.L[:,None]*multiplier(query)-m.S@f
    state = dict(t=query,f=f,theta=theta,U=U,travel=travel,slip=slip,absolute=absolute,
                 work=work.ravel(),external=external.ravel(),station_work=station.ravel())
    audit = dict(final_work_J_m=work[0,-1],final_station_J_m=station[0,-1],
                 signed_um=maximum(signed-U),
                 balance_J_m=maximum(external-work-energy(m,multiplier(query),f)),
                 station_identity_um=maximum(c*(fl-m.J@f)-(m.J@signed-slip)))
    return state,audit


def differences(m,test,ref):
    mask = np.searchsorted(ref["t"],test["t"])
    assert np.array_equal(ref["t"][mask],test["t"])
    metrics = {}
    for field,name,weight in [("U","U_um",m.ds),("f","f_MPa",m.ds),
                              ("theta","age_s",m.dl),("travel","abs_um",m.ds),
                              ("slip","label_slip_um",m.dl),("absolute","label_abs_um",m.dl)]:
        error = test[field]-ref[field][:,mask]
        metrics["peak_"+name] = maximum(error)
        # Physical station or cut measure, and midpoint-in-time rectangle
        # weights on endpoint samples for nonuniform accepted timesteps.
        square = (weight@error**2)/weight.sum()
        dt = np.diff(np.r_[0.,test["t"]])
        metrics["rms_"+name] = np.sqrt(dt@square/dt.sum())
        metrics["end_rms_"+name] = np.sqrt(square[-1])
    metrics["work_J_m"] = test["work"][-1]-ref["work"][mask[-1]]
    metrics["peak_work_J_m"] = maximum(test["work"]-ref["work"][mask])
    return metrics


def compare(out):
    with open(out/"steps.csv") as f:
        steps = list(csv.DictReader(f))
    traces, error_rows, limit_rows, checks, detail, series = [], [], [], [], [], []
    grid=np.arange(1,1025)/2048.
    for amp in (55,110):
        for own in (False,True):
            m=Model(amp,own)
            tag=prefix(m)
            trials=[s["case"] for s in steps if s["case"].startswith(tag)]
            query=np.unique(np.concatenate([grid]+[np.load(out/f"{name}.npz")["t"] for name in trials]))
            for test in plans:
                print(tag,test,flush=True)
                with open(out/f"{tag}-{test}.pickle","rb") as f:
                    solutions=pickle.load(f)
                events, profiles=peaks(m,solutions,test)
                detail.extend(events)
                series.extend(profiles)
                table(out/"peaks.csv",detail)
                ref,audit=reference(m,solutions,query if test=="fine" else grid)
                limit_rows.append(dict(case=tag,test=test,**audit))
                table(out/"limit.csv",limit_rows)
                if test=="fine":
                    target=ref
                    np.savez(out/f"{tag}-limit.npz",**ref)
                else:
                    checks.append(dict(case=tag,test=test,**differences(m,ref,target)))
                    table(out/"uncertainty.csv",checks)
                del solutions
            for name in trials:
                data=np.load(out/f"{name}.npz")
                error_rows.append(dict(case=name,**differences(m,data,target)))
                if amp==55:
                    t=data["t"]
                    k=np.searchsorted(query,t)
                    U,target_U=data["U"][31],target["U"][31,k]
                    equilibrium=m.L[31]*multiplier(t)-m.S[31]@data["f"]
                    delta=U-target_U
                    for i in range(len(t)):
                        if name.endswith("-32") or (.124<=t[i]<=.25 and name.endswith(("-64","-128","-cut0.25"))):
                            traces.append(dict(case=name,step=i+1,t=t[i],signed_um=U[i],ref_um=target_U[i],
                                               error_um=delta[i],equilibrium_um=U[i]-equilibrium[i],
                                               absolute_um=data["travel"][31,i],ref_abs_um=target["travel"][31,k[i]]))
            table(out/"errors.csv",error_rows)
            table(out/"cut31.csv",traces)
            table(out/"series.csv",series)


if __name__=="__main__":
    compare(Path(sys.argv[1]))
