"""Fixed-space temporal convergence, using a common continuous-time reference."""
from pathlib import Path
import pickle
import mpmath as mp
import sys
from time import monotonic, process_time
import numpy as np
from coupled import (Model, Parent, Coupled, age, aging_derivative, energy, inverse,
                     maximum, multiplier, solve, table, trajectory)
from limit import differences, peaks, reference


def elapsed(start):
    return dict(cpu_s=process_time()-start[0],wall_s=monotonic()-start[1])


def clock():
    return process_time(),monotonic()


def mesh(tag):
    return Model(int(tag[:tag.index("-")]),True,*((32,8,3) if "match" in tag else (16,4,4)))


def continuous(root,tag):
    m=mesh(tag)
    costs=[]
    truth=[]
    extrema=[]
    query=np.arange(1,4097)/8192.
    for method,tol in [("BDF",1.e-10),("Radau",1.e-9)]:
        parts,cost=solve(m,method,tol)
        if method=="BDF":
            with open(root/(tag+".pkl"),"wb") as out:
                pickle.dump(parts,out)
        exact,check=reference(m,parts,query,4 if method=="BDF" else 6)
        truth.append(exact)
        costs.append(dict(mesh=tag,**cost,**check))
        if "match" not in tag:
            rows,_=peaks(m,parts,method)
            extrema.extend(dict(mesh=tag,**r) for r in rows[:2])
        print(tag,method,cost["elapsed_s"],check,flush=True)
    uncertainty=dict(mesh=tag,**differences(m,*truth))
    return costs,extrema,uncertainty


def errors(m,trial,ref):
    out=differences(m,trial,ref)
    t=trial["t"]
    k=np.searchsorted(ref["t"],t)
    for key,where in [("U",m.x),("theta",m.labels),("f",m.x),("travel",m.x),
                      ("slip",m.labels),("absolute",m.labels)]:
        e=trial[key]-ref[key][:,k]
        i,j=np.unravel_index(abs(e).argmax(),e.shape)
        out[key+"_x_m"]=where[i]
        out[key+"_t_s"]=t[j]
        out[key+"_signed_error"]=e[i,j]
        out[key+"_late_max"]=maximum(e[:,t>=.45])
    for key,where in [("v",m.x),("station_v",m.labels)]:
        v=trial[key]
        i,j=np.unravel_index(abs(v).argmax(),v.shape)
        out[key+"_peak_um_s"]=v[i,j]
        out[key+"_x_m"]=where[i]
        out[key+"_time_s"]=.5*(t[j]+(t[j-1] if j else 0.))
    storage=energy(m,multiplier(t),trial["f"])
    out.update(work_total_J_m=trial["work"][-1],
               peak_energy_error_J_m=maximum(storage-energy(m,multiplier(t),ref["f"][:,k])),
               energy_balance_J_m=maximum(trial["external"]-trial["work"]-storage),
               equilibrium_um=maximum(trial["U"]+m.S@trial["f"]-m.L[:,None]*multiplier(t)))
    return out


def taylor(m,path):
    """Keep the parent and rates strictly fixed within each series."""
    j=list(path["t"]).index(213/1024.)
    i=np.argmin(abs(m.x-.44183949))
    old=Parent(path["t"][j],path["f"][:,j],path["theta"][:,j],path["station"][:,j])
    w=inverse(old.station,old.theta)[0]
    v=inverse(old.f,m.P@old.theta)[0]
    p=m.P[i]
    k,l=np.where(p)[0]
    rows=[]
    for label,sampler,rates,cut in [
            ("accepted",p,w,v[i]),("constant",p,0*w+15.,15.),
            ("positive",p,1.+np.arange(len(w)),p@(1.+np.arange(len(w)))),
            ("reversal",p,np.where(np.arange(len(w))==k,-15.,15.),15*(1-2*p[k])),
            ("negative",p,-w,-v[i]),("rest",p,0*w,0.),
            ("collocated",np.eye(len(w))[k],w,w[k])]:
        a=sampler@old.theta
        lead=sampler@(old.theta*abs(rates))-a*abs(cut)
        for h in 2.**-np.arange(10,32,2):
            diff=age(np.array(cut),a,h)-sampler@age(rates,old.theta,h)
            # Never cross the cusp when testing a nonzero rate, even
            # in effectively locked material. Resolve both tiny increments
            # with guard digits. At exact rest test the symmetric convention.
            with mp.workdps(80):
                def fd_one(w,theta):
                    w=mp.mpf(float(w))
                    delta=mp.mpf("1.e-5")*(abs(w) or 1)
                    def update(u):
                        return (theta*mp.exp(-abs(u)*h)-mp.expm1(-abs(u)*h)/abs(u))
                    return float((update(w+delta)-update(w-delta))/(2*delta))
                fd=np.array([fd_one(rate,theta) for rate,theta in zip(rates,old.theta)])
            original=1.e-5*np.maximum(1.,abs(rates))
            crossed=(age(rates+original,old.theta,h)-age(rates-original,old.theta,h))/(2*original)
            worst=np.argmax(abs(aging_derivative(rates,old.theta,h)-crossed))
            tangent=aging_derivative(rates,old.theta,h)
            assert maximum(tangent-fd)<1.e-9
            rows.append(dict(case=label,h_s=h,t_s=old.t,x_m=m.x[i],P_left=sampler[k],
                             left_s=old.theta[k],right_s=old.theta[l],V_um_s=cut,
                             W_left_um_s=rates[k],W_right_um_s=rates[l],sample_s=a,leading=lead,
                             actual_s=diff,error_s=diff-h*lead,ratio=diff/h,FD=maximum(tangent-fd),
                             naive_FD=maximum(tangent-crossed),naive_station=worst,
                             naive_rate_um_s=rates[worst],naive_step_um_s=original[worst]))
        assert abs(diff/h-lead)<1.e-4,rows[-1]
    return rows


def study(root,tag):
    m=mesh(tag)
    parts=pickle.loads((root/(tag+".pkl")).read_bytes())
    uniform,_=reference(m,parts,np.arange(1,4097)/8192.)
    out=root/"measure"
    rows=[]
    coarse=[]
    bias=[]
    defaults=[(n,0.) for n in (512,1024,2048,4096)]
    if tag=="55-offset":
        defaults=[(n,0.) for n in (16,32,64,128,256)]+defaults+[(512,.25),(512,.1),(32,.25),(32,.1)]
    for count,cap in defaults:
        record=[]
        for new in (False,True):
            start=clock()
            path=trajectory(m,new,count,cap)
            cost=elapsed(start)
            t=path["t"]
            truth=reference(m,parts,t)[0] if cap else uniform
            metrics=errors(m,path,truth)
            proposals=path["proposals"]
            label=dict(mesh=tag,rule="new" if new else "old",count=count,cap=cap)
            row=dict(**label,accepted=len(t),rejected=len(proposals)-len(t),
                     max_Dc=max(proposals[proposals[:,3]==1,2]),solves=sum(proposals[:,4]),
                     residual_um=path["residual"],**cost,**metrics)
            for field in ("peak_U_um","rms_U_um"):
                past=[r for r in rows if cap==0 and r["rule"]==row["rule"] and r["count"]*2==count]
                row["order_"+field]=np.log2(past[0][field]/row[field]) if past else ""
            rows.append(row)
            record.append(path["U"])
            print(label,len(t),metrics["peak_U_um"],metrics["rms_U_um"],flush=True)
            if tag=="55-offset" and not cap:
                if count<=256:
                    for j in np.where((t>=.1)&(t<=.21))[0]:
                        k=np.searchsorted(uniform["t"],t[j])
                        coarse.append(dict(**label,step=j+1,t_s=t[j],x_m=m.x[31],U_um=path["U"][31,j],
                                           error_um=path["U"][31,j]-uniform["U"][31,k],
                                           v_um_s=path["v"][31,j],f_MPa=path["f"][31,j]))
                if count==4096 and new:
                    table(out/"expansion.csv",taylor(m,path))
            if tag=="55-offset" and count==16:
                np.savez(root/("uniform-"+row["rule"]+".npz"),**path)
        if not cap and count>=512:
            i=20 if "offset" in tag else np.argmin(abs(m.x-.44183949))
            j=count*213//512-1
            target=uniform["U"][i,1703]
            bias.append(dict(mesh=tag,count=count,x_m=m.x[i],t_s=t[j],exact_um=target,
                             old_um=record[0][i,j]-target,new_um=record[1][i,j]-target,
                             difference_um=record[0][i,j]-record[1][i,j],
                             maximum_difference_um=maximum(record[0]-record[1])))
    if coarse:
        table(out/"oscillation.csv",coarse)
    return rows,bias


if __name__=="__main__":
    root=Path(sys.argv[1])
    out=root/"measure"
    out.mkdir(exist_ok=True)
    tags=["55-offset","110-offset","55-match","110-match"]
    if "reference" in sys.argv:
        costs,extrema,uncertainty=[],[],[]
        for tag in tags:
            run,top,delta=continuous(root,tag)
            costs.extend(run)
            extrema.extend(top)
            uncertainty.append(delta)
            table(out/"reference.csv",costs)
            table(out/"peaks.csv",extrema)
            table(out/"uncertainty.csv",uncertainty)
    if "time" in sys.argv:
        rows,bias=[],[]
        for tag in tags:
            group,pair=study(root,tag)
            rows.extend(group)
            bias.extend(pair)
            table(out/"temporal.csv",rows)
            table(out/"bias.csv",bias)
