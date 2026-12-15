"""Audit pre-diagnostic candidates, controller actions, accepted FE fields and work."""
import gzip
import hashlib
import pickle
from pathlib import Path
import re
import sys
import numpy as np

from coupled import (Model,age,c,here,maximum,midpoint,multiplier,scale,table,trajectory)
from study import errors,clock,elapsed
from limit import reference

sys.path.insert(0,str(here.parent/"normal-cut-label-history"))
from controls import old,read,cell_data,r,checks
from audit import load,gradients
from trajectory import equilibrium


def compress(out,rows):
    columns=dict.fromkeys([key for row in rows for key in row],"")
    # Preserve the exact binary64 time grid for independent replay.
    for r in rows:
        for field in ("time_s","t_s","dt_s","next_s"):
            if field in r:
                r[field]=format(float(r[field]),".17g")
    table(out,[dict(columns,**r) for r in rows])
    out.with_suffix(".csv.gz").write_bytes(gzip.compress(out.read_bytes(),mtime=0))
    out.unlink()


def candidates(case,ncut,nlabel):
    data=np.fromfile(case/"candidates.bin")
    assert np.all(np.isfinite(data))
    while len(data):
        start,t,dt=data[:3]
        size=3+ncut+(5 if start else 2)*nlabel
        v,w,age_n,d=np.split(data[3:size],[ncut,ncut+nlabel,ncut+2*nlabel])
        yield (start,t,dt,v,w,age_n,d.reshape(-1,3),
               hashlib.sha256(data[:size].tobytes()).hexdigest()[:16])
        data=data[size:]


def decisions(case,events):
    """Cross-check the full proposal sequence, including material parents on retries."""
    n,e,q,_,_=np.loadtxt(case/"case.txt",dtype=int)
    panels=int((case/"panels").read_text())
    raw=candidates(case,n*q*3//4,e*8*panels)
    ceiling,cap,projected,force=np.loadtxt(case/"controller")
    actions=np.loadtxt(case/"decisions.txt",ndmin=2)
    assert len(actions)==len(events)<=4096
    initial=int(actions[0,1])-1
    parent=case.parent/"joint25-new" if initial==135 else case.parent/"history"
    if initial:
        theta=np.loadtxt(parent/f"ages-{initial}-0.txt")
        inventory=np.loadtxt(parent/f"inventory-{initial}.txt")
        time=old.accepted(parent)[initial-1,1]
    else:
        theta=read(case,"stations")[:,2]
        inventory=np.empty((0,3))
        time=0.
    correct=[]
    duration=None
    end=float((case/"band.prm").read_text().split("set End time = ")[1].split()[0])
    for i,(row,a) in enumerate(zip(events,actions)):
        attempt,step,t,dt,vmax,wmax,observer,ratio,suggestion,discard=a
        k=int(step)
        start,when,width,v,w,age_n,d,digest=next(raw)
        assert (start+1,when,width)==(step,t,dt)
        assert (vmax,wmax)==(maximum(v),maximum(w))
        if i==0 and not initial:
            assert dt==min(ceiling,end)
        assert np.array_equal(theta,age_n) and np.array_equal(inventory,d)
        assert t==time+dt and t<=(.25 if time<.25 else .5) and dt<=ceiling
        if duration is not None:
            assert abs(dt-min(duration,end-time))<2.e-15,(case,k,dt,duration)
        true=dt*1.e6*max(vmax,wmax)
        measure=dt*1.e6*observer if projected else true
        assert ratio==measure
        forced=force and i==0
        assert discard==bool(forced or (cap and measure>cap))
        assert (row["outcome"]=="discarded")==bool(discard)
        assert row["step"]==step and attempt==i+1
        growth=1.35 if measure==0 else min(1.35,max(.1,.85*cap/measure))
        duration=min(ceiling,dt*growth) if cap else ceiling
        if forced:
            duration=.5*dt
        if not discard:
            time=t
            theta=np.loadtxt(case/f"ages-{k}-0.txt")
            inventory=np.loadtxt(case/f"inventory-{k}.txt")
            assert np.array_equal(v,read(case,"columns",k)[:,5])
            assert np.array_equal(w,read(case,"stations",k)[:,5])
            np.testing.assert_allclose(theta,age(w*1.e6,age_n,dt),atol=1.e-14,rtol=1.e-12)
            correct.append(true)
        origin=t-dt if discard else t
        if origin<.5:
            duration=min(duration,(.25 if origin<.25 else .5)-origin)
        assert abs(suggestion-duration)<1.e-16
        row.update(time_s=t,dt_s=dt,cut_um_s=vmax*1.e6,label_um_s=wmax*1.e6,
                   projected_um_s=observer*1.e6,actual_Dc=true,measured_Dc=measure,
                   next_s=suggestion,hash=digest)
    assert next(raw,None) is None and time==end
    if cap and projected:
        assert max(correct)>cap
    if cap and not projected:
        assert max(correct)<=cap
        if not initial:
            assert any(step>1 and discarded for step,discarded in actions[:,[1,9]])
    return dict(accepted_Dc=max(correct),missed=sum(x>cap for x in correct) if cap else 0,
                largest_projection_error_um_s=1.e6*maximum(actions[:,6]-np.max(actions[:,4:6],axis=1)))


def timing(case):
    """Read launcher status when available. A detached run has no exit code."""
    if (case/"cost").exists():
        return np.loadtxt(case/"cost")
    # The session server restarted while both one-rank 0.10 runs were
    # advancing. The rank timers survive and write only after ASPECT exits.
    assert case.name in ("joint10-new","joint10-old")
    log=(case/"run.log").read_text(errors="replace")
    assert "running with 1 MPI process" in log
    assert "Termination requested by criterion: end time" in log
    assert "Total wallclock time elapsed including restarts" in log
    assert old.accepted(case)[-1,1]==.5
    elapsed,_,_,_=np.loadtxt(case/"time.txt")
    assert 0<elapsed<7200
    return 1,elapsed,None


def performance(root):
    totals,records=[],[]
    # Reuse the reviewed cost parser, adding the inherited nonfinite test.
    scope={"timing":timing}
    src=(old.prior/"checks.py").read_text().split("def work(")[0]
    src=src.replace("elif status==124:",'''elif "Nonfinite local balance" in log:
        reason="nonfinite"
    elif "Local rate disagrees" in log:
        reason="local"
    elif status==124:''')
    src=src.replace('np.loadtxt(case/"cost")','timing(case)')
    src=src.replace("status==0","status in (0,None)").replace("status!=0","status not in (0,None)")
    exec(src,scope)
    expected={"bad-check":"nonfinite","redistribute":"local","split-negative":"local",
              "force":"work","weight":"work"}
    for file in sorted((root/"simulator").glob("*/case.txt")):
        case=file.parent
        info=scope["cost"](case)
        info.update(timer="launcher" if (case/"cost").exists() else "rank only")
        status=info["status"]
        assert status==expected.get(case.name,"accepted"),info
        events=list(old.attempts(case,dict(info,status="local" if status=="nonfinite" else status)))
        log=(case/"run.log").read_text(errors="replace")
        linear=re.split(r"\*\*\* Timestep \d+: ",log)[-len(events):]
        for k,(event,part) in enumerate(zip(events,linear),1):
            if status=="nonfinite":
                event["outcome"]=status
            def total(pattern):
                return sum(map(float,re.findall(pattern,part)))
            event.update(case=case.name,attempt=k,setup_s=total(r"setup ([\de.+-]+) s"),
                         solve_s=total(r"solve ([\de.+-]+) s"),backtracks=total(r"backtracks=(\d+)"),
                         max_linear=max(map(float,re.findall(r"final condensed free residual ([^,]+)",part)),default=0))
            assert event["max_linear"]<=8.e-13
        info.update(corrections=sum(a["corrections"] for a in events),
                    rejected_corrections=sum(a["corrections"] for a in events if a["outcome"]!="accepted"),
                    setup_s=sum(a["setup_s"] for a in events),solve_s=sum(a["solve_s"] for a in events),
                    max_mechanics=max(float(a["last_norm"]) for a in events if a["last_norm"]),
                    max_work_gate_ratio=max(abs(a["defect_J_m"])/a["gate_J_m"] for a in events))
        if status=="accepted":
            info.update(decisions(case,events))
            local=np.loadtxt(case/"local.txt",ndmin=2)
            collocated=np.loadtxt(case/"collocated.txt",ndmin=2)
            assert np.all(collocated[:,1]==3*info["n"]*info["order"]//4)
            info.update(local_per_s=max(local[:,1]),same_cut_load_m=max(collocated[:,2]),
                        same_capacity_m_Pa=max(collocated[:,3]),same_endpoint_m=max(collocated[:,4]))
        totals.append(info)
        records.extend(events)
        print(case.name,status,len(events),flush=True)
    out=root/"measure"
    compress(out/"attempts.csv",records)
    keys=dict.fromkeys([key for row in totals for key in row],"")
    table(out/"cost.csv",[dict(keys,**r) for r in totals])


def fields(case,m):
    """Recover the accepted physical state and re-integrate independent weak rows."""
    n,_,q,_,_=np.loadtxt(case/"case.txt",dtype=int)
    new=(case/"coupled").exists()
    x,wx=r.gauss(q)
    y,wy=r.gauss(4)
    band=slice(3*n//16,5*n//16)
    active=slice(n//8,7*n//8)
    def stored(field):
        return np.sum(field@wy@wx)/n**2
    def section(field):
        return np.sum(field[:,active]@wy,axis=0).ravel()/n
    shape=n//2,n,q,4
    stress=np.full(shape,r.prestress)
    shear=np.zeros(shape)
    shear[band,active]=r.H*r.prestress/r.G
    initial=stored((stress**2/r.G+shear**2*r.G/r.H)/2)
    initial_shear=section(shear)
    Y,dY=r.basis(y)
    j=np.floor(n*m.labels).astype(int)
    X,dX=r.basis(n*m.labels-j)
    wall_load=load(n,m.amplitude*1.e6)
    displacement=pressure=work=external=label_slip=label_distance=integrated=0.
    d=local_total=previous_force=0.
    fraction=np.zeros_like(stress)
    fraction[band,active]=r.fraction
    traction=np.zeros((n,q,1))
    states=[]
    checks=[]
    for row in old.accepted(case):
        k=int(row[0])
        time,dt=row[1:3]
        h=dt/2
        a=cell_data(case,"fields",n,k)
        z=a[:,:,:18].reshape(n//2,n,2,3,3)
        p=a[:,:,18:22].reshape(n//2,n,2,2)
        parent_stress,parent_shear=stress,shear
        state=cell_data(case,"state",n,k).reshape(shape+(4,))
        stress,shear,signed,absolute=np.moveaxis(state,-1,0)
        pos,ds,sampled,b,C,v,f,fe,_=read(case,"columns",k).T
        labels,dl,theta_n,sb,sc,w,g=read(case,"stations",k).T
        _,capacity,delta,start,speed,force,end=read(case,"sections",k).T
        assert maximum(pos-m.x)<1.e-14 and maximum(labels-m.labels)<1.e-14
        theta=np.loadtxt(case/f"ages-{k}-0.txt")
        assert min(theta)>0
        mid=age(w*1.e6,theta_n,h)
        T=np.interp(pos,labels,mid if new else theta_n)
        law=midpoint(np.arcsinh(v*1.e6/scale),T,0. if new else h)[0]
        label_law=midpoint(np.arcsinh(w*1.e6/scale),theta_n,h)[0]
        # Independent Q2 evaluation at fixed physical labels.
        gradient=n*(np.einsum("axij,iy,jx->axy",z[:,j,0],dY,X)
                    +np.einsum("axij,iy,jx->axy",z[:,j,1],Y,dX))
        direct=r.fraction*np.sum(gradient[band]@wy,axis=0)/n
        saved=np.loadtxt(case/f"inventory-{k}.txt",dtype=np.longdouble)
        inventory=saved[:,1]+saved[:,2]
        label_slip+=w*dt*1.e6
        label_distance+=abs(w)*dt*1.e6
        integrated+=dt*v
        # Independently recover the native increment and both signs of
        # travel pointwise before integrating over depth.
        gamma=gradients(z,n,x,y)[2]
        traction[active,:,0]=f.reshape(-1,q)
        increment=2*(fraction*((parent_stress-traction)/r.G+gamma)-(1-fraction)*parent_shear)
        local_total+=abs(increment)
        elastic=maximum(stress-parent_stress-r.G*(2*gamma-(shear-parent_shear)))
        endpoint=maximum(fe-(2*f-previous_force))
        previous_force=fe
        assert elastic<1.e-5 and endpoint<2.e-6 and maximum(local_total-absolute)<1.e-15
        assert maximum(integrated-section(signed))<1.e-15
        assert maximum(integrated-section(shear)+initial_shear)<1.e-15
        assert maximum(delta-direct)<1.e-16 and maximum(start-d)<1.e-18
        assert maximum(inventory-end)<1.e-18
        assert maximum(sampled-T)<1.e-12
        # Independent stress, pressure and external load contractions.
        mid_load=multiplier(time-h)
        momentum,_=equilibrium(displacement+z,p,(parent_stress+stress)/2,n,x,wx,y,wy,mid_load,m.amplitude*1.e6)
        displacement+=2*z
        pressure=2*p-pressure
        residual,density=equilibrium(displacement,pressure,stress,n,x,wx,y,wy,multiplier(time),m.amplitude*1.e6)
        storage=stored(density+shear**2*(r.G/(2*r.H)))-initial
        external+=2*r.G*mid_load*np.sum(wall_load*z)
        work+=row[6]
        assert max(momentum,residual)<2.e-12
        checks.append(dict(t_s=time,mid_row=momentum,end_row=residual,
                           elastic_Pa=elastic,endpoint_Pa=endpoint,native=maximum(shear-parent_shear-increment),
                           native_absolute=maximum(local_total-absolute),
                           storage_J_m=abs(external-storage-work),work_J_m=abs(dt*(ds@(v*f))-row[6]),
                           step_balance_J_m=abs(row[8]+row[6]-row[9]),
                           age_sample_s=maximum(sampled-T),force_Pa=maximum(f-1.e6*law),
                           station_Pa=maximum(g-1.e6*label_law),direct_m=maximum(delta-direct),
                           parent_m=maximum(start-d),slip_m=maximum(integrated-section(signed)),
                           shear_m=maximum(integrated-section(shear)+initial_shear),
                           balance_m=maximum(capacity*g+h*w-d-direct),
                           endpoint_m=maximum(inventory-d-2*direct+dt*w),
                           cut_m=maximum(h*(v+C*f-b)),published_m=maximum(inventory-end)))
        d=inventory
        states.append(dict(t=time,v=1.e6*v,station_v=1.e6*w,fmid=f*1.e-6,station_mid=g*1.e-6,
                           f=fe*1.e-6,theta=theta,U=section(signed)*1.e6,travel=section(absolute)*1.e6,
                           slip=label_slip.copy(),absolute=label_distance.copy(),work=work,external=external))
    maxima={k:float(max(a[k] for a in checks)) for k in checks[0] if k!="t_s"}
    return {k:np.asarray([a[k] for a in states]).T for k in states[0]},maxima


def replay(root,name):
    """Use only the durations for the second discrete solve, starting at rest."""
    start=clock()
    case=root/"simulator"/name
    m=Model(55,True)
    fe,audit=fields(case,m)
    durations=old.accepted(case)[:,2]
    grid=fe["t"]
    assert grid[-1]==.5 and .25 in grid
    new=(case/"coupled").exists()
    test=trajectory(m,new,512,grid=durations)
    assert np.array_equal(test["t"],grid)
    parts=pickle.loads((root/"55-offset.pkl").read_bytes())
    ref,checks=reference(m,parts,grid)
    metrics=errors(m,fe,ref)
    delta={key:maximum(fe[key]-test[key]) for key in fe if key!="t"}
    # A second comparison leaves the reduced controller free to choose
    # every proposal. Pair only shared step numbers, and report drift.
    ceiling,cap,_,_=np.loadtxt(case/"controller")
    controlled=trajectory(m,new,round(.5/ceiling),cap)
    proposed=controlled["proposals"]
    observed=np.loadtxt(case/"decisions.txt",ndmin=2)
    same=len(proposed)==len(observed) and np.array_equal(proposed[:,3],1-observed[:,9])
    diff=dict(case=name,**delta,proposal_match=int(same),
              proposal_time_s=maximum(proposed[:,0]+proposed[:,1]-observed[:,2]) if same else "",
              proposal_duration_s=maximum(proposed[:,1]-observed[:,3]) if same else "",
              proposal_ratio_Dc=maximum(proposed[:,2]-observed[:,7]) if same else "",
              **elapsed(start))
    samples=[]
    for j,t in enumerate(grid):
        i=np.argmax(abs(fe["U"][:,j]-ref["U"][:,j]))
        samples.append(dict(case=name,step=j+1,t_s=t,dt_s=durations[j],
                            cut_um_s=maximum(fe["v"][:,j]),label_um_s=maximum(fe["station_v"][:,j]),
                            x_m=m.x[i],U_um=fe["U"][i,j],target_um=ref["U"][i,j],
                            error_um=fe["U"][i,j]-ref["U"][i,j],
                            age_s=maximum(fe["theta"][:,j]-ref["theta"][:,j]),
                            f_MPa=maximum(fe["f"][:,j]-ref["f"][:,j]),
                            travel_um=maximum(fe["travel"][:,j]-ref["travel"][:,j]),
                            work_J_m=fe["work"][j],target_J_m=ref["work"][j]))
    print(name,audit,diff,metrics["peak_U_um"],flush=True)
    return dict(case=name,**metrics),diff,dict(case=name,**audit),samples


def actions(root):
    rows,forces=[],[]
    for name in ("action","boundary","split"):
        case=root/"simulator"/name
        if not (case/"cost").exists():
            continue
        owners=np.zeros(48,dtype=int)
        for path in case.glob("native-1-*.txt"):
            a=np.loadtxt(path)
            owners[np.unique(a[a[:,7]>0,0]).astype(int)]+=1
        if name=="split":
            assert max(owners)>1
        m=Model(55,True,panels=int((case/"panels").read_text()))
        crossing=np.any((m.P>0)&(np.floor(16*m.labels)!=np.floor(16*m.x[:,None])),axis=1)
        rows.extend(checks.tangent(case))
        data=np.loadtxt(case/"force-action.txt")
        for delta in np.unique(data[:,0]):
            _,k,x,f,age_term,fd=data[data[:,0]==delta].T
            assert np.array_equal(k,np.arange(48))
            masks={"all":k>=0}
            if crossing.any():
                masks["boundary"]=crossing
            if max(owners)>1:
                masks["split"]=owners>1
                if (crossing&(owners>1)).any():
                    masks["both"]=crossing&(owners>1)
            for group,mask in masks.items():
                i=np.argmax(abs(age_term)*mask)
                size=maximum(fd[mask])
                forces.append(dict(case=name,group=group,delta=delta,count=sum(mask),
                                   x_m=x[i],cut=i,owners=owners[i],action_Pa=f[i],
                                   age_term_Pa=age_term[i],FD_Pa=fd[i],
                                   relative=maximum((fd-f)[mask])/size,
                                   omitted=maximum((fd-f+age_term)[mask])/size))
    table(root/"measure/tangent.csv",rows)
    if (root/"simulator/split/cost").exists():
        joined=[r for r in forces if r["group"]=="both"]
        assert min(r["relative"] for r in joined)<1.e-8 and min(r["omitted"] for r in joined)>1.e-3
    table(root/"measure/forces.csv",forces)


def publication(root):
    cases=root/"simulator"
    pairs=[("clean","retry",[1]),("history","restart",[2]),("history","repartition",[2]),
           ("boundary","split",[1]),("joint25-new","resume",range(136,160)),
           ("joint25-new","repartition-fast",range(136,140))]
    summary=[]
    for a,b,steps in pairs:
        left,right=cases/a,cases/b
        if not (right/"cost").exists():
            continue
        serial=b in ("retry","restart","resume")
        for k in steps:
            fields=list(old.compare(left,right,k))
            inventory=lambda case:np.loadtxt(case/f"inventory-{k}.txt",dtype=np.longdouble)
            u,v=inventory(left),inventory(right)
            diff=maximum(u[:,1]+u[:,2]-(v[:,1]+v[:,2]))
            if serial:
                assert all(row["identical"] for row in fields)
                for file in (f"inventory-{k}.txt",f"native-{k}-0.txt",f"sections-{k}-0.txt"):
                    assert (left/file).read_bytes()==(right/file).read_bytes()
            assert all(row["outside"]==0 for row in fields if row["field"]!="trailing")
            summary.append(dict(first=a,second=b,step=k,identical=int(all(r["identical"] for r in fields)
                                                                       and np.array_equal(u,v)),
                                inventory_m=float(diff),outside=sum(r["outside"] for r in fields
                                                                    if r["field"]!="trailing"),
                                **{r["field"]:r["absolute"] for r in fields}))
    table(root/"measure/publication.csv",summary)
    if (cases/"match-new/cost").exists():
        records=[]
        for k in range(1,5):
            def extract(case):
                x,_,_,_,_,v,f,fe,_=read(case,"columns",k).T
                s,_,_,_,_,w,g=read(case,"stations",k).T
                theta=read(case,"ages",k).ravel()
                np.testing.assert_allclose(x,s,rtol=0,atol=5.e-16)
                return dict(v_um_s=1.e6*v,w_um_s=1.e6*w,force_MPa=f*1.e-6,
                            label_MPa=g*1.e-6,endpoint_MPa=fe*1.e-6,theta_s=theta)
            a,b=extract(cases/"match-old"),extract(cases/"match-new")
            rows=dict(step=k,**{key:maximum(a[key]-b[key]) for key in a},
                      coincident_um_s=maximum(b["v_um_s"]-b["w_um_s"]))
            records.append(rows)
        table(root/"measure/collocation.csv",records)


if __name__=="__main__":
    root=Path(sys.argv[1])
    out=root/"measure"
    if "controls" in sys.argv:
        performance(root)
        actions(root)
        publication(root)
    if "replay" in sys.argv:
        audits,solutions,deltas,series=[],[],[],[]
        for group in ("uniform","joint25","joint10"):
            for rule in ("old","new"):
                name=group+"-"+rule
                if (root/"simulator"/name/"time.txt").exists():
                    row,delta,audit,history=replay(root,name)
                    audits.append(audit)
                    solutions.append(row)
                    deltas.append(delta)
                    series.extend(history)
        table(out/"fields.csv",audits)
        table(out/"accuracy.csv",solutions)
        table(out/"replay.csv",deltas)
        compress(out/"endpoints.csv",series)
