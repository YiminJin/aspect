"""Read same-build ASPECT diagnostics and check the material transaction."""
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from reduced import D,knots,beta,size,nv,peak,table,r

columns = ("attempt parent end dt beta_mid beta_end ratio midpoint_norm endpoint_norm "
           "corrections solves halvings evaluations linear_error work area wide_error gate "
           "external initial_energy energy cumulative energy_error local rate inventory "
           "calls payload collective_s early_rounding_J_m").split()
cases = ("serial","clean","parallel","same","split","joined")


def binary128(buffer,offset):
    """Read little-endian IEEE binary128 with double output precision.
    Exact comparisons always use the untouched byte strings instead.
    """
    low,high = np.frombuffer(buffer,dtype="<u8",offset=offset).reshape(-1,2).T
    exponent = ((high>>48)&32767).astype(int)
    assert np.max(exponent)<32767
    frac = (high&((1<<48)-1)).astype(float)*2.**(-48)+low.astype(float)*2.**(-112)
    magnitude = np.ldexp((exponent!=0)+frac,np.maximum(1,exponent)-16383)
    return np.where(high>>63,-magnitude,magnitude)


def state(file):
    data = file.read_bytes()
    t,work,energy = np.frombuffer(data,"<f8",3)
    x = np.frombuffer(data,"<f8",size,24)
    values = binary128(data,24+8*size)
    age,slip,travel = values[:3*352].reshape(3,352)
    stress,shear,signed,absolute = values[3*352:].reshape(5184,4).T
    assert np.all(np.isfinite(x)) and np.min(age)>0 and np.all(absolute>=abs(signed))
    return SimpleNamespace(data=data,t=t,work=work,energy=energy,x=x,age=age,slip=slip,travel=travel,
                           stress=stress,shear=shear,signed=signed,absolute=absolute)


def fields(directory,j):
    raw = np.fromfile(directory/f"fields-{j}",dtype="<f8")
    assert np.all(np.isfinite(raw))
    z,correction,residual,endpoint = raw[:4*size].reshape(4,size)
    v,f,T,d,c,g,de,reaction,slope = raw[4*size:].reshape(9,352)
    return SimpleNamespace(raw=raw,z=z,correction=correction,residual=residual,endpoint=endpoint,
                           v=v,f=f,T=T,d=d,c=c,g=g,de=de,reaction=reaction,slope=slope)


def events(directory):
    decisions = np.loadtxt(directory/"decisions.txt",ndmin=2)
    summary = np.loadtxt(directory/"balance.txt",ndmin=2)
    assert len(summary)==len(decisions)
    for proposal,row in zip(decisions,summary):
        j,step,start,end,dt,speed,ratio,next_dt,veto = proposal
        event = dict(zip(columns,row,strict=True))
        assert event["attempt"]==j and event["parent"]==start and event["end"]==end
        assert abs(end-start-dt)<1.e-16 and end<=knots[knots>start][0]
        assert veto==(ratio>.25) and event["ratio"]==ratio
        assert abs(event["beta_mid"]-1.e6*beta(end-.5*dt))<1.e-4
        assert abs(event["beta_end"]-1.e6*beta(end))<1.e-4
        event.update(step=step,peak_m_s=speed,next_dt=next_dt,veto=veto)
        yield SimpleNamespace(**event)


def compare_runs(root):
    out = root/"measure"
    all_steps,checks,timers,derivatives,newton = [],[],[],[],[]
    baseline = root/"serial"
    reference = list(events(baseline))
    assert [a.attempt for a in reference if a.veto]==[9] and len(reference)==16
    assert reference[0].dt==D and reference[-1].end==knots[-1]
    # Record one fixed physical location, including both hold attempts.
    layout = np.fromfile(baseline/"layout.bin").reshape(-1,6)
    cut = np.argmax(abs(fields(baseline,9).v))
    samples = np.flatnonzero(layout[:,0]==cut)
    sample = samples[np.argmin(abs(layout[samples,4]))]
    history = []
    for name in cases:
        case = root/name
        seq = list(events(case))
        source = {"same":"serial","split":"serial","joined":"parallel"}.get(name)
        origin = (root/source/"accepted-8").read_bytes() if source else None
        expected = reference[8:] if source else reference
        if name=="clean":
            expected = [a for a in reference if not a.veto]
        assert len(expected)==len(seq)
        assert (case/"layout.bin").read_bytes()==(baseline/"layout.bin").read_bytes()
        log = (case/"run.log").read_text()
        assert "Termination requested by criterion: end time" in log
        assert log.count("Repeating the current time step")==sum(a.veto for a in seq)
        ranks,wall,code = np.loadtxt(case/"cost")
        rank_usage = np.array([[float(v) for v in s.split()[1:]] for s in log.splitlines()
                               if s.startswith("13B-rank ")])
        split,nnz = np.loadtxt(case/"mesh.txt",max_rows=1)
        assert code==0 and len(rank_usage)==ranks and (split>0)==(ranks==2)
        communication = np.loadtxt(case/"communication.txt",ndmin=2)[-1]
        timers.append(dict(case=name,ranks=ranks,seconds=wall,cpu=rank_usage[:,1:3].sum(),
                           max_MiB=rank_usage[:,3].max()/1024,split=split,nnz=nnz,
                           accepted=sum(not a.veto for a in seq),rejected=sum(a.veto for a in seq),
                           solves=sum(a.solves for a in seq),halvings=sum(a.halvings for a in seq),
                           evaluations=sum(a.evaluations for a in seq),calls=communication[1],
                           bytes=communication[2],root_s=communication[3],max_s=max(communication[3:])))
        for j,(a,b) in enumerate(zip(seq,expected),1):
            assert a.attempt==j and a.step==b.step and a.veto==b.veto
            parent = state(case/f"parent-{j}")
            child = state(case/f"candidate-{j}")
            trial = fields(case,j)
            if origin is not None:
                assert parent.data==origin,(name,j)
            else:
                assert parent.data==(baseline/"parent-1").read_bytes()
                assert parent.t==parent.energy==parent.work==0 and peak(parent.x)==0
                assert peak(parent.travel)==peak(parent.slip)==peak(parent.absolute)==0
                assert peak(parent.stress-r.prestress)==0
                assert peak(parent.shear-r.H*r.prestress/r.G)<1.e-16
            if name=="serial":
                history.append(dict(attempt=j,veto=a.veto,end_s=a.end,cut=cut,s_m=layout[sample,2],
                                    sample=sample,r_m=layout[sample,4],v_m_s=trial.v[cut],f_Pa=trial.f[cut],
                                    parent_age_s=parent.age[cut],mid_age_s=trial.T[cut],age_s=child.age[cut],
                                    reaction_Pa=trial.reaction[cut],slip_m=child.slip[cut],travel_m=child.travel[cut],
                                    stress_Pa=child.stress[sample],shear=child.shear[sample],
                                    signed=child.signed[sample],absolute=child.absolute[sample]))
            assert parent.t==a.parent and child.t==a.end
            assert parent.energy==a.initial_energy and child.energy==a.energy
            assert child.work==a.cumulative and child.work==parent.work+a.work
            assert abs(a.dt*1.e6*peak(trial.v)-a.ratio)<1.e-14
            assert abs(a.peak_m_s-peak(trial.v))<1.e-16
            assert np.all(trial.T>0) and np.all(trial.c>0)
            assert a.corrections==a.solves and a.work>=0
            assert a.midpoint_norm<=1.e-13 and a.endpoint_norm<2.e-12 and a.linear_error<=8.e-13
            assert a.local<1.e-14 and abs(a.work-a.area)<=a.gate and abs(a.energy_error)<1.e-5
            start = a.parent if a.veto else a.end
            factor = np.clip(.85*.25/a.ratio if a.ratio else 1.35,.1,1.35)
            limit = min(D,a.dt*factor)
            if start<knots[-1]:
                limit = min(limit,knots[knots>start][0]-start)
            if name=="clean" and a.end==8*D:
                limit = reference[8].next_dt
            assert abs(a.next_dt-limit)<1.e-16
            if j<len(seq):
                assert abs(seq[j].dt-a.next_dt)<1.e-16
            published = case/f"accepted-{j}"
            if a.veto:
                assert not published.exists()
                origin = parent.data
            else:
                assert published.read_bytes()==child.data
                origin = child.data
            all_steps.append(dict(case=name,**vars(a),min_age=child.age.min(),peak_slip=peak(child.slip),
                                  travel=peak(child.travel),max_stress=peak(child.stress),
                                  max_shear=peak(child.shear),max_native_travel=peak(child.absolute)))
            i = int(b.attempt)
            other = state(baseline/f"candidate-{i}")
            other_trial = fields(baseline,i)
            row = dict(case=name,attempt=j,serial=i,step=a.step,veto=a.veto,dt_s=abs(a.dt-b.dt),
                       time_s=abs(a.end-b.end),parent_sha256=sha256(parent.data).hexdigest(),
                       candidate_sha256=sha256(child.data).hexdigest(),same_candidate=int(child.data==other.data),
                       same_trial=int(trial.raw.tobytes()==other_trial.raw.tobytes()),
                       displacement_m=peak(child.x[:nv]-other.x[:nv]),
                       pressure_scaled=peak(child.x[nv:]-other.x[nv:]),
                       f_Pa=peak(trial.f-other_trial.f),v_m_s=peak(trial.v-other_trial.v),
                       work_J_m=abs(child.work-other.work))
            for field in ("age","slip","travel","stress","shear","signed","absolute"):
                row[field] = peak(getattr(child,field)-getattr(other,field))
            if name in ("clean","same"):
                assert row["same_candidate"] and row["same_trial"],(name,j,row)
            assert row["time_s"]<1.e-14 and row["displacement_m"]<1.e-12 and row["pressure_scaled"]<3.e-11
            assert max(row[q] for q in ("slip","travel","signed","absolute","shear"))<1.e-12
            assert max(row["f_Pa"],row["stress"])<1 and max(row["v_m_s"],row["age"],row["work_J_m"])<1.e-7
            checks.append(row)
        if name!="clean":
            for row in np.loadtxt(case/"derivative.txt"):
                keys = "attempt other_owner eps scale error omit_age force_error symmetry dv df rel_slope dT rel_speed_slope"
                derivatives.append(dict(case=name,**dict(zip(keys.split(),row,strict=True))))
        for row in np.loadtxt(case/"newton.txt"):
            newton.append(dict(case=name,**dict(zip("attempt solve nonlinear direction linear".split(),row))))
    for case in ("serial","parallel"):
        for group in (0,1):
            rows = [a for a in derivatives if a["case"]==case and a["other_owner"]==group]
            assert min(max(a["error"],a["force_error"]) for a in rows)<1.e-8
            assert min(a["omit_age"] for a in rows)>(.001 if group else .0001)
    broken = root/"corrupt"
    event = dict(zip(columns,np.loadtxt(broken/"balance.txt")[-1],strict=True))
    assert abs(event["area"]-event["work"])>event["gate"] and not (broken/"accepted-9").exists()
    assert "Signed area and line work differ" in (broken/"run.log").read_text()
    assert (broken/"accepted-8").read_bytes()==(baseline/"accepted-8").read_bytes()
    for name,data in [("history",history),("attempts",all_steps),("transactions",checks),("cost",timers),
                      ("derivatives",derivatives),("newton",newton),("corrupt",[event])]:
        table(out/(name+".csv"),data)


if __name__=="__main__":
    import sys
    compare_runs(Path(sys.argv[1]))
