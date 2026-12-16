"""Check exported fields against independent weak rows and work identities."""
import argparse
from pathlib import Path
import numpy as np

from damage_reference import (G, Problem, State, age, density, direct_effect, duration, ell, filename,
                              inverse, last_load, magnitude, modulus, peak, penalty, wide, write)
from strip_records import Records


def frames(s, path):
    sizes = [s.wall-s.ns,len(s.initial),len(s.initial)]+[s.ns]*5+[len(s.d0)]*3
    data = np.fromfile(path).reshape(-1,sum(sizes))
    assert np.isfinite(data).all()
    for frame in data:
        mechanics,b,rows,f,v,theta,slip,travel,t,A,absolute = np.split(frame,np.cumsum(sizes)[:-1])
        yield State(np.r_[mechanics,f/G],b,theta,slip,travel,absolute),rows,v,t,A


def crack_energy(s,b):
    """Integrate the absolute AT1 energy by traces, without the assembled rows."""
    o = s.op
    d = (s.initial+b).reshape(o.ny,o.nx,3,3)
    def rule(axis):
        z = (1+axis.z)/2
        return np.stack(((1-z)**2,2*z*(1-z),z*z),axis=1), \
               2*np.stack((z-1,1-2*z,z),axis=1)/axis.h
    Y,Yr = rule(o.y)
    X,Xs = rule(o.x)
    dr = Yr@d@X.T
    ds = Y@d@Xs.T
    w = np.outer(o.y.w[:4],o.x.w[:8])
    volume = np.sum((Y@d@X.T+ell**2*(dr*dr+ds*ds))*w)
    def faces(values,h,shape,weights):
        minus,plus = values[:-1],values[1:]
        jump = (minus[...,-1,:]-plus[...,0,:])@shape.T
        slopes = (minus[...,-1,:]-minus[...,-2,:]+plus[...,1,:]-plus[...,0,:])@shape.T
        return ell**2*np.sum((penalty*jump**2-2*slopes*jump)*weights)/h
    horizontal = faces(d,o.y.h,X,o.ds[:8])
    vertical = faces(d.transpose(1,0,3,2),o.x.h,Y,o.dr[:4])
    return density*np.array([volume,horizontal,vertical])


def energy(s,state,t,A,base):
    """Evaluate storage from measured t,A with independent pressure-free bulk work."""
    u = state.x[:s.nu]
    shear = s.op.gamma@u
    tau = t.astype(wide)-np.tile(state.x[-s.ns:]*G,len(s.op.dr))
    w = s.op.w
    bulk = G/2*u@(s.op.K0@u)+w@(s.t0*shear+(t.astype(wide)**2-(s.t0+modulus*shear)**2)/(2*modulus))
    spring = w@(A*tau-s.A0*s.t0)/2
    volume,normal,strike = crack_energy(s,state.b)-base
    return np.array([bulk,spring,volume,normal,strike])


def station_sums(s,values):
    return s.op.ds@values


def state_differences(s,computed,reference,hold):
    state,rows,v,t,A = computed
    other,r,u,stress,shear = reference
    dx = state.x-other.x
    def relative(x,y):
        if hold:
            assert peak(x)<1.e-42
            return ""
        if peak(y)==0:
            assert peak(x)==0
            return ""
        assert np.all(x*y>0)
        return peak((x-y)/y)
    errors = dict(u_m=peak(dx[:s.nu]),p_Pa=G*peak(dx[s.nu:-s.ns]),f_Pa=G*peak(dx[-s.ns:]),
                  b=peak(state.b-other.b),row_J_m=peak(rows-r),t_Pa=peak(t-stress),A=peak(A-shear),
                  age_s=peak(state.age-other.age),variation=peak(state.absolute-other.absolute),
                  rate_m_s=peak(v-u),slip_m=peak(state.slip-other.slip),travel_m=peak(state.travel-other.travel),
                  rate_relative=relative(v,u),slip_relative=relative(state.slip,other.slip),
                  travel_relative=relative(state.travel,other.travel))
    return errors


def state_errors(s,computed,reference,hold):
    errors = state_differences(s,computed,reference,hold)
    assert errors["u_m"]<1.e-14 and max(errors[k] for k in ("p_Pa","f_Pa","t_Pa"))<1.e-4,errors
    assert errors["b"]<1.e-11 and errors["row_J_m"]<s.tol and errors["age_s"]<1.e-14,errors
    assert max(errors["A"],errors["variation"])<1.e-13,errors
    assert all(errors[k]<1.e-7 for k in errors if k.endswith("relative") and errors[k]!=""),errors
    assert np.array_equal(computed[0].b>1.e-12,reference[0].b>1.e-12)
    return errors


def frozen(s,root,source,run):
    n = s.op.nx
    ref = np.load(source/f"frozen{n}.npz")
    x = ref["x"]
    state,rows,_,t,A = next(frames(s,run/f"{n}-frozen-1.bin"))
    saved = Records(root/"controls"/("fine" if n==16 else "frozen"),n,4*n)
    fields,points = saved.frame(1)
    u,p = saved.solution(fields,s.op.free)
    traction = saved.cuts[1,:,11]
    _,weak = s.obs.rows(points[:,:,6],traction)
    weak = weak.reshape(s.op.ny,3,n,3).transpose(0,2,1,3).ravel()
    errors = dict(nx=n,below=int(sum(rows[s.admissible]<-1.e-6*s.scale)),
                  min_scaled=min(rows[s.admissible])/s.scale,
                  ordinary_row=peak(ref["rows"]-weak),driver_row=peak(ref["rows"]-rows),
                  ordinary_u=peak(u-x[:s.nu]),ordinary_p=G*peak(p-x[s.nu:-s.ns]),
                  ordinary_f=peak(traction-G*x[-s.ns:]),driver_f=peak(G*(state.x-x)[-s.ns:]),
                  driver_u=peak((state.x-x)[:s.nu]),driver_p=peak(G*(state.x-x)[s.nu:-s.ns]),
                  t_Pa=peak(t-points[:,:,6].ravel()),A=peak(A-points[:,:,7].ravel()))
    assert max(errors[k] for k in ["ordinary_row","driver_row"])<s.tol,errors
    assert max(errors[k] for k in ["ordinary_p","driver_p","ordinary_f","driver_f","t_Pa"])<1.e-4,errors
    assert max(errors[k] for k in ["ordinary_u","driver_u","A"])<1.e-14,errors
    assert peak(state.b)==0 and errors["below"]=={8:336,16:1264}[n]
    return errors,ref


def hold_reaction(path):
    """Keep the cancellation in the transfer inventory in decimal arithmetic."""
    from decimal import Decimal, localcontext
    with localcontext() as context:
        context.prec = 60
        lines = iter(path.read_text().splitlines())
        cells,order = map(int,next(lines).split())
        _,_,G,m,*_ = map(Decimal,next(lines).split())
        rule = [tuple(map(Decimal,next(lines).split())) for _ in range(order)]
        compliance = inventory = Decimal(0)
        for _ in range(cells):
            left,center,right = map(Decimal,next(lines).split()[3:])
            for xi,dr in rule:
                t,A,_ = map(Decimal,next(lines).split()[2:])
                d = (left*(1-xi)**2+2*center*(1-xi**2)+right*(1+xi)**2)/4
                H = m*d*(1+d)/(1-d)**2
                inventory += dr*(H*t/G-A)/(1+H)
                compliance += dr*H/(1+H)/G
        return float(inventory/compliance)


def stage(s,old,lower,computed,reference,load,dt,mode,midpoint,mid_rate,prior,base):
    state,rows,v,t,A = computed
    a = direct_effect[mode]
    state.load = load
    elapsed = dt/2 if midpoint else dt
    rate = v if midpoint else mid_rate
    du = elapsed*rate
    h = elapsed if midpoint else 0.
    f = G*state.x[-s.ns:]
    rm,rd,predicted,_ = s.rows(state.x,state.b,load,old,a,h,old.slip+du)
    if not midpoint and a:
        predicted = inverse(a,f,state.age,0.)[0]
    theta = age(old.age,rate,elapsed) if a else old.age
    assert peak(theta-state.age)<1.e-14 and min(theta)>0
    assert peak(predicted-v)<=1.e-12*peak(v)+1.e-53,(peak(predicted-v),peak(v))
    assert peak(state.slip-old.slip-du)<=1.e-14*peak(state.travel)+1.e-60
    assert peak(state.travel-old.travel-abs(du))<=1.e-14*peak(state.travel)+1.e-60
    assert np.all(state.travel>=abs(state.slip)) and np.all(state.absolute>=prior[0].absolute)
    assert peak(state.absolute-prior[0].absolute-abs(A-prior[4]))<1.e-16
    assert min(state.b-lower)>=0 and max(s.initial+state.b)<1 and peak(state.b[~s.admissible])==0
    moving = s.admissible & (state.b>lower)
    fixed = s.admissible & ~moving
    fields = s.fields(state.x,state.b)
    H = fields["H"]
    assert peak(A-fields["A"])<1.e-14 and peak(t-fields["t"])<1.e-4
    # Test the exported stress itself, independently of reconstructing it
    # from the unknowns. The intact-point derivative is not zero.
    d = s.d0+s.N@state.b
    tau = (t.reshape(-1,s.ns)-f).ravel()
    drive = magnitude*(1+3*d)/(1-d)**3*tau**2/(2*modulus)
    observed = s.surface0+s.L@state.b-s.N.T@(s.op.w*drive)
    gamma = s.op.gamma@state.x[:s.nu]
    momentum = (s.K@state.x-load*s.load)[:s.nu]+s.op.gamma.T@(s.op.w*(t/modulus-gamma))
    assert max(peak(rows-rd),peak(rows-observed))<s.tol
    assert max(peak(momentum),peak(rm))<1.e-13
    violation = max(0,-min(rd[fixed]),peak(rd[moving]) if moving.any() else 0)
    projected = peak(np.minimum((state.b-lower)[s.admissible],rd[s.admissible]/s.scale))
    assert violation<s.tol and projected<5.e-10,(violation,projected)
    slip_error = peak(s.integrate(A-s.A0)-state.slip)
    assert slip_error<1.e-15
    measured = energy(s,state,t,A,base)
    expected = np.array([fields["bulk"],fields["spring"],fields["surface"]])
    assert peak(expected-np.r_[measured[:2],sum(measured[2:])])<1.e-9
    ref = s.fields(reference[0].x,reference[0].b)
    difference = peak(expected-np.array([ref[k] for k in ("bulk","spring","surface")]))
    assert difference<1.e-9,difference
    if mode.startswith("hold"):
        assert peak(state.b)==peak(state.x[:-s.ns])==0 and peak(f)<1.e-6
        assert peak(state.absolute)<1.e-15 and peak(measured)<1.e-9
    metrics = dict(time_s=load/last_load*duration if not mode.startswith("hold") else elapsed,load=load,
                   mechanics=peak(momentum),continuity=peak(rm[s.nu:-s.ns]),compatibility_m=slip_error,
                   moving_rows=int(moving.sum()),moving_J_m=peak(rd[moving]) if moving.any() else 0.,
                   min_lower_J_m=min(rd[fixed]),max_lower_J_m=max(rd[fixed]),outer_J_m=peak(rd[~s.admissible]),
                   projected=projected,peak_b=max(state.b),point_increment=peak(s.N@state.b),
                   virgin_rows=int(sum((state.b>0)&(s.initial==0))),f_Pa=peak(f),v_m_s=peak(v),min_v_m_s=min(v),
                   age_s=min(state.age),slip_m=peak(state.slip),travel_m=peak(state.travel),
                   local_change_m=peak(s.integrate(abs(A-s.A0))),variation_m=peak(s.integrate(state.absolute)),
                   bound=peak(s.integrate(H))*7.e11/G,bulk=measured[0],spring=measured[1],
                   surface=sum(measured[2:]),normal_faces=measured[3],strike_faces=measured[4])
    compare = state_errors(s,computed,reference,mode.startswith("hold"))
    compare["measured_row_J_m"] = peak(rows-observed)
    compare["storage_J_m"] = difference
    return metrics,compare,measured,fields


def work(s,previous,mid,end,old_energy,new_energy,dt):
    old,_,_,t0,A0 = previous
    now,_,_,t,A = end
    f0,fe = [p.x[-s.ns:]*G for p in (old,now)]
    fm = .5*(f0+fe) if mid is None else mid[0].x[-s.ns:]*G
    du = np.zeros(s.ns) if mid is None else dt*mid[2]
    applied = .5*G*(old.load+now.load)*(s.load@(now.x-old.x))
    friction = station_sums(s,fm*du)
    average = station_sums(s,(.5*(f0+fe)-fm)*du)
    H0,H = [s.H(s.d0+s.N@p.b) for p in (old,now)]
    tau0,tau = [(z.reshape(-1,s.ns)-force).ravel() for z,force in ((t0,f0),(t,fe))]
    mixed = s.op.w@(tau0*tau*(H-H0))/(2*modulus)
    increase = new_energy-old_energy
    lhs = applied-sum(increase)-friction
    rhs = average+mixed-sum(increase[2:])
    assert abs(lhs-rhs)<1.e-9 and friction>=0,(lhs,rhs,applied)
    # Distinguish local redistribution from the signed cut integral.
    change = A-A0
    omitted = (H/(1+H)-H0/(1+H0))*(1+H0)*tau0/modulus
    result = dict(W=applied,delta_bulk=increase[0],delta_spring=increase[1],delta_surface=sum(increase[2:]),
                  friction=friction,force_term=average,mixed=mixed,rhs=rhs,defect=lhs,identity=lhs-rhs,
                  positive_m=peak(s.integrate(np.maximum(change,0.))),
                  negative_m=-peak(s.integrate(np.minimum(change,0.))),
                  omitted_m=peak(s.integrate(omitted)),reflection_f_Pa=peak(fe+f0-2*fm),
                  reflection_t_Pa=0.,reflection_A=0.,mid_limit=peak(du)*1.e6,end_limit=0.)
    if mid is not None:
        result.update(reflection_t_Pa=peak(t+t0-2*mid[3]),reflection_A=peak(A+A0-2*mid[4]),
                      end_limit=peak(dt*end[2])*1.e6)
    return result


def assess(s,jobs,source,fixed,mode,parts,tables):
    n = s.op.nx
    folder = jobs/f"{n}-{'strength' if mode=='locked' else mode}"
    name = filename(n,mode,parts)+".bin"
    expected = list(frames(s,source/name))
    computed = list(frames(s,folder/name))
    stages = 1 if mode=="locked" else 2
    assert len(expected)==len(computed)==parts*stages
    initial = s.parent()
    base = crack_energy(s,initial.b)
    old_energy = np.zeros(5,wide)
    dt = duration/parts
    previous = (initial,None,None,s.t0,s.A0)
    ledger = []
    comparisons = []
    trials = []
    key = dict(nx=n,mode=mode,parts=parts)
    for k in range(parts):
        old = previous[0]
        prior = previous
        mid = None
        rate = np.zeros(s.ns)
        for j in range(stages):
            middle = j+1<stages
            load = 0. if mode.startswith("hold") else last_load*(k+(j+1)/stages)/parts
            index = k*stages+j
            current = computed[index]
            metrics,comparison,measured,fields = stage(s,old,prior[0].b,current,expected[index],load,dt,
                                                       mode,middle,rate,prior,base)
            label = dict(**key,step=k+1,stage="m" if middle else "e")
            trials.append(dict(**label,**metrics))
            comparisons.append(comparison)
            if middle:
                mid = prior = current
                rate = current[2]

        balance = work(s,previous,mid,current,old_energy,measured,dt)
        ledger.append(dict(**key,step=k+1,**balance))
        previous,old_energy = current,measured
    state,rows,_,t,A = current
    potential = sum(measured)-fixed["energy"]-G*state.load*(s.load@(state.x-fixed["x"]))
    if not mode.startswith("hold"):
        moving = state.b>1.e-12
        assert moving.sum()=={8:432,16:1824}[n]
        assert peak(state.b[s.initial==0])==0
        assert abs(peak(state.b)-{8:.000602739,16:.000597346}[n])<5.e-10
        assert abs(metrics["f_Pa"]-{8:917830,16:919677}[n])<.5
        assert abs(potential+{8:.00323780,16:.00318997}[n])<5.e-9
        if mid is not None and parts==1:
            assert balance["reflection_t_Pa"]>1 and balance["reflection_A"]>1.e-10
            assert balance["omitted_m"]>1.e-9
    totals = dict(**key,peak_b=metrics["peak_b"],moving=metrics["moving_rows"],f_Pa=metrics["f_Pa"],
                  potential_J_m=potential if not mode.startswith("hold") else 0.,
                  midpoint_m_s=peak(rate),diagnostic_m_s=metrics["v_m_s"],age_s=metrics["age_s"],
                  slip_m=metrics["slip_m"],travel_m=metrics["travel_m"],variation_m=metrics["variation_m"],
                  W=sum(row["W"] for row in ledger),energy=sum(measured),
                  friction=sum(row["friction"] for row in ledger),defect=sum(row["defect"] for row in ledger),
                  identity=max(abs(row["identity"]) for row in ledger),
                  cumulative_identity=sum(row["identity"] for row in ledger))
    assert abs(totals["cumulative_identity"])<1.e-9
    tables["paths"].append(totals)
    tables["errors"].append(dict(**key,**{k:max(r[k] for r in comparisons) for k in comparisons[0]}))
    tables["stages"].extend(trials)
    tables["work"].extend(ledger)
    print(n,mode,parts,*[f"{float(totals[k]):.6g}" for k in ("peak_b","defect","identity","slip_m")],flush=True)
    return computed


def potential_test(s,frame):
    """Perturb a partially released state at fixed u and fixed integrated U."""
    state = frame[0]
    z = s.z0+s.op.gamma@state.x[:s.nu]
    base = crack_energy(s,s.parent().b)
    def trial(coefficient):
        b = coefficient*state.b
        H = s.H(s.d0+s.N@b)
        F = H/(1+H)
        x = state.x.copy()
        x[-s.ns:] = s.integrate(F*z-s.A0)/s.integrate(F)
        trial_state = State(x,b,state.age,state.slip,state.travel,state.absolute)
        fields = s.fields(x,b)
        assert peak(s.integrate(fields["A"]-s.A0))<1.e-15
        return sum(energy(s,trial_state,fields["t"],fields["A"],base)),trial_state
    _,at = trial(.5)
    R = s.rows(at.x,at.b,last_load,s.parent(),0.,0.,s.parent().slip)[1]
    derivative = R@state.b
    assert derivative<0
    tests = []
    for h in (.1,.01,.001):
        numerical = (trial(.5+h)[0]-trial(.5-h)[0])/(2*h)
        tests.append(dict(nx=s.op.nx,step=h,weak_J_m=derivative,fd_J_m=numerical,
                          relative=abs(numerical/derivative-1)))
    assert min(row["relative"] for row in tests)<1.e-6,tests
    return tests


def spatial_data(s,locked,unchanged,weak,tables):
    n = s.op.nx
    nx,ny = n,4*n
    state,_,_,t,A = locked
    d = (s.N@state.b).reshape(-1,s.ns)
    shape = (ny,nx,3,3)
    old = unchanged["rows"].reshape(shape)
    # Use physical cell means. No sampling of a DG jump from a chosen side.
    for j,i in np.ndindex(ny,nx):
        tables["map"].append(dict(nx=n,x=(i+.5)*s.op.x.h,y=(j+.5)*s.op.y.h-.25,
                                  frozen=min(old[j,i].ravel())/s.scale,
                                  mean=state.b.reshape(shape)[j,i].mean()))
    # Same material station as the supplied plot, immediately right of x=.5.
    cut = s.ns//2
    local = (A-s.A0).reshape(-1,s.ns)[:,cut]
    for j,r in enumerate(s.op.r):
        tables["cut"].append(dict(nx=n,x=s.op.s[cut]+.5,r=r,dr=s.op.dr[j],damage=d[j,cut],
                                  shear=local[j],contribution_m=local[j]*s.op.dr[j]))
    for j,x in enumerate(s.op.s+.5):
        tables["profile"].append(dict(nx=n,x=x,ds=s.op.ds[j],force_Pa=G*state.x[-s.ns+j],
                                      redistribution_m=s.integrate(abs(A-s.A0))[j],
                                      midpoint_rate=weak[0][2][j],endpoint_rate=weak[1][2][j]))
    # Intact squared stress must enter the weak row even when H=0.
    _,_,_,_,tau,Hp,_ = s.local(state.x,state.b)
    intact = (s.d0+s.N@state.b)==0
    missing = s.N.T@(s.op.w*Hp*tau**2*intact/(2*modulus))
    assert peak(missing)>1.e-6
    coefficients = state.b>1.e-12
    tables["release"].append(dict(nx=n,new=int(np.sum(coefficients&(unchanged["rows"]>=-1.e-6*s.scale))),
                                  zeros=int(np.sum((s.initial==0)&s.admissible)),max_intact_error=peak(missing),
                                  zero_released=int(sum(coefficients&(s.initial==0))),
                                  peak_point=peak(d),peak_damage=max(s.initial+state.b)))


def refinement(n,paths,tables):
    # Static path comparisons at the same load. This tests path dependence
    # separately from the cumulative midpoint quadrature of tiny slip.
    common = paths["locked",8]
    for mode in ("locked","strength","weak"):
        records = [row for row in tables["paths"] if row["nx"]==n and row["mode"]==mode]
        defect = np.abs([r["defect"] for r in records])
        assert np.all((defect[:-1]/defect[1:]>3.9)&(defect[:-1]/defect[1:]<4.1)),defect
        for parts in (1,2,4,8):
            stages = paths[mode,parts]
            endpoints = stages if mode=="locked" else stages[1::2]
            # Include midpoints whenever their loads lie on the static grid.
            aligned = stages if len(stages)<=len(common) else endpoints
            stride = len(common)//len(aligned)
            diff = [(p[0],q[0]) for p,q in zip(aligned,common[stride-1::stride],strict=True)]
            damage = max(peak(p.b-q.b) for p,q in diff)
            mechanical = max(peak(p.x[:-8*n]-q.x[:-8*n]) for p,q in diff)
            reaction = G*max(peak(p.x[-8*n:]-q.x[-8*n:]) for p,q in diff)
            assert damage<1.e-11 and mechanical<1.e-12 and reaction<1.e-4
            relative = 0.
            if mode!="locked":
                finest = paths[mode,8][-1][0].slip
                relative = peak(endpoints[-1][0].slip-finest)/peak(finest)
                if parts>1:
                    assert relative<last
                last = relative
            tables["refinement"].append(dict(nx=n,mode=mode,parts=parts,matched=len(diff),b_vs_locked=damage,
                                              f_vs_locked_Pa=reaction,slip_vs_8=relative))


def solver_history(jobs,n,tables):
    import filecmp
    import re
    for group in ["strength","weak","hold","hold_strength"]:
        run = jobs/f"{n}-{group}"
        log = (run/"run.log").read_text()
        elapsed,rss = np.loadtxt(run/"cost")
        residuals = re.findall(r"final condensed free residual ([^,]+), residual polishes (\d+)",log)
        stages = (run/"iterations.csv").read_text().splitlines()
        count = 0
        for line in stages:
            label,number,solves,*rest = line.split(",")
            count += int(solves)
            tables["iterations"].append(dict(label=f"{n}-{label}" if label.startswith("reject") else label,
                                              corrections=int(number),solves=int(solves),mechanics=rest[0],
                                              kkt_J_m=rest[1],projected=rest[2],compatibility_m=rest[3],
                                              bound=rest[4],seconds=rest[5]))
        assert len(residuals)>=count
        delivered = max(float(v) for v,_ in residuals)
        assert delivered<=8.e-13
        tables["cost"].append(dict(nx=n,group=group,elapsed_s=elapsed,child_high_water_KiB=rss,
                                   private_solves=count,frozen_solves=len(residuals)-count,
                                   polishes=sum(int(i) for _,i in residuals),max_final_relative=delivered))
        if group=="weak":
            assert "Rejected private trial: Singular fully damaged coefficient." in log
            assert filecmp.cmp(run/f"{n}-weak-2.bin",run/f"{n}-retry-2.bin",shallow=False)
        if not group.startswith("hold"):
            for line in (run/"derivatives.csv").read_text().splitlines():
                label,field,step,mechanics,damage,force = line.split(",")
                assert max(float(v) for v in (mechanics,damage,force))<2.e-7
                tables["derivatives"].append(dict(label=label,direction=field,epsilon=step,
                                                   mechanics=mechanics,damage=damage,force=force))


def verify(root,output):
    import csv
    tables = {k:[] for k in ("iterations","cost","derivatives","paths","stages","work","refinement","errors",
                             "frozen","map","cut","profile","potential","release","reference")}
    jobs,source = root/"jobs",root/"sweep/reference"
    output.mkdir(parents=True,exist_ok=True)
    for n in [8,16]:
        s = Problem(root/"input",n,n//2)
        solver_history(jobs,n,tables)
        transfer = hold_reaction(root/"input"/f"{n//2}.strip")
        control,unchanged = frozen(s,root,source,jobs/f"{n}-strength")
        tables["frozen"].append(control)
        paths = {}
        for mode in direct_effect:
            for parts in ([1] if mode.startswith("hold") else [1,2,4,8]):
                paths[mode,parts] = assess(s,jobs,source,unchanged,mode,parts,tables)
                if mode.startswith("hold"):
                    for state,_,v,_,_ in paths[mode,parts]:
                        assert peak(G*state.x[-s.ns:]-transfer)<1.e-16
                        diagnostic,_ = inverse(direct_effect[mode],np.full(s.ns,transfer),state.age,0.)
                        assert peak(v/diagnostic-1)<1.e-6
        refinement(n,paths,tables)
        locked = paths["locked",1][0]
        spatial_data(s,locked,unchanged,paths["weak",1],tables)
        tables["potential"].extend(potential_test(s,locked))
        with (source/f"cost{n}-locked.csv").open() as handle:
            reference = list(csv.DictReader(handle))
        if not any(r["mode"]=="hold_strength" for r in reference):
            with (source/f"cost{n}-hold_strength.csv").open() as handle:
                reference.extend(csv.DictReader(handle))
        assert len(reference)==len(paths)
        tables["reference"].extend(reference)
    assert len(tables["derivatives"])==60
    for name,table in tables.items():
        def rounded(row):
            return {k:f"{v:.12g}" if isinstance(v,(float,np.floating)) else v for k,v in row.items()}
        write(output/f"{name}.csv",list(map(rounded,table)))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    verify(args.root,args.output)
