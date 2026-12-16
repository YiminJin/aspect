"""Audit original rows, energy, history, and agreement on ASPECT clocks."""
from pathlib import Path
import sys
import re
from decimal import Decimal, localcontext
import numpy as np
from run import failures
from mixed import D, G, Strip, Law, ref, peak, beta
from reversal import write
from strip_records import Records, compare
from obstacle import Obstacle

cases = {f"{base}{k}":(8,4,a,k) for k in (4,8,16)
         for base,a in [("coarse",.0137),("weak",.009)]}
cases.update(fine16=(16,8,.0137,16),weakFine=(16,8,.009,16),
             short=(8,4,.009,1),flagged=(8,4,.009,1),
             hold=(8,4,.0137,4),fineHold=(16,8,.0137,4),clean=(8,4,.0137,4),retry=(8,4,.0137,4))


def reference_rows(op,u,p,stress,load):
    # Use measured stress, not a condensed or fitted traction, and
    # reinsert the deleted pressure test by partition of unity.
    gamma = op.gamma@u
    correction = op.gamma.T@(op.w*(stress.ravel()/G-gamma))
    momentum = op.K0@u+op.C.T@p+correction-op.load[:len(u)]*load
    continuity = op.C@u
    return np.r_[momentum,continuity],np.linalg.norm(momentum),peak(np.r_[continuity,-sum(continuity)])


def storage(op,u,gamma,t,A):
    w = op.w.reshape(t.shape)
    t0 = op.t[:,None]
    bulk = G/2*u@(op.K0@u)+np.sum(w*(t0*gamma+(t**2-(t0+G*gamma)**2)/(2*G)))
    reciprocal = np.divide(1-op.F,op.F,out=np.zeros_like(op.F),where=op.F>0)
    spring = G/2*np.sum(w*reciprocal[:,None]*(A**2-op.A[:,None]**2))
    return bulk,spring


def effort(folder):
    log = (folder/"run.log").read_text()
    steps = re.findall(r"directions=(\d+) prescribed_solves=(\d+).*?backtracks=(\d+)",log)
    totals = np.array(steps,int).sum(axis=0)
    factorizations = sum(map(int,re.findall(r"UMFPACK factorizations (\d+)",log)))
    polishes = sum(map(int,re.findall(r"residual polishes (\d+)",log)))
    full = sum(map(int,re.findall(r"prescribed solves (\d+)",log)))
    residuals = re.findall(r"final condensed free residual ([^,]+),",log)
    return dict(attempts=len(steps),directions=totals[0],solves=totals[1],backtracks=totals[2],
                full_solves=full,factorizations=factorizations,polishes=polishes,
                condensed_relative=max(map(float,residuals)))


def audit(root,name,op):
    nx,n,a,split = cases[name]
    hold = name.lower().endswith("hold")
    record = Records(root/name,nx,8*n)
    clock,cuts = record.log,record.cuts
    times = clock[:,1]
    end = {"clean":7,"retry":7,"short":9,"flagged":9}.get(name,1 if hold else 13)
    assert times[0]==0 and times[-1]==end*D
    assert all(t*D in times for t in [4,8,9,13] if t*D<=times[-1])
    errors = {}
    def check(**terms):
        for key,term in terms.items():
            value = float(peak(np.asarray(term)))
            assert np.isfinite(value),key
            errors[key] = max(errors.get(key,0.),value)

    law = Law(a)
    obstacle = Obstacle(op)
    F = op.F[:,None]
    w = op.w.reshape(-1,len(op.ds))
    # Subtract the exported parent counter to avoid attributing a
    # summation-roundoff offset in the normal integral to physical slip.
    slip0 = cuts[0,:,4]
    line_work = np.zeros_like(op.ds)
    reference_work = 0.
    absolute = np.broadcast_to(op.absolute[:,None],w.shape).copy()
    exact_absolute = absolute.copy()
    exact_A = op.A[:,None]
    warnings = 0
    interval,phase,profile,release = [],[],[],[]
    states = op.steps(a,times,hold)
    for k,(step,time,dt) in enumerate(clock[:,:3]):
        fields,native = record.frame(k)
        cut = cuts[k]
        age,slip,travel,v,fm,mid_age,c,inventory,f = cut[:,3:].T
        t,A,signed,variation = native[:,:,6:].transpose(2,0,1)
        u,p = record.solution(fields,op.free)
        gamma = (op.gamma@u).reshape(w.shape)
        load = 0 if hold else beta(time)
        R,momentum,continuity = reference_rows(op,u,p,t,load)
        bulk,spring = storage(op,u,gamma,t,A)
        means = (w*t).reshape(op.ny,4,nx,8).sum(axis=(1,3))/(op.x.h*op.y.h)
        check(x_m=cut[:,1]-op.x.x,ds_m=cut[:,2]-op.ds,dr_m=native[:,:,3]-op.dr[:,None],
              c_m_Pa=c-op.c,phase=native[:,:,4]-op.phi[:,None],fraction=native[:,:,5]-F,
              DG=fields[:,25:34].reshape(op.ny,nx,3,3)-op.phase[:,None,:,None].astype(float),
              mean_Pa=fields[:,34]-means.ravel(),signed=signed-A,integral_m=op.dr@A-slip,
              inventory_m=op.dr@(F*(t/G+A)-A)-inventory,moment_m=inventory-op.c*f,
              local_Pa=G*(A-F*(A+(t-f)/G)),stress_Pa=t-op.t[:,None]-G*(gamma-A+op.A[:,None]),
              momentum_m=momentum,continuity_m=continuity,endpoint_m=np.linalg.norm(R),
              bulk_J_m=clock[k,15]-bulk,spring_J_m=clock[k,16]-spring,storage_J_m=clock[k,9]-bulk-spring)
        if k==0:
            transfer = obstacle.check_transfer(t,f)
            check(initial_Pa=t-op.t[:,None],initial_A=A-exact_A,initial_age=age-1,initial_travel=travel-op.travel,
                  initial_m=slip-op.dr@op.A,initial_variation=variation-absolute,initial_u=u,initial_f=f)
        else:
            predicted = next(states)
            total = op.ds@predicted["work"]
            dissipation = total-reference_work
            reference_work = total
            expected = load*op.unit-op.feedback@(predicted["f"]*1.e6)
            exact_gamma = (op.gamma@expected[:len(u)]).reshape(w.shape)
            next_A = op.A[:,None]+F*(exact_gamma-predicted["f"]*1.e6/G)
            exact_absolute += abs(next_A-exact_A)
            exact_A = next_A
            exact_t = op.t[:,None]+(1-F)*G*exact_gamma+F*predicted["f"]*1.e6

            previous = cuts[k-1]
            increment = A-old_A
            absolute += abs(increment)
            line_work += fm*v*dt
            area_work = np.sum(w*increment*fm)
            body = .5*G*(load+old_load)*op.load[:len(u)]@(u-old_u)
            v_end = law.inverse(f/1.e6,age)
            warning = abs(f/1.e6)>law.alpha*np.arcsinh(.25/dt/law.center(age))+.25/dt*4.2031734e-6
            assert np.array_equal(warning,abs(v_end)*dt>.25)
            warnings += np.count_nonzero(warning)
            midpoint = np.linalg.norm(.5*(old_R+R))
            check(midpoint_m=midpoint,midpoint_norm_m=midpoint-clock[k,4],endpoint_norm_m=np.linalg.norm(R)-clock[k,5],
                  line_J_m=clock[k,12]-dt*(op.ds@(fm*v)),area_J_m=clock[k,12]-area_work,
                  sum_J_m=op.ds@line_work-clock[k,13],body_J_m=clock[k,10]-body,
                  balance_J_m=body-(bulk+spring-old_energy)-area_work,
                  slip_step_m=slip-previous[:,4]-dt*v,travel_step_m=travel-previous[:,5]-dt*abs(v),
                  absolute=variation-absolute,mid_age_s=mid_age-ref.age(v*1.e6,previous[:,3],dt/2),
                  end_age_s=age-ref.age(v*1.e6,previous[:,3],dt),
                  returned_Pa=f-2*fm+previous[:,11],
                  reduced_m=op.S@(fm-previous[:,11]-.5*op.J*(load-old_load))+dt*v/2,
                  ref_u_m=u-expected[:len(u)],ref_p_G=p-expected[len(u):],ref_A=A-next_A,
                  ref_stress_Pa=t-exact_t,ref_variation=variation-exact_absolute,
                  ref_v_um_s=v*1.e6-predicted["v"],ref_ve_um_s=v_end-predicted["ve"],
                  ref_mid_Pa=fm-predicted["fm"]*1.e6,ref_f_Pa=f-predicted["f"]*1.e6,
                  ref_age_s=age-predicted["age"],ref_mid_age_s=mid_age-predicted["mid_age"],
                  ref_slip_um=(slip-slip0)*1.e6-predicted["slip"],ref_travel_um=(travel-op.travel)*1.e6-predicted["travel"],
                  ref_line_J_m2=line_work-predicted["work"],ref_work_J_m=clock[k,13]-total,
                  ref_interval_J_m=clock[k,12]-dissipation)
            assert np.all(travel>=previous[:,5]) and np.all(fm*v>=0) and np.all(variation>=old_variation)
            if hold:
                check(hold_A=A-op.A[:,None],hold_Pa=t-op.t[:,None],hold_v=v,hold_age=age-1-time,
                      hold_abs=variation-op.absolute[:,None],hold_u=u)
            interval.append(dict(case=name,time_D=time/D,dt_s=dt,mid_um_s=peak(v)*1.e6,end_um_s=peak(v_end),
                                 warnings=int(np.sum(warning)),work_J_m=clock[k,12],total_J_m=clock[k,13],
                                 reference_J_m=dissipation,reference_total_J_m=total,
                                 energy_J_m=bulk+spring,body_J_m=body,corrections=int(clock[k,3]),
                                 residual_m=midpoint,endpoint_m=np.linalg.norm(R)))
            if time/D in (4,8,9,13):
                for j,x in enumerate(cut[:,1]):
                    profile.append(dict(case=name,time_D=time/D,x_m=x,slip_um=1.e6*(slip[j]-slip0[j]),
                                        travel_um=1.e6*(travel[j]-op.travel),age_s=age[j],mid_um_s=v[j]*1.e6,
                                        end_um_s=v_end[j],end_MPa=f[j]*1.e-6,work_J_m2=line_work[j]))
        old_u,old_A,old_variation,old_load,old_R,old_energy = u,A,variation,load,R,bulk+spring
        info,area = obstacle.diagnose(t,f)
        if time/D in (0,4,8,9,13):
            info.update(obstacle.energy_derivative(t,f,area))
            # Fault injection. Omitting resistance can change even the
            # sign of projected phase rows at the same physical endpoint.
            _,wrong = obstacle.rows(t,0.)
            free = slice(1,-1)
            info["wrong_stress_J_m"] = peak((area-wrong)[free])
            info["changed_class"] = np.sum((area[free] < -obstacle.tolerance) !=
                                           (wrong[free] < -obstacle.tolerance))
        phase.append(dict(case=name,time_D=time/D,**info))
        if time/D in (4,8,9,13):
            release.append(np.asarray(area/obstacle.mass,float))

    work = effort(record.folder)
    summary = dict(case=name,nx=nx,ny=op.ny,a=a,split=split,steps=len(times)-1,**work,
                   dt_min_s=min(clock[1:,2]),dt_max_s=max(clock[:,2]),vetoes=work["attempts"]-len(times)+1,
                   work_J_m=clock[-1,13],slip_um=peak(slip-slip0)*1.e6,travel_um=peak(travel-op.travel)*1.e6,
                   min_age_s=min(age),mid_um_s=max(row["mid_um_s"] for row in interval),
                   end_um_s=max(row["end_um_s"] for row in interval),warnings=warnings,
                   mid_ratio=max(row["mid_um_s"]*row["dt_s"] for row in interval),
                   end_ratio=max(row["end_um_s"]*row["dt_s"] for row in interval),
                   newton_m=peak(clock[:,4]),endpoint_m=peak(clock[:,5]),local_s_inv=peak(clock[:,6]),
                   inventory_m=peak(clock[:,7]),rate_m_s=peak(clock[:,8]),energy_J_m=peak(clock[:,11]),
                   adjoint_J_m=peak(clock[:,14]),seconds=record.cost[0],cpu_s=record.cost[1],RSS_KiB=record.cost[2])
    return summary,dict(case=name,**errors),dict(case=name,**transfer),interval,phase,profile,release

def short_replay(root,op):
    """Audit real ASPECT exports and isolate the effect of one flagged step."""
    short,split = [Records(root/name,8,32) for name in ("short","flagged")]
    assert np.array_equal(short.log[:8],split.log[:8])
    assert np.array_equal(short.cuts[:8],split.cuts[:8])
    folder = root/"short/out"
    for k,log in enumerate(short.log):
        cuts = np.loadtxt(folder/f"cuts-{k:04}.csv",delimiter=",",skiprows=1)
        assert peak(cuts[:,0]-np.arange(len(op.ds)))==0 and peak(cuts[:,2]-.25)==0
        assert peak(cuts[:,[1,3,4,5,6,7,8,9]]-short.cuts[k,:,1:9])==0
        points = np.loadtxt(folder/f"points-{k:04}-r0.csv",usecols=range(1,12),delimiter=",",skiprows=1)
        points = points[np.argsort(points[:,0])].reshape(64,128,-1).transpose(1,0,2)
        native = short.frame(k)[1]
        assert peak(points[:,:,1]-op.x.x)<1.e-15 and peak(points[:,:,2]-op.y.x[:,None])<1.e-15
        assert peak(points[:,:,3]-op.w.reshape(128,64))<1.e-17
        assert peak(points[:,:,4]-native[:,:,2])==0 and peak(points[:,:,5]-np.arange(128)[:,None]//4)==0
        assert peak(points[:,:,[6,7,8,9,10]]-native[:,:,[4,6,7,8,9]])==0
        if k:
            balance = np.loadtxt(folder/f"balance-{k:04}.csv",delimiter=",",skiprows=1)
            assert peak(balance[[2,3,5,8]]-log[[15,16,10,12]])==0
        if k<=7:
            for left,right in zip(short.frame(k),split.frame(k)):
                assert np.array_equal(left,right)
    # Separate history accumulated before 7D from the next two D.
    rows = []
    for name,run in (("D",short),("D/2 after 7D",split)):
        for end in [8,9]:
            k, = np.flatnonzero(run.log[:,1]==end*D)
            rows.append(dict(method=name,time_D=end,work_J_m=run.log[k,13],
                             slip_um=peak(run.cuts[k,:,4]-run.cuts[0,:,4])*1.e6,
                             age_s=min(run.cuts[k,:,3])))
    for lead in [1,64]:
        times = D*np.r_[np.arange(0,7,1/lead),np.arange(7,9+1/64,1/64)]
        for t,record in zip(times[1:],op.steps(.009,times)):
            if t/D in (8,9):
                rows.append(dict(method="D/64 after 7D" if lead==1 else "D/64 throughout",time_D=t/D,
                                 work_J_m=op.ds@record["work"],slip_um=peak(record["slip"]),age_s=min(record["age"])))
    return rows


def refinement(root):
    """Compare whole histories on common physical endpoints, station by station."""
    rows = []
    for path,a in (("coarse",.0137),("weak",.009)):
        law = Law(a)
        for split in (4,8):
            fine = Records(root/(path+str(2*split)),8,32)
            coarse = Records(root/(path+str(split)),8,32)
            u,v = coarse.cuts,fine.cuts[::2]
            assert np.array_equal(coarse.log[:,1],fine.log[::2,1])
            assert np.array_equal(u[:,:,1],v[:,:,1])
            velocity = law.inverse(u[:,:,11]/1.e6,u[:,:,3])
            refined = law.inverse(v[:,:,11]/1.e6,v[:,:,3])
            # Midpoints differ. Compare the rates averaged over the same interval.
            mean = .5*(fine.cuts[1::2,:,6]+fine.cuts[2::2,:,6])
            change = coarse.log[:,13]-fine.log[::2,13]
            rows.append(dict(a=a,split=split,reference=2*split,age_s=peak(u[:,:,3]-v[:,:,3]),
                             slip_um=peak(u[:,:,4]-v[:,:,4])*1.e6,travel_um=peak(u[:,:,5]-v[:,:,5])*1.e6,
                             f_Pa=peak(u[:,:,11]-v[:,:,11]),end_um_s=peak(velocity-refined),
                             average_um_s=peak(u[1:,:,6]-mean)*1.e6,work_J_m=peak(change),
                             final_work_percent=100*abs(change[-1])/fine.log[-1,13]))
    return rows


def main(root,names):
    data = root/"data"
    tables = {name:[] for name in ("runs","errors","transfer","intervals","obstacle","stations")}
    maps = {}
    operators = {}
    for name in names or cases:
        key = cases[name][:2]
        if key not in operators:
            operators[key] = Strip(root/"input",*key)
        summary,errors,transfer,interval,phase,profile,areas = audit(root,name,operators[key])
        tables["runs"].append(summary)
        tables["errors"].append(errors)
        tables["transfer"].append(transfer)
        tables["intervals"].extend(interval)
        tables["obstacle"].extend(phase)
        tables["stations"].extend(profile)
        if len(areas)==4:
            maps[name] = np.stack(areas)
        print(name,summary["steps"],summary["work_J_m"],errors["midpoint_m"],errors["endpoint_m"],
              errors["ref_work_J_m"],phase[-1]["negative"],flush=True)
        verify(summary,errors)

    if not names:
        tables["short"] = short_replay(root,operators[(8,4)])
        tables["temporal"] = refinement(root)
        tables["guards"] = controls(root)
        tables["hold"] = [*hold_roundoff(root,"hold",4),*hold_roundoff(root,"fineHold",8)]
        for filename,rows in tables.items():
            if filename=="errors":
                # Extra hold diagnostics apply only to unloaded paths.
                keys = dict.fromkeys(key for row in rows for key in row)
                rows = [keys | row for row in rows]
            write(data/(filename+".csv"),rows)
        np.savez_compressed(data/"residual.npz",**maps)
        comparisons = [compare(root,"clean","retry"),compare(root,"coarse4","resumed")]
        for key in ("fields-0.bin","points-0.bin","cuts.bin","steps.txt"):
            assert (root/"clean/out"/key).read_bytes()==(root/"retry/out"/key).read_bytes()
        for row in comparisons:
            assert row["phase"]==0 and row["work_J_m"]<1.e-5 and row["storage_J_m"]<1.e-5
            assert max(row[k] for k in ("disp_m","slip_m","travel_m","inventory_m"))<2.e-12
            assert max(row[k] for k in ("age_s","mid_age_s","shear","signed","absolute"))<1.e-9
        write(data/"continuations.csv",comparisons)
        for row in comparisons:
            print(row)
        with (data/"rejections.txt").open("w") as stream:
            for name in ("retry","short"):
                log = (root/name/"run.log").read_text()
                before,after = log.split("Repeating the current time step")
                print(name,before[before.rfind("*** Timestep"):].strip(),sep="\n",file=stream)
                print("Retried with",after.split("*** Timestep ")[1].splitlines()[0],file=stream)


def controls(root):
    rows = []
    for folder in sorted([*root.glob("bad-*"),*root.glob("altered-*")]):
        key = folder.name.split("-")[1]
        assert failures[key] in " ".join((folder/"run.log").read_text().split())
        assert not (folder/"out/steps.txt").exists()
        rows.append(dict(case=folder.name,rejected_for=failures[key],seconds=np.loadtxt(folder/"cost")[0]))
    assert len(rows)==10
    return rows


def hold_roundoff(root,name,n):
    """Resolve the one-ulp stress oscillation at zero imposed strain.

    In the two controls |dt V/2c| < 3e-36 Pa. Hence the instantaneous
    zero-rate limit f = inventory/c suffices to predict binary64 exports.
    """
    records = Records(root/name,8 if n==4 else 16,8*n)
    source = (root/name/"section.in").read_text().splitlines()
    with localcontext() as context:
        context.prec = 55
        donor_G,magnitude = map(Decimal,source[1].split()[2:4])
        data = []
        for j in range(8*n):
            left,middle,right = map(Decimal,source[6+5*j].split()[3:])
            for q in range(4):
                xi,dr = map(Decimal,source[2+q].split())
                x = (xi+1)/2
                d = (1-x)**2*left+2*x*(1-x)*middle+x**2*right
                H = magnitude*d*(1+d)/(1-d)**2
                t,A,absolute = map(Decimal,source[7+5*j+q].split()[2:])
                data.append((dr,H/(1+H),t,A,absolute))

        for origin,modulus in (("fixture",donor_G),("ASPECT",Decimal.from_float(G))):
            compliance = sum(dr*F/modulus for dr,F,*_ in data)
            force = sum(dr*(F*(t/modulus+A)-A) for dr,F,t,A,_ in data)/compliance
            # At rest each point's deviation from the common force
            # changes sign on each midpoint update. Variation still adds.
            hq = [F*((t-force)/modulus+A)-A for _,F,t,A,_ in data]
            for step in range(1,5):
                expected = np.array([[t-2*modulus*h*(step%2),A+2*h*(step%2),a+2*abs(h)*step]
                                     for (_,_,t,A,a),h in zip(data,hq)],float)
                actual = records.frame(step)[1][:,:,[6,7,9]]
                error = np.max(abs(actual-expected[:,None,:]),axis=(0,1))
                # Some long-double fixture values are exactly halfway
                # between adjacent binary64 outputs. Even an arithmetic
                # error of binary128 size can change the rounding there.
                ties = np.argwhere(actual[:,0,:]!=expected)
                if origin=="ASPECT":
                    assert peak(actual-actual[:,0:1,:])==0
                    for i,component in ties:
                        first,second = actual[i,0,component],expected[i,component]
                        assert step%2==0 and component<2
                        assert np.nextafter(first,second)==second
                        midpoint = (Decimal.from_float(first)+Decimal.from_float(second))/2
                        assert abs(data[i][component+2]-midpoint)<Decimal("1e-31")*abs(midpoint)
                    assert abs(float(force)-records.cuts[step,0,7])<1.e-18
                yield dict(case=name,modulus=origin,step=step,force_Pa=float(force),
                           max_half_shear=float(max(map(abs,hq))),stress_error_Pa=error[0],
                           shear_error=error[1],variation_error=error[2],mismatched_pairs_per_cut=len(ties))


def verify(summary,errors):
    assert summary["newton_m"]<=1.e-13 and summary["endpoint_m"]<2.e-12
    assert errors["midpoint_m"]<1.e-13 and errors["endpoint_m"]<2.e-12
    assert errors["balance_J_m"]<1.e-5
    assert errors["DG"]==0 and errors["signed"]==0
    assert errors["inventory_m"]<1.e-18 and errors["area_J_m"]<1.e-11
    assert max(errors[k] for k in ("phase","fraction","ds_m","dr_m","x_m","mid_age_s","end_age_s"))<1.e-14
    assert max(errors[k] for k in ("ref_work_J_m","body_J_m","storage_J_m"))<1.e-5
    assert errors["ref_u_m"]<2.e-12
    assert summary["vetoes"]==int(summary["case"] in ("retry","short"))
    assert bool(summary["warnings"])==(summary["case"]=="short")
    if summary["case"].lower().endswith("hold"):
        assert summary["directions"]==0 and errors["hold_age"]<1.e-14
        assert errors["hold_Pa"]<1.e-5 and errors["hold_abs"]<1.e-15 and errors["hold_A"]<1.e-15


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2:])
