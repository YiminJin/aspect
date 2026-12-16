"""Check every C++ stage in physical order against independent SI equations."""
from collections import defaultdict
from pathlib import Path
import csv
import sys

import numpy as np
from scipy.sparse.linalg import splu

from mixed_path import (Continuation, D, G, Snapshot, advance, age, beta, fork, inverse,
                        label, peak, speed_target, travel_target)
from damage_reference import bernstein, density, ell, magnitude, modulus, penalty, wide, write
from verify import crack_energy, energy, frames, state_differences, work
from measure import balance


def surface_rows(s,b):
    """Differentiate the DG energy by traces before multiplying by the penalty.

    The assembled binary64 stencil can lose a significant fraction of the
    absolute row tolerance when applied to a nearly continuous phase.
    """
    o = s.op
    d = np.asarray(b,wide).reshape(o.ny,o.nx,3,3)
    X,Xs = bernstein(o.x.z.astype(wide),o.x.h)
    Y,Yr = bernstein(o.y.z.astype(wide),o.y.h)
    w = np.outer(o.dr[:4].astype(wide),o.ds[:8])
    volume = Yr.T@((Yr@d@X.T)*w)@X+Y.T@((Y@d@Xs.T)*w)@Xs

    def faces(values,shape,weights,width):
        m,p = values[:-1],values[1:]
        jump = (m[...,-1,:]-p[...,0,:])@shape.T
        slope = ((m[...,-1,:]-m[...,-2,:])+(p[...,1,:]-p[...,0,:]))@shape.T
        edge = (((penalty-1)*jump-slope)*weights)@shape/width
        inner = (jump*weights)@shape/width
        result = np.zeros_like(values)
        result[:-1,...,-1,:] += edge
        result[:-1,...,-2,:] += inner
        result[1:,...,0,:] -= edge
        result[1:,...,1,:] -= inner
        return result

    normal = faces(d,X,o.ds[:8],o.y.h)
    transpose = (1,0,3,2)
    strike = faces(d.transpose(transpose),Y,o.dr[:4],o.x.h).transpose(transpose)
    return s.surface0+2*density*ell**2*(volume+normal+strike).ravel()


def pressure_shift(s,state,ref,delta_A):
    """Split pressure differences at the same load using the pinned Stokes block."""
    if not hasattr(s,"pressure_factor"):
        s.stokes = s.K[:-s.ns,:-s.ns].tocsc()
        s.pressure_factor = splu(s.stokes)
    # For matched loads the RHS changes only through the native shear.
    # Retain each equilibrium residual, including the measured continuity.
    shear = np.zeros(s.stokes.shape[0],wide)
    shear[:s.nu] = s.op.gamma.T@(s.op.w*delta_A)
    difference = state.x[:-s.ns].astype(wide)-ref.x[:-s.ns].astype(wide)
    defect = s.stokes@difference-shear
    momentum = defect.copy()
    momentum[s.nu:] = 0
    rhs = np.array([shear,momentum,defect-momentum],float).T
    parts = G*s.pressure_factor.solve(rhs)[s.nu:]
    p = G*difference[s.nu:]
    k = np.argmax(abs(p))
    vertical,horizontal = divmod(k+1,s.op.nx+1)
    assert max(peak(parts.sum(axis=1)-p),peak(parts[:,0]))<1.e-4
    return dict(pi=horizontal,pj=vertical,dp=p[k],p_shear=parts[k,0],p_momentum=parts[k,1],
                p_continuity=parts[k,2],delta_div=peak(defect[s.nu:]),
                max_p_shear=peak(parts[:,0]),p_remainder=peak(parts.sum(axis=1)-p))


def check_stage(s,base,start,previous,record,point,mode,elapsed,mid_rate,hold=False):
    """Test physical rows even when the Newton solve used equality rows."""
    old = start[0]
    state,rows,v,t,A = record
    midpoint = mid_rate is None
    rate = v if midpoint else mid_rate
    state.load = old.load if hold else beta(D*point.q)
    assert state.load==point.state.load
    a = 0. if mode=="locked" else s.a
    du = elapsed*rate
    rm,rd,predicted,_ = s.rows(state.x,state.b,state.load,old,a,elapsed if midpoint else 0.,old.slip+du)
    f = G*state.x[-s.ns:]
    if a and not midpoint:
        predicted = inverse(a,f,state.age,0.)[0]
    assert peak(predicted-v)<1.e-12*peak(v)+1.e-53
    assert min(f*v)>=0 and min(state.age)>0
    assert peak(state.age-age(old.age,rate,elapsed))<1.e-14
    assert max(peak(state.slip-old.slip-du),
               peak(state.travel-old.travel-abs(du)))<1.e-14*peak(state.travel)+1.e-60
    assert np.all(state.travel>=abs(state.slip))
    assert np.all(state.absolute>=previous[0].absolute)
    variation = peak(state.absolute-previous[0].absolute-abs(A-previous[4]))
    assert variation<1.e-16
    compatibility = max(peak(s.integrate(A-s.A0)-state.slip),
                        peak(s.integrate(A-start[4])-du))
    assert compatibility<1.e-15

    # Test measured stresses directly, including H'(0) and both face directions.
    d = s.d0+s.N@state.b
    tau = (t.reshape(-1,s.ns)-f).ravel()
    drive = magnitude*(1+3*d)/(1-d)**3*tau**2/(2*modulus)
    surface = surface_rows(s,state.b)
    matrix = s.surface0+s.L@state.b
    observed = surface-s.N.T@(s.op.w*drive)
    assembled = matrix-s.N.T@(s.op.w*drive)
    gamma = s.op.gamma@state.x[:s.nu]
    momentum = (s.K@state.x-state.load*s.load)[:s.nu]+s.op.gamma.T@(s.op.w*(t/modulus-gamma))
    assert max(peak(rows-(rd+(surface-matrix))),peak(rows-observed))<s.tol
    assert max(peak(momentum),peak(rm))<1.e-13
    gap = state.b-previous[0].b
    assert min(gap)>=0 and max(s.initial+state.b)<1 and peak(state.b[~s.admissible])==0
    moving = s.admissible & (gap>0)
    lower = s.admissible & ~moving
    violation = max(0,-min(observed[lower]),peak(observed[moving]))
    projected = peak(np.minimum(gap,observed/s.scale)[s.admissible])
    if mode=="frozen":
        assert peak(gap)==0
    else:
        assert violation<s.tol and projected<5.e-10,(point.q,violation,projected)
    active = np.where(moving,abs(assembled),np.maximum(0.,-assembled))
    k = np.argmax(active*s.admissible)
    fields = s.fields(state.x,state.b)
    assert peak(A-fields["A"])<1.e-14 and peak(t-fields["t"])<1.e-4
    measured = energy(s,state,t,A,base)
    components = np.r_[measured[:2],sum(measured[2:])]
    storage = peak(components-[fields[k] for k in ("bulk","spring","surface")])
    assert storage<1.e-9

    ref = point.state
    reference = s.fields(ref.x,ref.b)
    ref_rows = s.rows(ref.x,ref.b,ref.load,ref,0.,0.,ref.slip)[1]
    errors = state_differences(s,record,(ref,ref_rows,point.rate,reference["t"],reference["A"]),False)
    assert errors["u_m"]<1.e-14 and errors["t_Pa"]<1.e-4,errors
    # Both paths use the same donor. Apply the cut identity to their
    # difference and retain the actual cross-run reaction discrepancy.
    terms = balance(s,s.parent(),state,ref)
    c = terms["compliance_m_Pa"]
    reaction = G*(state.x-ref.x)[-s.ns:]
    cut = np.argmax(abs(reaction))
    # A displacement residual below the compatibility tolerance can still
    # be visible in Pa. Account for it from the two native integrals.
    gap_cpp = s.integrate(fields["A"]-s.A0)-state.slip
    gap_si = s.integrate(reference["A"]-s.A0)-ref.slip
    assert max(peak(gap_si),peak(gap_cpp))<1.e-15
    errors["gap_Pa"] = peak((gap_si-gap_cpp)/c)
    errors["reaction_remainder"] = peak((terms["residual"]-gap_si+gap_cpp)/c)
    assert errors["reaction_remainder"]<1.e-4
    pressure = pressure_shift(s,state,ref,fields["A"]-reference["A"])
    errors["p_relative"] = errors["p_Pa"]/peak(G*ref.x[s.nu:-s.ns])
    errors["max_p_shear"] = pressure["max_p_shear"]
    assert errors["b"]<1.e-11 and max(errors["A"],errors["variation"])<1.e-13,errors
    assert all(errors[k]<1.e-7 for k in errors if k.endswith("relative") and errors[k]!=""),errors
    assert np.array_equal(state.b>1.e-12,ref.b>1.e-12)

    # Localize the cross-path differences without changing either solve.
    # Apply the SIPG matrix to the actual difference and measure the change
    # in driving force at the two independently converged fields.
    dref = s.d0+s.N@ref.b
    drive_ref = magnitude*(1+3*dref)/(1-dref)**3*reference["tau"]**2/(2*modulus)
    surface_change = surface-(s.surface0+s.L@ref.b)
    load_change = s.N.T@(s.op.w*(drive-drive_ref))
    remainder = peak((rows-ref_rows)-surface_change+load_change)
    assert remainder<s.tol
    i = np.argmax(abs(rows-ref_rows))
    j = np.argmax(abs(state.age-ref.age))
    location = dict(row=i,moving=int(moving[i]),row_cpp=rows[i],row_si=ref_rows[i],
                    surface_change=surface_change[i],drive_change=load_change[i],remainder=remainder,
                    station=j,age_delta=state.age[j]-ref.age[j],travel_delta=state.travel[j]-ref.travel[j],
                    cut=cut,df=reaction[cut],elastic=terms["elastic"][cut]/c[cut],
                    compliance=terms["change"][cut]/c[cut],sliding=terms["sliding"][cut]/c[cut],
                    gap_cpp_m=gap_cpp[cut],gap_si_m=gap_si[cut],gap_Pa=(gap_si[cut]-gap_cpp[cut])/c[cut],
                    reaction_remainder=errors["reaction_remainder"],**pressure)
    expected = np.array([reference[k] for k in ("bulk","spring","surface")])
    difference = components-expected
    component = np.argmax(abs(difference))
    field_effect = np.array([fields[k] for k in ("bulk","spring","surface")])-expected
    errors.update(row_from_stress=peak(rows-observed),storage=storage,energy_diff=peak(difference))
    location.update(energy=["bulk","spring","surface"][component],difference=difference[component],
                    field_effect=field_effect[component],storage_error=storage)
    stats = dict(momentum=peak(momentum),continuity=peak(rm[s.nu:-s.ns]),compatibility=compatibility,
                 matrix_row=k,matrix=assembled[k],direct=observed[k],cpp=rows[k],cancellation=peak(surface-matrix),
                 variation=variation,free=int(moving.sum()),free_error=peak(observed[moving]),
                 min_lower=min(observed[lower]),projection=projected,virgin=int(sum((s.initial==0)&(state.b>0))),
                 local_variation_m=peak(s.integrate(state.absolute)),travel_m=peak(state.travel),
                 v_m_s=peak(v),f_Pa=peak(f),age_s=min(state.age),phase=peak(state.b))
    return measured,errors,stats,location


def records(job,name):
    # A restarted path may have a separate log of the accepted prefix.
    # Never include stages from an interrupted pair.
    prefix = job/("prefix-"+name)
    return ((prefix.read_text() if prefix.exists() else "")+(job/name).read_text()).splitlines()


def benchmark(job,s,root,parts):
    tables = defaultdict(list)
    parent = s.parent()
    donor = (parent,None,None,s.t0,s.A0)
    base = crack_energy(s,parent.b)
    previous,previous_energy = donor,np.zeros(5)
    clocks = np.ones((2,s.ns),wide)
    biggest = defaultdict(float)
    count = 0
    for line in records(job,"progress"):
        step,left,right,_,_ = line.split()
        if step.startswith("again"):
            continue
        left,right = float(left),float(right)
        mode,key = step.split("-")
        if left==fork:
            previous,previous_energy,clocks = shared
        assert previous[0].load==beta(left*D) and key==label(right)
        path = root/"transfer" if right<=1/16 else root/"pre1"
        if right>fork:
            path = path/f"n{parts}"/mode
        mid,end = frames(s,job/(step+".bin"))
        prior = previous
        dt = D*(right-left)
        si_rate = Snapshot.read(path/(key+"m.npz")).rate
        for tag,record,elapsed,rate in [("m",mid,dt/2,None),("e",end,dt,mid[2])]:
            point = Snapshot.read(path/(key+tag+".npz"))
            assert point.q==left+elapsed/D
            measured,errors,stats,location = check_stage(s,base,previous,prior,record,point,mode,elapsed,rate)
            advanced = age(clocks,np.array([mid[2],si_rate],wide),elapsed)
            age_shift = advanced[0]-advanced[1]
            errors["age_remainder"] = peak(record[0].age-point.state.age-age_shift)
            assert errors["age_remainder"]<1.e-14
            if (errors["row_J_m"]>=s.tol or errors["age_s"]>=1.e-14 or errors["energy_diff"]>=1.e-9
                    or max(errors["p_Pa"],errors["f_Pa"])>=1.e-4):
                tables["offsets"].append(dict(branch=mode,stage=tag,q=point.q,**location,
                                               age_from_rates=age_shift[location["station"]],
                                               age_remainder=errors["age_remainder"]))
            for k,v in errors.items():
                if v!="":
                    biggest[k] = max(biggest[k],v)
            tables["stages"].append(dict(branch=mode,stage=tag,q=point.q,**stats))
            prior = record
            count += 1
        terms = work(s,previous,mid,end,previous_energy,measured,dt)
        tables["work"].append(dict(branch=mode,left=left,right=right,**terms))
        previous,previous_energy = end,measured
        clocks = advanced
        if right==fork:
            shared = previous,previous_energy,clocks
        if mode=="coupled":
            last = peak(end[0].travel)
    assert last>=travel_target and not (job/("coupled-"+label(max(r["right"] for r in tables["work"]))+".state")).exists()
    tables["errors"].append(dict(stages=count,**biggest))
    return tables


def check_events(s,root,job,events):
    """Replay both sides of each refined bracket in a separate ASPECT run."""
    path = root/"pre1/n32/coupled"
    base = crack_energy(s,s.parent().b)
    rows = []
    for event,target in [("speed",speed_target),("travel",travel_target)]:
        left = Snapshot.read(path/f"{event}-left.npz")
        _,old = frames(s,job/("coupled-"+label(left.q)+".bin"))
        old[0].load = beta(D*left.q)
        initial = energy(s,old[0],old[3],old[4],base)
        for tag in ["lo","hi"]:
            p = Snapshot.read(path/f"{event}-{tag}.npz")
            dt = D*(p.q-left.q)
            mid,end = frames(s,events/f"{event}-{tag}.bin")
            ref_mid,ref_end = advance(s,left,p.q,"coupled")
            assert peak(ref_end.state.travel-p.state.travel)<1.e-17
            check_stage(s,base,old,old,mid,ref_mid,"coupled",dt/2,None)
            final,errors,_,_ = check_stage(s,base,old,mid,end,p,"coupled",dt,mid[2])
            terms = work(s,old,mid,end,initial,final,dt)
            value = peak(end[2] if event=="speed" else end[0].travel)
            assert (value>=target)==(tag=="hi")
            rows.append(dict(event=event,side=tag,left=left.q,q=p.q,speed=peak(end[2]),
                             travel=peak(end[0].travel),identity=terms["identity"],**errors))
    return rows


def verify(job,s,root,parts):
    # Private stages must leave every ordinary frozen ASPECT record alone.
    base = job.parents[1]
    for name in ["cuts.bin","fields-0.bin","points-0.bin","steps.txt"]:
        expected = (base/"inputs"/job.name/"out"/name).read_bytes()
        if job.name.endswith("strength"):
            control = "fine" if s.op.nx==16 else "frozen"
            assert expected==(base/"controls"/control/"out"/name).read_bytes()
        for group in ["main","brackets"]:
            assert expected==(base/group/job.name/"out"/name).read_bytes()
    assert "Singular" in (job/"rejected").read_text()
    assert not (job/"bad.state").exists()
    for tag,q in zip(["m","e"],[3.75-1/parts,3.75]):
        for extension in (".bin",".state"):
            retry = (job/("again-"+tag+extension)).read_bytes()
            assert retry==(job/("coupled-"+label(q)+extension)).read_bytes()
    tables = benchmark(job,s,root,parts)
    def read_table(folder,name,fields):
        return list(csv.DictReader(records(folder,name+".csv"),fieldnames=fields.split()))
    probe = job
    if not (job/"subtraction.csv").exists():
        probe = job.parents[1]/"tangent"/job.name
        for ext in [".state",".bin"]:
            assert (probe/("probe"+ext)).read_bytes()==(job/("coupled-"+label(3.75)+ext)).read_bytes()
    tangent = read_table(probe,"derivatives","step direction eps equilibrium phase station")
    tables["subtraction"] = read_table(probe,"subtraction","step eps raw native")
    assert len(tables["subtraction"])==6
    assert len(tangent)==12
    tables["tangent"] = tangent
    history = read_table(job,"iterations","step corrections solves balance violation projection compatibility bound seconds")
    seconds,rss = (job/"cost").read_text().split()
    assert len(history)==len(tables["stages"])+6
    tables["cost"] = [dict(stages=len(history),corrections=sum(int(r["corrections"]) for r in history),
                           solves=sum(int(r["solves"]) for r in history),rejected=1,
                           max_corrections=max(int(r["corrections"]) for r in history),
                           stage_s=sum(float(r["seconds"]) for r in history),
                           last_launch_s=float(seconds),last_rss_KiB=int(rss),
                           **{k:max(float(r[k]) for r in history)
                              for k in ["balance","violation","projection","compatibility","bound"]})]
    return tables


if __name__=="__main__":
    root = Path(sys.argv[1])
    n,law = int(sys.argv[2]),sys.argv[3]
    key = f"{n}-{law}"
    s = Continuation(root/"input",n,law)
    tables = verify(root/"main"/key,s,root/key,32)
    tables["brackets"] = check_events(s,root/key,root/"main"/key,root/"brackets"/key)
    for name,rows in tables.items():
        write(root/f"{key}/driver-{name}.csv",rows)
    print(key,tables["errors"],tables["cost"])
