"""Reduced local solve. Only the initial guess can depend on another mesh."""
from pathlib import Path
import sys
import time

import numpy as np

from intact import save, Kf, close
from section import Section


def projected(s,state):
    d = state["mid"]
    return d-np.clip(d-state["r"]/s.mass,s.old,s.upper)


def solve(s,initial,delta=600.,sign=1):
    mid = initial.copy()
    log = []
    for iteration in range(50):
        state = s.evaluate(mid,delta,sign,tangent=True)
        r,J = state["r"],state["J"]
        test = max(abs(projected(s,state)))
        worst = int(np.argmax(abs(projected(s,state))))
        log.append((iteration,test,mid[-1],state["V"],min(r),worst,mid[worst],r[worst],
                    max(abs(np.diff(mid.reshape(-1,3)[:,[0,-1]].ravel())[1::2])),sum(mid==s.upper)))
        if test < 5.e-10:
            return state,log
        # Primal-dual classification on a local stiffness scale, then
        # solve the unreplaced residual on the complement.
        proposed = mid-r/(.25*s.n)
        low = proposed<=s.old
        high = proposed>=s.upper
        free = ~(low|high)
        correction = np.where(low,s.old-mid,np.where(high,s.upper-mid,0.))
        if free.any():
            rhs = -r-J@correction
            correction[free] = np.linalg.solve(J[free][:,free],rhs[free])
        candidate = np.clip(mid+correction,s.old,s.upper)
        if np.array_equal(candidate,mid):
            break
        mid = candidate
    return None,log


def interpolate(s,prior):
    before,state = prior
    z = (s.nodes[:-1,None]+np.array([0.,.5,1.])/s.n).ravel()
    # Prolong only the increment. A continuous guess avoids propagating a
    # coarse jump, and each receiving cell still uses its original parent.
    increment = (state["mid"]-before.old).reshape(-1,3)
    values = np.r_[increment[0,0],.5*(increment[:-1,2]+increment[1:,0]),increment[-1,2]]
    return np.minimum(s.upper,s.old+np.interp(z,before.nodes,values))


def classify(s,state):
    mid = state["mid"]
    end = 2*mid-s.old
    inc = end-s.old
    assert np.all((mid>=s.old)&(mid<=s.upper)) and np.all(end>=s.old)
    r = Kf*state["r"]
    free = (mid>s.old)&(mid<s.upper)
    lower,upper = mid==s.old,mid==s.upper
    kkt = max(abs(projected(s,state)))
    assert kkt<1.e-8
    assert min(r[lower],default=0.)>=-1.e-10 and max(r[upper],default=0.)<=1.e-10
    assert max(abs(r[free]),default=0.)<1.e-10
    first = np.flatnonzero(free|upper)
    return dict(kkt=kkt,free_rows=sum(free),lower_rows=sum(lower),upper_rows=sum(upper),
                min_lower_N_m=min(r[lower],default=0.),free_max=max(abs(r[free]),default=0.),
                first_cell=s.nodes[first[0]//3] if len(first) else "",
                peak_coefficient=max(end),wall_phase=end[-1],increment_m=s.mass@inc,
                min_increment=min(inc))


def support(s,state,tag):
    # For a nonnegative Bernstein polynomial, any strictly positive
    # coefficient means the entire open cell is positive.
    old = s.old.reshape(-1,3)
    increment = 2*(state["mid"]-s.old).reshape(-1,3)
    new = increment+old
    zero = np.all(old==0.,axis=1)
    assert np.all(new>=old)
    for threshold in (0.,1.e-9,1.e-5,.001,.01):
        # Exact lengths via intersections of the piecewise quadratics
        # with a threshold. No threshold is used by the solve.
        def length(coefficients):
            total = 0.
            for l,m,r in coefficients:
                if min(l,m,r)>threshold:
                    total+=1
                elif max(l,m,r)>threshold:
                    poly = [l-2*m+r,2*(m-l),l-threshold]
                    cuts = [0.,1.]
                    cuts.extend(float(v.real) for v in np.roots(poly) if v.imag==0 and 0<v.real<1)
                    cuts.sort()
                    total+=sum(b-a for a,b in zip(cuts,cuts[1:]) if np.polyval(poly,(a+b)/2)>0)
            return total/s.n
        yield dict(**tag,threshold=threshold,old_m=length(old),changed_m=length(increment),
                   new_support_m=length(new[zero]),intact_m=zero.sum()/s.n-length(new[zero]))


def accept(s,state):
    # Private publication after checking every physical row and both energies.
    # No state is retained by evaluate() or by a failed search.
    checks = {**classify(s,state),**s.diagnostics(state)}
    phase = s.phi@(2*state["mid"]-s.old)
    strain = 2*state["a"]
    stress = 2*state["t"]-state["initial"]
    assert np.all(phase>=s.phi@s.old) and np.all(phase<1.)
    assert np.all(strain[phase==0]==0.)
    return checks,(phase,strain,stress)


def sample(s,state,endpoint,q):
    from intact import G,energy
    d,a,t = state["d"][q],state["a"][q],state["t"][q]
    y,rate = state["Y"][q],state["q"][q]
    assert (s.phi@s.old)[q]==0.
    f = state["f"]
    dp,ap,tp = (component[q] for component in endpoint)
    close([dp,ap,tp],[2*d,2*a,2*t-state["initial"]],atol=1.e-12)
    stored = energy(dp,ap)
    return dict(z_m=s.z[q],dn=0,an=0,tn_Pa=state["initial"],dm=d,am=a,q_per_s=rate,
                tm_Pa=t,f_Pa=f,Y_Pa=y,dp=dp,ap=ap,tp_Pa=tp,
                spring_J_m3=stored,bulk_J_m3=(2*t-state["initial"])**2/(2*G),
                local_remainder=(t-f)*2*a-stored-y*2*d)


def tangent_test(s,a):
    # Keep all lower rows fixed. Both perturbed mechanics and traction must
    # be solved before differencing the physical rows on the free set.
    d = a["mid"]
    free = d>s.old
    direction = (d-s.old)*(.4+np.cos(3*np.arange(3*s.n)/s.n))
    exact = a["J"]@direction
    assert max(abs(exact[free]))>0.
    result = []
    for eps in (1.e-2,1.e-3,1.e-4,1.e-5,1.e-6):
        left,right = [s.evaluate(d+sign*eps*direction) for sign in (-1,1)]
        for trial in (left,right):
            np.testing.assert_array_equal(trial["mid"]>s.old,free)
        fd = (right["r"]-left["r"])/(2*eps)
        delta = abs(fd-exact)
        result.append(dict(n=s.n,eps=eps,free_error=max(delta[free]),all_error=max(delta),
                           norm=max(abs(exact[free])),frozen_Y_error=max(abs((s.K@direction-fd)[free]))))
    # Normwise centered difference at a fixed perturbation. Freezing Y
    # (one replay of the initial load) must fail this same comparison.
    entry = result[2]
    assert entry["all_error"]<1.e-10+1.e-9*entry["norm"]<entry["frozen_Y_error"]
    return result


def main(root,dest):
    cases,regions,starts,actions,points,profiles = [],[],[],[],[],[]
    traces = []
    previous = None
    for n in (8,16,32,64,128,256):
        s = Section(n,8,root if n<=32 else None)
        control_z = (s.nodes[:-1,None]+np.arange(3)/(2*n)).ravel()
        for delta,sign in ((0.,1),(600.,1),(600.,-1)):
            tag = dict(n=n,order=8,delta_Pa=delta,sign=sign)
            if sign==-1 and n>32:
                continue
            start = time.perf_counter()
            a,log = solve(s,s.old,delta,sign)
            assert a is not None,(tag,log[-1])
            checks,endpoint = accept(s,a)
            if delta==0:
                np.testing.assert_array_equal(a["mid"],s.old)
            elif sign==1:
                actions.extend(tangent_test(s,a))
                assert max(a["mid"])>.1
                guesses = [("parent",s.old),("elevated",s.old+.16*np.maximum(s.nodes[:-1].repeat(3),0.))]
                if n<=32:
                    guesses.append(("continuous",s.old+.16*np.maximum(control_z,0.)))
                for label,initial in guesses:
                    if label=="parent":
                        trial,steps = a,log
                    else:
                        trial,steps = solve(s,initial)
                    record_start(starts,label,s,trial,steps,a)
                    if n in (8,16):
                        names = ("iteration","kkt","wall_mid","V","min_row","worst_dof",
                                 "worst_d","worst_row","max_jump","at_upper")
                        traces.extend(dict(n=n,guess=label,**dict(zip(names,row))) for row in steps)
                if previous:
                    trial,steps = solve(s,interpolate(s,previous))
                    record_start(starts,"coarse",s,trial,steps,a)
                previous = s,a
                if n<=32:
                    parallel = Section(n,8,root,2)
                    trial,steps = solve(parallel,parallel.old)
                    record_start(starts,"two_rank_rows",s,trial,steps,a)
                    close(trial["mid"],a["mid"],rtol=1.e-9,atol=1.e-10)
                for q in (0,-1):
                    points.append(dict(n=n,**sample(s,a,endpoint,q)))
                if n in (8,32,128,256):
                    end = s.phi@(2*a["mid"]-s.old)
                    for i in range(3,len(end),8):
                        profiles.append(dict(n=n,z_m=s.z[i],dp=end[i],dm=a["d"][i],q=a["q"][i],
                                             Y_Pa=a["Y"][i],tm_Pa=a["t"][i]))
            else:
                close(a["mid"],previous[1]["mid"],atol=1.e-11)
                close(a["V"],-previous[1]["V"],atol=1.e-12)
            cases.append(dict(**tag,iterations=len(log)-1,**checks))
            regions.extend(support(s,a,tag))
            print(tag,"iterations",len(log)-1,"wall d",2*a["mid"][-1],"V",a["V"],"s including checks",time.perf_counter()-start)
        if n<=32:
            with (root/f"trials-{n}.txt").open("w") as out:
                for name,load,sign in (("uniform",0.,1),("ramp",600.,1),("reverse",600.,-1)):
                    result,_ = solve(s,s.old,load,sign)
                    s.export(out,name,result)
                s.export(out,"frozen",s.evaluate(s.old))
                # A nonstationary admissible trial makes the work pairing
                # sensitive to the distinction between stage and endpoint.
                off_root = s.evaluate(s.old+.16*np.maximum(control_z,0.))
                assert abs(s.diagnostics(off_root)["obstacle"])>1.e-4
                s.export(out,"off_root",off_root)
        if n in (8,32,128):
            for order in (3,4,6,12):
                other = Section(n,order,root if n<=32 else None)
                trial,steps = solve(other,other.old)
                assert trial is not None
                tag = dict(n=n,order=order,delta_Pa=600.,sign=1)
                cases.append(dict(**tag,iterations=len(steps)-1,**accept(other,trial)[0]))
                regions.extend(support(other,trial,tag))
    for name,table in [("released",cases),("support",regions),("starts",starts),
                       ("iterations",traces),("actions",actions),("native",points),("growth",profiles)]:
        save(dest,name,table)


def record_start(rows,label,s,trial,steps,reference):
    row = dict(n=s.n,guess=label,converged=int(trial is not None),iterations=len(steps)-1,
               kkt=steps[-1][1],wall=2*steps[-1][2],V=steps[-1][3],
               min_row=steps[-1][4],max_stage_difference="")
    if trial is not None:
        classify(s,trial)
        s.diagnostics(trial)
        row["max_stage_difference"] = max(abs(trial["mid"]-reference["mid"]))
        close(trial["mid"],reference["mid"],atol=1.e-10,rtol=1.e-9)
    rows.append(row)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
