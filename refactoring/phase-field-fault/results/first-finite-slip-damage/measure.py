"""Evaluate event brackets, work and both directions of feedback on the SI paths."""
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

from mixed_path import (Continuation, D, G, Snapshot, age, approach, branches, fork,
                        label, peak, speed_target, ticks, travel_target)
from damage_reference import write
from verify import work

compare_at = 3.75


def frame(s,p):
    fields = s.fields(p.state.x,p.state.b)
    energies = np.array([fields[key] for key in ("bulk","spring","surface")])
    return (p.state,None,p.rate,fields["t"],fields["A"]),energies


def read_pair(root,q):
    return [Snapshot.read(root/(label(q)+stage+".npz")) for stage in ("m","e")]


def phase(s,b):
    return (s.N@b).reshape(-1,s.ns)


def force(s,p):
    return p.state.x[-s.ns:]*G


def fastest(values):
    # Report the positive member of a symmetric pair, retaining the
    # actual first index and the asymmetry in the event record.
    k = len(values)//2
    right = k+np.argmax(values[k:])
    assert abs(values[right]-max(values))<1.e-9*peak(values)
    return right


def history(s,start,steps):
    """Accumulate the complete product rule and local signed frictional work."""
    previous,energy = frame(s,start)
    work_at_cut = np.zeros(s.ns)
    rows = {}
    points = {}
    left = start.q
    for root,q in steps:
        mid,end = read_pair(root,q)
        dt = (q-left)*D
        assert end.q==q and mid.q==(left+q)/2
        current,updated = frame(s,end)
        midpoint,_ = frame(s,mid)
        terms = work(s,previous,midpoint,current,energy,updated,dt)
        friction = force(s,mid)*mid.rate*dt
        assert min(friction)>=0
        work_at_cut += friction
        for p in [mid,end]:
            assert peak(p.state.b[~s.admissible])==0
        assert min(mid.state.b-previous[0].b)>=0 and min(end.state.b-mid.state.b)>=0
        rows[q] = terms
        points[q] = (end,work_at_cut.copy())
        previous,energy,left = current,updated,q
    return rows,points


def work_sum(rows):
    keys = ["W","delta_bulk","delta_spring","delta_surface","friction","force_term","mixed","rhs","defect","identity"]
    result = {k:sum(r[k] for r in rows.values()) for k in keys}
    result.update(max_identity=max(abs(r["identity"]) for r in rows.values()),
                  max_defect=max(abs(r["defect"]) for r in rows.values()),
                  sum_absolute=sum(abs(r["defect"]) for r in rows.values()))
    return result


def trial_work(s,start,end):
    """Reconstruct midpoint force from the increment on a private bracket trial."""
    if start.q==end.q:
        return 0.
    dt = D*(end.q-start.q)
    du = end.state.slip-start.state.slip
    v = du/dt
    theta = age(start.state.age,v,dt/2)
    fm = 70.e6*s.a*np.arcsinh(v*5.e5*np.exp((.75+.01*np.log(theta))/s.a))+4203173.4*v
    assert min(fm*du)>=0
    return s.op.ds@(fm*du)


def events(s,root,points,initial_work):
    for event,target in [("speed",speed_target),("travel",travel_target)]:
        left,right,lo,hi = [Snapshot.read(root/f"{event}-{tag}.npz") for tag in ["left","right","lo","hi"]]
        def values(p):
            return abs(p.rate) if event=="speed" else p.state.travel
        assert left.q<=lo.q<hi.q<=right.q and hi.q-lo.q==1/ticks
        assert peak(values(left))<target<=peak(values(right))
        assert peak(values(lo))<target<=peak(values(hi))
        k = fastest(values(hi))
        before = s.op.ds@points[left.q][1]
        assert abs(before+trial_work(s,left,right)-s.op.ds@points[right.q][1])<1.e-12
        for tag,p in zip(["left","right","lo","hi"],[left,right,lo,hi]):
            state = p.state
            yield dict(event=event,side=tag,q=p.q,t_s=D*p.q,beta=state.load,k=k,x_m=s.op.x.x[k],
                       first=int(np.argmax(values(p))),mirror_gap=abs(values(p)[k]-values(p)[-1-k]),
                       v_m_s=p.rate[k],travel_m=state.travel[k],age_s=state.age[k],reaction_Pa=force(s,p)[k],
                       phase=peak(phase(s,state.b)[:,k]),virgin=int(sum((state.b>0)&(s.initial==0))),
                       friction_J_m=initial_work+before+trial_work(s,left,p))


def balance(s,start,c,b):
    Fc = s.local(c.x,c.b)[1]
    _,Fb,yb = s.local(b.x,b.b)[:3]
    lhs = s.integrate(Fc)*(c.x-b.x)[-s.ns:]
    redistribution = s.integrate(Fc*(s.op.gamma@(c.x-b.x)[:s.nu]))
    compliance = s.integrate((Fc-Fb)*yb)
    slip = (b.slip-start.slip)-(c.slip-start.slip)
    residual = lhs-redistribution-compliance-slip
    assert peak(residual)<1.e-15
    return dict(compliance_m_Pa=s.integrate(Fc)/G,lhs=lhs,elastic=redistribution,change=compliance,
                sliding=slip,residual=residual)


def fixed_position(s,c,b,l,wc,wb):
    """Observe both meshes at the same coarse quadrature point near the peak.

    Evaluate the phase polynomial itself. Reconstruct station data only for
    this output, with both eight-node and two-node interpolation in one cell.
    """
    x = (1+np.polynomial.legendre.leggauss(8)[0][1])/16
    r = (1+np.polynomial.legendre.leggauss(4)[0][0])/128
    column = s.op.nx//2
    row = s.op.ny//2
    def basis(t):
        return np.array([(1-t)**2,2*t*(1-t),t*t])
    def evaluate(field):
        local = field.reshape(s.op.ny,s.op.nx,3,3)[row,column]
        return basis(r/s.op.y.h)@local@basis(x/s.op.x.h)
    nodes = s.op.x.x[8*column:8*column+8]
    X = .5+x
    assert nodes[0]<X<nodes[-1]
    weights = []
    for i,p in enumerate(nodes):
        other = np.delete(nodes,i)
        weights.append(np.prod((X-other)/(p-other)))
    row_data = dict(fixed_s=x,fixed_r=r,fixed_phase=evaluate(c.b-l.b))
    for key,values in [("travel",c.travel-b.travel),("work",wc-wb),("age",c.age-b.age),
                       ("reaction",G*(c.x-b.x)[-s.ns:])]:
        local = values[8*column:8*column+8]
        row_data["fixed_"+key] = weights@local
        row_data["linear_"+key] = np.interp(X,nodes,local)
    return row_data


def compare(s,origin,states,work_at_cut):
    coupled,frozen,locked = (states[m] for m in branches)
    c,b,l = (p.state for p in (coupled,frozen,locked))
    assert np.array_equal(b.b,origin.state.b)
    assert np.array_equal(l.slip,origin.state.slip)
    rest = origin.state.age+(coupled.q-origin.q)*D
    assert peak(rest-l.age)<1.e-14
    k = fastest(c.travel)
    terms = balance(s,origin.state,c,b)
    wc,wb = work_at_cut["coupled"],work_at_cut["frozen"]
    phase_c = phase(s,c.b-origin.state.b)
    phase_l = phase(s,l.b-origin.state.b)
    reverse = phase_c-phase_l
    # Pick a common material point using the largest change at the peak station.
    j = np.argmax(abs(reverse[:,k]))
    m,r = np.unravel_index(np.argmax(abs(reverse)),reverse.shape)
    data = dict(k=k,x_m=s.op.x.x[k],r_m=s.op.r[j],
                dtravel_m=c.travel[k]-b.travel[k],dwork_J_m=s.op.ds@(wc-wb),
                dwork_local_J_m2=wc[k]-wb[k],dage_s=c.age[k]-b.age[k],
                df_Pa=force(s,coupled)[k]-force(s,frozen)[k],dv_m_s=coupled.rate[k]-frozen.rate[k],
                phase_c=phase_c[j,k],phase_l=phase_l[j,k],dphase=reverse[j,k],
                min_dphase=reverse.min(),max_dphase=reverse.max(),peak_x=abs(s.op.s[r]),peak_r=abs(s.op.r[m]),
                dbernstein=peak(c.b-l.b),max_identity=peak(terms["residual"]),
                **{name:values[k] for name,values in terms.items()})
    # Evaluate the small surface difference directly by polarisation.
    data["dGamma_J_m"] = (c.b-l.b)@(s.surface0+.5*(s.L@(c.b+l.b)))
    data["darea_m2"] = s.op.w@reverse.ravel()
    data.update(fixed_position(s,c,b,l,wc,wb))
    return data,terms,phase_c,phase_l


def measures(s,origin,p,w,k,j):
    state = p.state
    advance = state.b-origin.state.b
    energy = advance@(s.surface0+.5*(s.L@(state.b+origin.state.b)))
    phase_change = phase(s,advance)
    return dict(v_m_s=p.rate[k],travel_m=state.travel[k],added_m=state.travel[k]-origin.state.travel[k],
                slip_m=state.slip[k],reaction_Pa=force(s,p)[k],age_s=state.age[k],
                rest_loss_s=origin.state.age[k]+D*(p.q-origin.q)-state.age[k],
                local_work_J_m2=w[k],work_J_m=s.op.ds@w,phase=phase_change[j,k],
                peak_phase=peak(phase_change),Gamma_J_m=energy,variation_m=s.integrate(state.absolute)[k],
                virgin=int(sum((state.b>0)&(s.initial==0))))


def analyze(s,root,pre,parts,tables):
    case = dict(pre=pre,parts=parts)
    prefix = root/f"pre{pre}"
    folder = prefix/f"n{parts}"
    first = Snapshot(0.,s.parent(),np.zeros(s.ns))
    steps = [(root/"transfer",i/128) for i in range(1,9)]+[(prefix,q) for q in approach(pre)]
    start_rows,start = history(s,first,steps)
    origin,initial = start[fork]
    if parts==64:
        tables["budget"].append(dict(**case,branch="approach",**work_sum(start_rows)))
        for q in [1/16,3.,fork]:
            p,w = start[q]
            k = fastest(p.state.travel)
            j = np.argmax(phase(s,p.state.b)[:,k])
            tables["prefix"].append(dict(pre=pre,q=q,k=k,**measures(s,first,p,w,k,j)))
    path = {}
    for mode in branches:
        count = round((compare_at-fork)*parts)
        stop = count
        if mode=="coupled":
            last = Snapshot.read(folder/mode/"travel-right.npz")
            stop = round((last.q-fork)*parts)
        sequence = [(folder/mode,fork+i/parts) for i in range(1,stop+1)]
        rows,path[mode] = history(s,origin,sequence)
        if mode=="coupled":
            points = {fork:(origin,np.zeros(s.ns)),**path[mode]}
            for row in events(s,folder/mode,points,s.op.ds@initial):
                tables["events"].append(dict(**case,**row))
        common = {q:r for q,r in rows.items() if q<=compare_at}
        tables["budget"].append(dict(**case,branch=mode,**work_sum(common)))
    for q in [3.5625,3.625,3.6875,3.75]:
        states = {m:path[m][q][0] for m in branches}
        w = {m:path[m][q][1] for m in branches}
        data,terms,c,l = compare(s,origin,states,w)
        tables["paired"].append(dict(**case,q=q,**data))
        k = data["k"]
        j = np.argmin(abs(s.op.r-data["r_m"]))
        for m in branches:
            row = measures(s,origin,states[m],w[m],k,j)
            tables["branches"].append(dict(**case,q=q,branch=m,**row))
        if q==compare_at and parts==128:
            for i,x in enumerate(s.op.x.x):
                z = np.argmax(abs(c[:,i]-l[:,i]))
                station = dict(k=i,x_m=x,r_m=s.op.r[z])
                for m in branches:
                    p = states[m]
                    station[m+"_added_m"] = p.state.travel[i]-origin.state.travel[i]
                    station[m+"_local_work_J_m2"] = w[m][i]
                    station[m+"_rest_loss_s"] = origin.state.age[i]+D*(p.q-origin.q)-p.state.age[i]
                    station[m+"_phase"] = c[z,i] if m=="coupled" else l[z,i] if m=="locked" else 0.
                    station[m+"_reaction_Pa"] = force(s,p)[i]
                tables["cuts"].append(dict(**station,**{name:v[i] for name,v in terms.items()}))
            for i in [k-8,k,k+8]:
                for z,r in enumerate(s.op.r):
                    if max(c[z,i],l[z,i])>0:
                        tables["normal"].append(dict(k=i,x_m=s.op.x.x[i],r_m=r,c=c[z,i],locked=l[z,i],
                                                     delta=c[z,i]-l[z,i]))


if __name__=="__main__":
    root = Path(sys.argv[1])
    n,law = int(sys.argv[2]),sys.argv[3]
    s = Continuation(root/"input",n,law)
    folder = root/f"{n}-{law}"
    tables = defaultdict(list)
    for pre,parts in [(1,32),(1,64),(1,128),(2,64)]:
        analyze(s,folder,pre,parts,tables)
    for name,rows in tables.items():
        write(folder/f"si-{name}.csv",rows)
