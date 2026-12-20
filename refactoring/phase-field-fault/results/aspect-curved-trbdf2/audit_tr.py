"""Reassemble physical equations on the original uncondensed FE fields."""
from pathlib import Path
from time import perf_counter
import sys
import numpy as np
from scipy.ndimage import label

from stages import (ActivationPlane, root, gamma, alpha, weight, extrapolate, keys, tips,
                    restore, table, gate, G, magnitude, compression, a, b, Dc, eta, peak, wide)
from check_entry import checks, recover, energy

all_keys = np.arange(1056,1316)
directory = root/"audit"


def history(old,g,state,dt,k):
    """Insert observed stage rates directly in both Butcher and BDF forms."""
    live = state.theta>0
    initial = np.where(old.theta>0,old.theta,1.)
    # Only the right limit at zero enters the first positive quadrature.
    rates = (old.V,g.V,state.V)
    ages = (initial,g.theta,state.theta)
    w = (alpha,alpha,0) if k==0 else (weight,weight,alpha)
    def integrate(values):
        return dt*sum(q*x for q,x in zip(w,values))
    change = integrate(rates)
    length = integrate(map(abs,rates))
    age = integrate([1-abs(v)*t/Dc for v,t in zip(rates,ages)])
    rhs = initial+age
    metrics = dict(slip=peak(state.slip-old.slip-change),age=peak((state.theta-rhs)[live]),
                   travel=peak(state.travel-old.travel-length))
    if k:
        y = extrapolate*g.slip+(1-extrapolate)*old.slip+alpha*dt*state.V
        t = extrapolate*g.theta+(1-extrapolate)*initial+alpha*dt*(1-abs(state.V)*state.theta/Dc)
        metrics.update(bdf_U=peak(y-state.slip),bdf_age=peak((t-state.theta)[live]))
        assert metrics["bdf_U"]<1.e-15 and metrics["bdf_age"]<1.e-13
    return metrics


def physical(o,old,g,s,previous,before,f,rows,dt,k,restricted=False):
    live = o.live(s.d)
    prior = old.theta>0
    assert np.array_equal(live,s.theta>0) and np.array_equal(live,np.isfinite(s.birth))
    assert np.all(s.d>=previous.d) and max(s.d)<1 and not s.d[~o.allowed].any()
    assert np.all(s.birth[prior]==old.birth[prior]) and np.all(s.birth[live&~prior]==old.time)
    assert np.all(s.f*s.V>=0) and not (s.f[~live].any() or s.V[~live].any())
    assert np.all(s.travel>=previous.travel) and np.all(s.local>=previous.local)
    assert abs(s.shear-s.time*(82.e6/8.e-6))<1.e-6
    cells = s.d.reshape(o.ny,o.nx,9).max(axis=2)>0
    assert label(cells)[1]==1 and not (cells[[0,-1]].any() or cells[:,[0,-1]].any())
    r = f["phase"]
    margin = r/o.mass
    allowed = o.eligible(live) if restricted else o.allowed
    moving = s.d>previous.d
    projection = peak(np.minimum(s.d-previous.d,margin)[allowed])
    ratio = max(peak((r/o.tol)[moving]),-min((r/o.tol)[allowed&~moving]))
    assert min(margin[~o.allowed])>0
    U = o.integral(f["A"])
    C = o.integral(f["F"]*o.R)/G
    D = o.integral(f["F"]*f["Z"])
    assert np.array_equal(live,C>0) and not np.any(D[~live])
    denom = abs(D)+abs(C*s.f)+abs(s.slip)
    equation = peak((D-C*s.f-s.slip)[denom>0]/denom[denom>0])
    delta = f["A"]-before["A"]
    inventory = max(peak(U-s.slip),peak(o.integral(delta)-(s.slip-previous.slip)))
    v = s.V[live]
    theta = s.theta[live]
    factor = np.exp((.75+b*np.log(theta*1.e-6/Dc))/a)/2.e-6
    law = peak(s.f[live]-eta*v-compression*a*np.arcsinh(v*factor))
    z = alpha*dt*abs(v)/Dc
    slope = eta+compression*factor*(a-b*z/(1+z))/np.hypot(1,v*factor)
    sc,sn = (o.w*f["A"]*m for m in (o.metric.cos2,o.metric.sin2))
    load = np.r_[o.ay.T@sc-o.ax.T@sn,o.ax.T@sc+o.ay.T@sn]
    pressure = o.pressure_nodes(s.u)
    u = s.u[:o.nu]
    momentum = peak(o.K0@u+o.C.T@(pressure/G)-load)
    result = dict(ratio=ratio,projection=projection,momentum=momentum,divergence=peak(o.C@u),
                  gauge=abs(o.mean@pressure),weak=peak(o.integral(f["H"]*o.R))*compression*b/(G*Dc),
                  min_C=min(C[live]),slope=min(slope),excursion=max(z),law=law,
                  variation=peak(s.local-previous.local-abs(delta)),inventory=inventory,equation=equation,
                  count=sum(live),added=sum(live&~prior),width=o.ds@(live & np.isin(np.arange(o.ns),keys)),
                  wall_probe=abs(f["resultant"]-f["reaction"])*1.e6/G,phase=peak((rows-r)/o.mass),
                  wall_margin=min(margin[~o.allowed]),minimum=gate(o,live,r)[0],
                  **history(old,g,s,dt,k),**{key:f[key] for key in energy})
    checks(result)
    assert result["excursion"]<=.43 and result["slope"]>0 and result["wall_probe"]<1.e-9
    if not restricted:
        assert result["minimum"]>=0
    return result,C,D


def polarize(o,left,right,x,y):
    """One segment's polarized elastic and obstacle terms. Units J/m."""
    wall = (right.shear-left.shear)*(x["resultant"]+y["resultant"])/(2*G)
    line = o.ds@((left.f+right.f)*(right.slip-left.slip))/2
    phase = o.w@(x["tau"]*y["tau"]*(y["H"]-x["H"]))/(2*G)-(y["fracture"]-x["fracture"])
    obstacle = y["phase"]@(right.d-left.d)
    return np.array([wall,line,phase,obstacle],wide)


def power(o,states,fields,dt):
    old,s = states[0],states[-1]
    x,y = fields[0],fields[-1]
    w = (alpha,alpha) if len(states)==2 else (weight,weight,alpha)
    work = sum(q*r["resultant"] for q,r in zip(w,fields))*dt*(82.e6/8.e-6)/G
    reaction = sum(q*r["reaction"] for q,r in zip(w,fields))*dt*(82.e6/8.e-6)/G
    friction = dt*sum(q*(o.ds@((p.f-eta*p.V)*p.V)) for q,p in zip(w,states))
    radiation = dt*sum(q*eta*(o.ds@(p.V**2)) for q,p in zip(w,states))
    stored = sum(y[k]-x[k] for k in energy)
    trap,line,phase,obstacle = sum(polarize(o,l,r,u,v) for l,r,u,v in
                                   zip(states,states[1:],fields,fields[1:]))
    predicted = (work-trap)+(line-friction-radiation)+phase
    defect = work-stored-friction-radiation
    result = dict(wall=abs(work-reaction),identity=abs(defect-predicted),raw=defect,external=work,
                  friction=friction,radiation=radiation,obstacle=obstacle,numerical=-defect-obstacle,
                  wall_rule=work-trap,section_rule=line-friction-radiation,phase_rule=phase+obstacle)
    assert min(friction,radiation)>=0
    checks(result)
    return result


class Sensitivity:
    """Exact reaction change L delta + Q delta² with delta=f_self−f_other, at fixed fields."""
    def __init__(self,o):
        self.o = o
        self.indices = np.flatnonzero(np.isin(o.cell,np.array(tips)//9))
        self.stations = o.station[self.indices]
        self.base = o.N[self.indices][:,tips].toarray().T*o.w[self.indices]/(2*G*o.mass[tips,None])
        self.new = np.isin(o.station,keys)

    def evaluate(self,s,prev,f,metrics):
        o = self.o
        i = self.indices
        d = o.N@s.d
        scale = o.R/(1+f["H"])
        Hp = magnitude*(1+3*d)/(1-d)**3
        tau = f["tau"]
        def grouped(x):
            array = self.base*(Hp[i]*x)
            return np.array([np.bincount(self.stations,v.astype(float),minlength=o.ns)[all_keys]
                             for v in array])
        L = grouped(-2*scale[i]*tau[i])
        Q = grouped(-scale[i]**2)
        drive = grouped(tau[i]**2)
        margin = f["phase"]/o.mass
        assert peak(f["surface"][tips]/o.mass[tips]-drive.sum(axis=1)-margin[tips])<1.e-12
        # Outside the four tip rows, check a conservative per-Pa bound
        # on all held rows for substitutions of the newly formed forces.
        other = o.allowed & (s.d==prev.d)
        other[tips] = False
        influence = self.new & (s.theta>0)[o.station]
        for label,coefficient in (("linear",2*abs(tau)*scale),("quadratic",scale**2)):
            total = o.N.T@(o.w*Hp*coefficient*influence/(2*G))/o.mass
            use = other & (total>0)
            assert np.all(margin[use]>0)
            metrics[label] = peak(total[use]/margin[use])
        for j in tips:
            metrics.update({f"r{j}":margin[j],f"d{j}":s.d[j],f"move{j}":int(s.d[j]>prev.d[j])})
        return np.array([L,Q,drive])


def check_pair(o,old,trial,start,restricted=False):
    g,e,rg,re = trial
    dt = e.time-old.time
    assert g.time==float(old.time+gamma*dt) and np.array_equal(g.birth,e.birth)
    states = [old]
    fields = [start]
    for k,(state,r) in enumerate(((g,rg),(e,re))):
        current = recover(o,state)
        result,C,D = physical(o,old,g,state,states[-1],fields[-1],current,r,dt,k,restricted)
        result.update(stage=k,time=state.time,dt=dt)
        states.append(state)
        fields.append(current)
        result.update(power(o,states,fields,dt))
        yield result,state,C,D,current


def audit(o,name):
    folder = root/"fe"/name
    log = []
    saved,coeff = [],[]
    sensitivity = Sensitivity(o)
    old = o.initial_state() if name=="ramp" else restore(folder/"start.npz",o)[0][1]
    start = recover(o,old)
    initial = old.slip[1217]
    for j,file in enumerate(sorted(folder.glob("step*.npz")),1):
        trial,grant = restore(file,o)
        for result,s,C,D,f in check_pair(o,old,trial,start):
            result.update(run=name,step=j,grant=len(grant),established=s.slip[1217]-initial,
                          max_rate=peak(s.V),dominant=np.argmax(abs(s.V)))
            if name!="ramp":
                coeff.append(sensitivity.evaluate(s,old if not result["stage"] else trial[0],f,result))
                saved.append(np.array([x[all_keys] for x in (C,D,s.slip,s.theta,s.travel,s.f,s.V)],float))
            log.append(result)
        start,old = f,trial[1]
    assert log
    table(directory/(name+".csv"),log)
    if saved:
        np.savez_compressed(directory/name,keys=all_keys,trace=saved,phase=coeff)
    print(name,len(log),log[-1]["count"],max(r["ratio"] for r in log),flush=True)


if __name__=="__main__":
    directory.mkdir(exist_ok=True)
    domain = ActivationPlane()
    for name in sys.argv[1:]:
        audit(domain,name)
