"""M on the positive equilibrium branch, with a separate B sticking interval."""
from dataclasses import asdict, dataclass
from math import asinh, sinh, exp, expm1, log
from pathlib import Path
import json
import sys

from scipy.optimize import brentq

from branch import reduction
from experiments import Case, cases, K, radiation, delay, a, b, pressure, cohesion
from front import save


@dataclass(frozen=True)
class State:
    U: float
    age: float
    distance: float


def age_after(parent,h,V,aging):
    if not aging:
        return parent.age
    x = h*abs(V)
    if x==0.:
        return parent.age+h
    return parent.age*exp(-x)-h*expm1(-x)/x


def strength(V,age):
    star = 2.*exp(-.75/a)*age**(-b/a)
    return pressure*a*asinh(V/star)


def gap(case,load,U):
    # Load measured from the formation stress to resolve entry into B sliding.
    return load-K*U+case.formation*reduction(U)


def balance(case,load,parent,aging,h=0.):
    """Find the midpoint velocity. h=0 solves instantaneous equilibrium."""
    if gap(case,load,parent.U)<=0:
        assert case.law=="B" or load==0.
        return 0.

    def residual(log_rate):
        V = exp(log_rate)
        U = parent.U+.5*h*V
        age = age_after(parent,.5*h,V,aging)
        rsf = strength(V,age)
        excess = max(0.,rsf-42*(1-reduction(U))) if case.law=="B" else rsf
        return excess+radiation*V-gap(case,load,U)

    high = log(2*(1.25-parent.U)/h) if h else 30.
    if residual(high)<0.:
        # A trial beyond the qualified branch cannot be used for interpolation.
        raise OverflowError
    return exp(brentq(residual,-110.,high,xtol=1.e-14))


def step(case,parent,load,slope,h,aging):
    V = balance(case,load+.5*slope*h,parent,aging,h)
    return State(parent.U+h*V,age_after(parent,h,V,aging),parent.distance+h*abs(V)),V


def defect(case,load,U,age,V):
    """Unmodified shear balance or distance to the admissible interval at rest."""
    traction = case.formation+load-K*U
    r = 1-reduction(U)
    F = 42*r if case.law=="B" else 0.
    required = traction-cohesion*r
    if V==0.:
        return max(0.,abs(required)-F)
    return abs(required-max(F,strength(V,age))-radiation*V)


def formation(case):
    # Split the first crossing of the virgin lower obstacle analytically.
    time = 0.
    S = 0.
    if case.pause and case.pause<case.formation:
        time = case.pause/case.slope+case.dwell
        S = case.pause
        assert max(S-(case.formation-cohesion),0.)**2 < cohesion**2
    time += (case.formation-S)/case.slope
    return State(0.,case.initial,0.),time


def zero(func,limit):
    return brentq(func,0.,limit,xtol=1.e-24,rtol=1.e-15)


def simulate(case,cap,retry=False):
    parent,elapsed = formation(case)
    aging = case.clock!="delay"
    if retry:
        original = json.dumps(asdict(parent))
        # Deliberately try a step across the first rate event, then discard it.
        trial,_ = step(case,parent,0.,case.slope,(133.-case.formation)/case.slope,aging)
        assert trial.U>0 and json.dumps(asdict(parent))==original
        parent = State(**json.loads(original))
    out = dict(**case.metadata(),cap=cap,formation=case.formation,start=elapsed,
               initial=parent.age,clock_start=elapsed if aging else -1.,
               hold_U=0.,hold_age=0.,hold_V=0.,hold_end_V=0.,hold_travel=0.,hold_end_age=0.)
    steps = rejected = 0
    peak = work = cohesive = friction = damping = error = 0.
    floor_step = 0.
    done = False
    for start,slope,length in case.segments():
        ramp = slope>0.
        x = 0.
        if not ramp:
            out.update(hold_U=parent.U,hold_age=parent.age,hold_V=V)
            entry = parent.distance
        while x<length:
            load = (start-case.formation)+slope*x
            h = min(length-x,cap/slope if ramp else cap*parent.age)

            def trial(duration):
                return step(case,parent,load,slope,duration,aging)

            def instantaneous(duration):
                candidate,_ = trial(duration)
                return balance(case,load+slope*duration,candidate,aging)

            while True:
                try:
                    end,mean = trial(h)
                    break
                except OverflowError:
                    h /= 2
                    rejected += 1

            # Locate the very short radiation-controlled B branch in relative load.
            if steps==0 and case.law=="B":
                def crossover(duration):
                    y,_ = trial(duration)
                    floor = 42*(1-reduction(y.U))
                    switch_rate = 2.*exp(-.75/a)*y.age**(-b/a)*sinh(floor/(pressure*a))
                    return gap(case,slope*duration,y.U)-radiation*switch_rate
                h = floor_step = zero(crossover,h)
                end,mean = trial(h)

            target = 1. if aging else delay
            crossed = end.distance>=target
            if crossed:
                h = zero(lambda z:trial(z)[0].distance-target,h)
                end,mean = trial(h)

            V = balance(case,load+slope*h,end,aging)
            S = case.formation+load+slope*h
            t = S-K*end.U
            assert end.U>=parent.U and end.age>0. and V>0.
            assert 0.<=reduction(parent.U)<=reduction(end.U)<1.
            for name,threshold in (("rate",.001),("peak",slope/K),("travel",.01)):
                if name!="peak" and name in out:
                    continue
                if name=="travel":
                    if end.U<threshold:
                        continue
                    z = zero(lambda z:trial(z)[0].U-threshold,h)
                else:
                    if V<threshold or not ramp or (name=="peak" and "peak" in out):
                        continue
                    z = zero(lambda z:instantaneous(z)-threshold,h)
                y,_ = trial(z)
                wall = case.formation+load+slope*z
                out.update({name:wall-K*y.U,name+"_time":elapsed+x+z,
                            name+"_S":wall,name+"_U":y.U})
                if name=="peak":
                    peak = out[name]
                    out["peak_age"] = y.age

            # Mean rate only in the discrete work. End rate only in equilibrium.
            Um = .5*(parent.U+end.U)
            age = age_after(parent,.5*h,mean,aging)
            tm = case.formation+load+.5*slope*h-K*Um
            r = 1-reduction(Um)
            floor = 42*r if case.law=="B" else 0.
            work += h*tm*slope/K
            cohesive += h*mean*cohesion*r
            friction += h*mean*max(floor,strength(mean,age))
            damping += h*mean**2*radiation
            error = max(error,defect(case,load+.5*slope*h,Um,age,mean),
                        defect(case,load+slope*h,end.U,end.age,V))
            parent = end
            steps += 1
            x += h
            if crossed:
                if aging:
                    done = True
                    break
                aging = True
                out["clock_start"] = elapsed+x
        if not ramp:
            out.update(hold_end_age=parent.age,hold_travel=parent.distance-entry,hold_end_V=V)
        elapsed += x
        if done:
            break
    assert done and abs(parent.distance-1.)<1.e-11 and peak>=t and parent.U==parent.distance
    assert error<1.e-10
    external = case.formation**2/(2*K)+work
    return dict(**out,steps=steps,rejected=rejected,floor_step=floor_step,raw=error,
                stop=elapsed,end_S=S,end_t=t,end_V=V,end_mean=mean,end_age=parent.age,
                distance=parent.distance,cohesive=cohesive,friction=friction,damping=damping,
                external=external,ledger=external-t*t/(2*K)-cohesive-friction-damping)


def arrest():
    # Known compatible point on B. Both event times lie inside proposed steps.
    case = Case("B",10.,"formation")
    parent = State(.2,3.7,.2)
    load = 3.
    duration = .5
    def margin(h):
        y,_ = step(case,parent,load,-10.,h,True)
        return gap(case,load-10.*h,y.U)
    crossing = zero(margin,duration)
    stopped,V = step(case,parent,load,-10.,crossing,True)
    assert V>0 and 0.<crossing<duration
    threshold = K*stopped.U-127*reduction(stopped.U)
    assert abs(load-10*crossing-threshold)<1.e-13
    base = load-10.*duration
    low,_ = step(case,stopped,threshold,-10.,duration-crossing,True)
    held,_ = step(case,low,base,0.,100.,True)
    restart = (threshold-base)/10.
    resumed,_ = step(case,held,base,10.,restart,True)
    end,V = step(case,resumed,threshold,10.,duration-restart,True)
    assert 0.<restart<duration and V>0
    assert stopped.U==low.U==held.U==resumed.U<end.U
    assert abs(resumed.age-stopped.age-100.-duration+crossing-restart)<1.e-12
    rows = []
    for label,t,y,S in (("slide",0.,parent,load),("arrest",crossing,stopped,threshold),
                        ("low",duration,low,base),("hold",duration+100.,held,base),
                        ("restart",duration+100.+restart,resumed,threshold),
                        ("end",2*duration+100.,end,load)):
        rate = balance(case,S,y,True) if label in ("slide","end") else 0.
        raw = defect(case,S,y.U,y.age,rate)
        assert raw<1.e-10 and y.distance==y.U
        rows.append(dict(event=label,time=t,S=S+127.,V=rate,raw=raw,**asdict(y)))
    return rows


if __name__=="__main__":
    out = Path(sys.argv[1])
    save(out,"arrest",arrest())
    rows,twins = [],[]
    for cap in (.1,.05,.025,.0125):
        for case in cases():
            row = simulate(case,cap)
            if not case.pause:
                control = row["peak"]
            if cap==.05 and case.slope==500. and case.pause==129.:
                twin = simulate(case,cap,True)
                assert row==twin
                twins.append(dict(**case.metadata(),cap=cap,rejected=1,difference=0.,
                                  start=row["start"],age=row["initial"],peak=row["peak"]))
            row["shift"] = row["peak"]-control
            rows.append(row)
    save(out,"midpoint",rows)
    save(out,"retry",twins)
