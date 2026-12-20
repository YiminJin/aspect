"""Coupled TR-BDF2 stages on the unchanged independent curved FE operators, in SI."""
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/"aspect-curved-activation"))
from activation_plane import ActivationPlane
from windows import root, tips, keys, partition
from evolution import Equations, gate, save, restore, ramp, window
from plane import State, a, b, Dc, eta, compression, G, magnitude, peak, wide
from check_entry import table

gamma = 2-np.sqrt(wide(2))
alpha = gamma/2
weight = 1/(2*(2-gamma))
extrapolate = 1/(gamma*(2-gamma))


def ageing(theta,velocity):
    return 1-abs(velocity)*theta/Dc


def rate_scale(theta):
    return 2.e-6*np.exp(-(.75+b*np.log(theta))/a)


def resistance(speed,age_base,h):
    """The implicit age is eliminated at fixed base. Return total derivative in Pa s/m."""
    z = h*abs(speed)/Dc
    theta = (age_base+h)/(1+z)
    scale = rate_scale(theta)
    force = compression*a*np.arcsinh(speed/scale)+eta*speed
    slope = eta+compression*(a-b*z/(1+z))/np.hypot(speed,scale)
    return force,slope


def invert(base,h,C,right):
    """Solve h V + C f = right in a bracket on asinh(|V| / v_star)."""
    assert np.all(base>0) and h>0
    target = abs(right)
    scale = rate_scale(base+h)
    hi = np.arcsinh(target/((h+eta*C)*scale))
    lo = np.zeros_like(hi)
    x = np.minimum(hi,target/(C*compression*a))
    for _ in range(50):
        v = scale*np.sinh(x)
        f,slope = resistance(v,base,h)
        residual = h*v+C*f-target
        done = abs(residual)<=2.e-14*target
        if done.all():
            if min(slope)<=0:
                raise ArithmeticError("Nonpositive rate slope")
            return np.sign(right)*v,np.sign(right)*f,slope
        lo = np.where(residual<0,x,lo)
        hi = np.where(residual>0,x,hi)
        trial = x-residual/((h+C*slope)*np.hypot(scale,v))
        x = np.where(done,x,np.where((lo<trial)&(trial<hi),trial,(lo+hi)/2))
    raise ArithmeticError(("Section return",peak(residual)))


@dataclass
class Base:
    slip: np.ndarray
    age: np.ndarray
    travel: np.ndarray


def stage_base(parent,dt,internal=None):
    # An unformed permission is only a possible right limit. Discard it
    # without creating an age or clock unless the positive solve forms it.
    theta = np.where(parent.theta>0,parent.theta,1.)
    v = parent.V
    if internal is None:
        return Base(parent.slip+alpha*dt*v,theta+alpha*dt*ageing(theta,v),
                    parent.travel+alpha*dt*abs(v))
    g = internal
    return Base(parent.slip+weight*dt*(v+g.V),
                theta+weight*dt*(ageing(theta,v)+ageing(g.theta,g.V)),
                parent.travel+weight*dt*(abs(v)+abs(g.V)))


class Coupled(Equations):
    """Reuse the restricted FE assembly, pivot, bordered tangent and direct solver."""
    def evaluate(self,parent,u,d,shear,h,base):
        o = self.o
        phi = o.N@d
        H = magnitude*phi*(1+phi)/(1-phi)**2
        Hp = magnitude*(1+3*phi)/(1-phi)**3
        F = H/(1+H)
        Z = shear/G*o.metric.cos2+o.B@u
        C = o.integral(F*o.R)/G
        D = o.integral(F*Z)
        live = C>0
        f = np.zeros_like(C)
        speed = np.zeros_like(C)
        # Use the one-sided derivative on a permitted intact row. At
        # positive C the same denominator includes the age derivative.
        slope = eta+compression*a/rate_scale(base.age+h)
        speed[live],f[live],slope[live] = invert(base.age[live],h,C[live],D[live]-base.slip[live])
        length = G*(C+h/slope)
        tau = (G*Z-f[o.station]*o.R)/(1+H)
        plastic = H*tau/G
        mixed = o.K@u-o.B.T@(o.w*plastic)
        phase = o.variation(d)-o.N.T@(o.w*Hp*tau**2/(2*G))
        return mixed,phase,f,speed,(phi,F,tau,Hp,length,plastic)

    incoming_stage = None
    reference_guess = None

    def solve(self,parent,previous,time,h,target,live):
        """Predict with the last physical increment, then test every original KKT row."""
        self.restrict(live)
        o = self.domain
        shear = float(time)*(82.e6/8.e-6)
        lower = previous.d
        u,d = previous.u.copy(),lower.copy()
        earlier = self.incoming_stage if previous is parent else parent
        if earlier is not None and previous.time>earlier.time:
            scale = (time-previous.time)/(previous.time-earlier.time)
            predictor = scale*(previous.d-earlier.d)
            if np.all(predictor>=0) and max(d+predictor)<1:
                d += predictor
                u += scale*(previous.u-earlier.u)
        if self.reference_guess is not None and time==self.reference_guess.time:
            u,d = self.reference_guess.u.copy(),self.reference_guess.d.copy()
        self.calls += 1
        for iteration in range(60):
            self.iterations += 1
            rm,rd,f,speed,data = self.evaluate(parent,u,d,shear,h,target)
            free = self.allowed & ((d>lower)|(rd<-.5*o.tol))
            if peak(rm)<2.e-18 and peak(rd[free]/o.tol[free])<.96:
                tau = shear*o.metric.cos2+G*(o.B@u)-o.R*f[o.station]
                tau[self.pick] = data[2]
                factor = np.full(len(tau),magnitude,dtype=wide)
                factor[self.pick] = data[3]
                rows = o.direct(d)-o.N.T@(o.w*factor*tau**2/(2*G))
                local = np.zeros(len(o.w),wide)
                local[self.pick] = data[-1]
                return u,d,f,speed,rows,local
            self.pivot(free,lower,d,rd,data[4])
            while True:
                if np.any((d>lower)&~free):
                    d = np.where(free,d,lower)
                    rm,rd,_,_,data = self.evaluate(parent,u,d,shear,h,target)
                du,delta = self.correction(rm,rd,data,free)
                trial = lower.copy()
                trial[free] = d[free]+delta
                crossing = trial<lower
                if not crossing.any():
                    break
                free[crossing] = False
            assert trial.max()<1
            u,d = u+du,trial
        raise ArithmeticError(("Newton",time,h,peak(rm),peak(rd[free])))

    def stage_state(self,parent,obstacle,clock,h,base,permitted):
        assert min(base.age)>0
        o = self.domain
        u,d,f,V,rows,A = self.solve(parent,obstacle,clock,h,base,permitted)
        live = o.live(d)
        assert not np.any(live & ~permitted) and not np.any((parent.theta>0)&~live)
        assert peak(V)*h/Dc<=.43
        birth = np.where(live & (parent.theta==0),parent.time,parent.birth)
        theta = np.where(live,(base.age+h)/(1+h*abs(V)/Dc),0.)
        slip = base.slip+h*V
        travel = base.travel+h*abs(V)
        assert not np.any((slip!=0)&~live)
        state = State(clock,clock*(82.e6/8.e-6),u,d,f,V,theta,slip,travel,None,birth)
        return state,rows,A

    def trial(self,parent,end,pending,relax=False):
        self.pairs += 1
        dt = end-parent.time
        assert dt>0
        h = alpha*dt
        permitted = parent.theta>0
        permitted[pending] = True
        clock = float(parent.time+gamma*dt)
        assert parent.time<clock<end
        g,rg,Ag = self.stage_state(parent,parent,clock,h,stage_base(parent,dt),permitted)
        # Reconstruct the incoming point field in the same direct measure.
        phi = self.o.N@parent.d
        H = magnitude*phi*(1+phi)/(1-phi)**2
        before = np.zeros_like(Ag)
        before[self.pick] = H/(1+H)*(parent.shear/G*self.o.metric.cos2+self.o.B@parent.u-
                                      self.o.R*parent.f[self.o.station]/G)
        g.local = parent.local+abs(Ag-before)
        live = g.theta>0
        e,re,Ae = self.stage_state(parent,parent if relax else g,end,h,stage_base(parent,dt,g),live)
        assert np.array_equal(e.theta>0,live)
        e.local = g.local+abs(Ae-Ag)
        return g,e,rg,re


class Unpredicted(Coupled):
    """C2 initial iterate, used for the incoming ramp and pivot failure controls."""
    solve = Equations.solve


if __name__=="__main__":
    o = ActivationPlane()
    solver = Unpredicted(o)
    parent = o.initial_state()
    target = root/"fe/ramp"
    target.mkdir()
    for j,time in enumerate(list(ramp())+[x for x in window() if x<=5.71875e-6],1):
        pair = solver.trial(parent,time,[])
        g,e,rg,re = pair
        for s,previous,r in ((g,parent,rg),(e,g,re)):
            assert o.violation(s.d,previous.d,r)<1 and gate(o,s.theta>0,r)[0]>0
        save(target/f"step{j:03}",pair,np.empty(0,int))
        parent = e
        print(j,time,solver.corrections,solver.factor,peak(e.V),gate(o,e.theta>0,re)[0],flush=True)
    assert j==100
