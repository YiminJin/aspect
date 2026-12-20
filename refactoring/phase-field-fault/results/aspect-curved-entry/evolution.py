"""Free FE solution. Use only the load schedule and an immutable Cartesian section map."""
import ctypes
from dataclasses import replace
import os
import resource
from types import SimpleNamespace
from time import perf_counter
from pathlib import Path
import sys
import numpy as np
from scipy import sparse as sp

from plane import Plane, State, Mechanics, wide, G, ell, magnitude, b, Dc, eta, peak, age, balance, compression


def window(parts=1, shifted=False):
    """Piecewise uniform durations. No physical entry time in this schedule."""
    base = np.arange(44*8,46*8+3)*8.e-6/512
    result = []
    for left,right in zip(base[:-1],base[1:]):
        fractions = (np.arange(parts)+.5)/parts if shifted else np.arange(1,parts)/parts
        result.extend(left+(right-left)*fractions)
        result.append(right)
    return result


def ramp():
    for j in range(44):
        n = 8 if j < 6 else 1
        for k in range(1,n+1):
            yield (j+k/n)*8.e-6/64


def gate(o, live, rows):
    margin = np.where(o.allowed & ~o.eligible(live),rows/o.mass,np.inf)
    assert min(rows[~o.allowed])>0
    return margin.min(),np.flatnonzero(margin<=margin.min()+1.e-12)


class Equations(Mechanics):
    """Only cells allowed to vary are needed *during* the Newton iteration.
    Reassemble all blocked phase rows on each converged stage, also on probes.
    """
    def __init__(self, plane):
        super().__init__(plane,compression,1.)
        self.domain = plane
        self.library = ctypes.CDLL(os.environ["UMFPACK"])
        self.pairs = 0
        self.selected = None

    def restrict(self, live):
        o = self.domain
        if np.array_equal(self.selected,live):
            return
        self.selected = live.copy()
        self.allowed = o.eligible(live)
        use = np.flatnonzero(self.allowed.reshape(-1,9).any(axis=1)[o.cell])
        self.pick = use
        station = o.station[use]
        line = sp.csr_matrix((o.rays.line[use],(station,np.arange(len(use)))),shape=(o.ns,len(use)))
        self.o = SimpleNamespace(ns=o.ns, K=o.K, N=o.N[use], B=o.B[use], ds=o.ds,
                                 metric=SimpleNamespace(cos2=o.metric.cos2[use]),
                                 R=o.R[use],station=station,w=o.w[use],L=o.L,
                                 variation=o.variation,cell=o.cell[use],integral=line.dot)

    def pivot(self, free, lower, d, rd, length):
        # One pivot for each connected group of rows sharing a stiff ray.
        o = self.domain
        waiting = np.flatnonzero(free & (d==lower))
        stiff = length < np.sqrt(np.finfo(float).eps)*ell
        if not waiting.size or not stiff[self.selected].any():
            return
        occupied = np.zeros(o.ns,bool)
        for i in np.flatnonzero(free & (d>lower) & (abs(rd)>=.96*o.tol)):
            occupied[o.meet[i//9].indices] = True
        for i in waiting[np.argsort(rd[waiting])]:
            keys = o.meet[i//9].indices
            keys = keys[stiff[keys]]
            if occupied[keys].any():
                free[i] = False
            else:
                occupied[keys] = True

    def solve(self, parent, previous, time, h, target, live):
        self.restrict(live)
        o = self.domain
        shear = float(time)*(82.e6/8.e-6)
        lower = previous.d
        u,d = previous.u.copy(),lower.copy()
        if not h:
            u += previous.u-parent.u
            d += previous.d-parent.d
        self.calls += 1
        for iteration in range(60):
            self.iterations += 1
            rm,rd,f,speed,data = self.evaluate(parent,u,d,shear,h,target)
            free = self.allowed & ((d>lower)|(rd<-.5*o.tol))
            if peak(rm)<2.e-18 and peak(rd[free]/o.tol[free])<.96:
                # All points excluded during Newton have d=0 but may carry R f.
                # Recompute their full drive with the Cartesian fracture rows.
                tau = (shear*o.metric.cos2+G*(o.B@u)-o.R*f[o.station])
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

    def trial(self, parent, end, pending):
        self.pairs += 1
        o = self.domain
        start = parent.time
        h = (end-start)/2
        permitted = parent.theta>0
        permitted[pending] = True
        um,dm,fm,V,rm,Am = self.solve(parent,parent,start+h,h,None,permitted)
        live = o.live(dm)
        assert not np.any(live & ~permitted) and np.max(abs(V))*h<=.43*Dc
        fresh = live & (parent.theta==0)
        birth = np.where(fresh,start,parent.birth)
        initial = np.where(parent.theta>0,parent.theta,1.)
        theta = lambda t: np.where(live,age(initial,V,t),0.)
        phi = self.o.N@parent.d
        H = magnitude*phi*(1+phi)/(1-phi)**2
        before = np.zeros_like(Am)
        before[self.pick] = H/(1+H)*(parent.shear/G*self.o.metric.cos2+self.o.B@parent.u-
                                      self.o.R*parent.f[self.o.station]/G)
        load = 82.e6/8.e-6
        mid = State(start+h,load*(start+h),um,dm,fm,V,theta(h),parent.slip+h*V,
                    parent.travel+h*abs(V),parent.local+abs(Am-before),birth)
        target = parent.slip+2*h*V
        ue,de,fe,_,re,Ae = self.solve(parent,mid,end,0.,target,live)
        speed = np.zeros_like(V)
        speed[live] = balance(self.N,theta(2*h)[live],0.,np.ones(live.sum()),fe[live])[0]
        assert np.array_equal(live,o.live(de))
        endpoint = State(end,load*end,ue,de,fe,speed,theta(2*h),target,
                         parent.travel+2*h*abs(V),mid.local+abs(Ae-Am),birth)
        return mid,endpoint,rm,re


def locate(solver, old, proposal, parent_rows):
    o = solver.domain
    live = old.theta>0
    left,right = old.time,proposal[1].time
    duration = right-left
    a,_ = gate(o,live,parent_rows)
    b,_ = gate(o,live,proposal[3])
    assert a>=0 and b<0
    low,high = None,proposal
    for j in range(60):
        if low and 0<=a<3.e-13 and right-left<2.e-6*duration:
            low_ties,high_ties = gate(o,live,low[3])[1],gate(o,live,high[3])[1]
            ties = np.intersect1d(low_ties,high_ties)
            assert len(ties)>0 and gate(o,live,low[2])[0]>=0 and b<0
            return low,high,ties
        t = float(left+(right-left)*(a-1.e-13)/(a-b))
        if low and a<3.e-13:
            t = left+1.e-6*duration
        if not left<t<right:
            t = (left+right)/2
        assert left<t<right
        trial = solver.trial(old,t,[])
        margin,_ = gate(o,live,trial[3])
        if margin<0:
            high,right,b = trial,t,margin
        else:
            low,left,a = trial,t,margin
    raise ArithmeticError(("localization",left,right,a,b))


def save(path, pair, pending):
    # Sparse storage of point variation on the exact array. Never interpolate.
    data = dict(pending=pending)
    for label,state,rows in zip(("m","e"),pair[:2],pair[2:]):
        data[label+"rows"] = rows
        for key,value in vars(state).items():
            if key=="local":
                indices = np.flatnonzero(value)
                data[label+"ids"] = indices
                value = value[indices]
            data[label+key] = value
    np.savez_compressed(path,**data)


def restore(path,o):
    result = []
    rows = []
    with np.load(path) as record:
        for label in ("m","e"):
            data = {key:record[label+key] for key in State.__annotations__}
            local = np.zeros(len(o.station),wide)
            local[record[label+"ids"]] = data["local"]
            data.update(local=local,time=float(data["time"]),shear=float(data["shear"]))
            result.append(State(**data))
            rows.append(record[label+"rows"])
        return (*result,*rows),record["pending"]


def integrate(o, path, times, parent=None):
    path.mkdir()
    solver = Equations(o)
    if parent:
        pair,pending = restore(parent,o)
        old,rows = pair[1],pair[3]
    else:
        old = o.initial_state()
        rows = o.direct(old.d)
        pair,pending = (old,old,rows,rows),np.empty(0,int)
    save(path/"start",pair,pending)
    start = perf_counter()
    j = 0
    for time in times:
        while old.time<time:
            before = perf_counter()
            trial = solver.trial(old,time,pending)
            j += 1
            lo,ties = gate(o,trial[1].theta>0,trial[3])
            tol = max(o.tol/o.mass)
            grant = np.empty(0,int)
            if lo < -tol:
                assert not len(pending),("overlap",old.time,time,ties,lo)
                save(path/f"rejected{j:03}",trial,grant)
                trial,high,ties = locate(solver,old,trial,rows)
                grant = np.flatnonzero((o.meet[ties//9].sum(axis=0).A1>0)&(old.theta==0))
                save(path/f"high{j:03}",high,grant)
                print("entry",j,trial[1].time,high[1].time,ties,grant.size,flush=True)
            mid,end,rm,re = trial
            for s,r,obstacle in ((mid,rm,old.d),(end,re,mid.d)):
                assert o.violation(s.d,obstacle,r)<1,(j,s.time,o.violation(s.d,obstacle,r))
            save(path/f"step{j:03}",trial,grant)
            old,rows,pending = end,re,grant
            print("step",j,old.time,lo,np.count_nonzero(old.theta),solver.pairs,solver.corrections,
                  solver.iterations,perf_counter()-before,perf_counter()-start,solver.factor,solver.assembly,
                  resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    assert not len(pending)


if __name__=="__main__":
    out = Path(os.environ["z"])
    name,strike,normal,parts,shift = sys.argv[1:6]
    grid = Plane(int(strike),int(normal))
    parent = Path(sys.argv[6]) if len(sys.argv)>6 else None
    times = ([] if parent else list(ramp()))+window(int(parts),int(shift))
    integrate(grid,out/name,times,parent)
