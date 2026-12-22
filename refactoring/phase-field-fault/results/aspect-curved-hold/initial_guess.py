"""Challenge the Newton cycle with a different initial guess on the same equations."""
import argparse
from collections import deque
from types import SimpleNamespace

import numpy as np
from scipy.optimize import brentq

from hold_fe import ActivationPlane, root, same, solve, state, read, write, restore
from common import Coupled


class SecondGuess(Coupled):
    """Try each starting guess at most once. Only u and d enter the guess."""
    def __init__(self,plane,fraction,per_stage):
        super().__init__(plane)
        self.fraction = fraction
        self.per_stage = per_stage
        self.retries = []
        self.last = deque(maxlen=2)

    def evaluate(self,parent,u,d,*rest):
        self.iterate = (u,d)
        self.problem = (parent,rest)
        return super().evaluate(parent,u,d,*rest)

    def pivot(self,free,lower,d,rd,length):
        u,current = self.iterate
        assert current is d
        self.last.append((u,d,rd,free.copy()))
        super().pivot(free,lower,d,rd,length)

    def solve(self,parent,previous,time,h,target,live):
        self.reference_guess = self.guesses.get(time)
        return super().solve(parent,previous,time,h,target,live)

    def trial(self,parent,end,pending,relax=False):
        self.guesses = {}
        start = len(self.retries)
        while True:
            self.last.clear()
            before = self.corrections
            try:
                pair = super().trial(parent,end,pending,relax)
            except ArithmeticError as failure:
                if self.guesses:
                    self.retries[-1]["retry_factors"] = self.corrections-before
                kind,time = failure.args[0][:2]
                if kind!="Newton" or time in self.guesses or (self.guesses and not self.per_stage):
                    raise
                self.pick_guess(parent,end,time,self.corrections-before)
            else:
                if self.guesses:
                    self.retries[-1]["retry_factors"] = self.corrections-before
                    for record in self.retries[start:]:
                        record["recovered"] = 1
                return pair

    def pick_guess(self,parent,end,time,failed_factors):
        (u0,d0,r0,free0),(u1,d1,r1,free1) = self.last
        # A large reaction of opposite signs at the last two iterates
        # motivates an interior guess. No active set is carried over.
        alternating = free0 & free1 & (r0*r1<0) & (d0!=d1)
        merit = np.where(alternating,abs(r1-r0)/self.domain.tol,0)
        row = merit.argmax()
        assert merit[row]>1
        a = self.fraction
        calls = 0
        if a==0:
            a = r0[row]/(r0[row]-r1[row])
        if a<0:
            # Interpolate trials only. The physical time, base slip, age
            # and KKT tests of the new pair remain unchanged.
            previous,args = self.problem
            def residual(weight):
                nonlocal calls
                calls += 1
                u = u0+weight*(u1-u0)
                d = d0+weight*(d1-d0)
                return super(SecondGuess,self).evaluate(previous,u,d,*args)[1][row]
            a = brentq(residual,0.,1.)
        assert 0<a<1
        self.guesses[time] = SimpleNamespace(time=time,u=u0+a*(u1-u0),d=d0+a*(d1-d0))
        self.retries.append(dict(parent=parent.time,end=end,time=time,row=row,first=r0[row],
                                 second=r1[row],fraction=a,probes=calls,d0=d0[row],d1=d1[row],recovered=0,
                                 failed_factors=failed_factors))
        print("New initial guess",self.retries[-1],flush=True)


def repeat(source,destination,fraction,previous,per_stage):
    plane = ActivationPlane(n=4)
    folder = root/source
    times = np.loadtxt(folder/"targets.txt",ndmin=1)
    incoming = state(plane,previous or source)
    if previous:
        same(restore(folder/"start.npz",plane)[0],incoming[0])
    else:
        times = times[times>incoming[0][1].time]
    assert len(times)
    solver = SecondGuess(plane,fraction,per_stage)
    out = root/destination
    try:
        solve(plane,destination,incoming,times,solver=solver)
    finally:
        if solver.retries:
            write(out/"initial_guess.csv",solver.retries)
        same(state(plane,previous or source)[0],incoming[0])
        if previous:
            records = read(folder/"stages.csv.gz")
            assert read(out/"stages.csv.gz")[:len(records)]==records
            repeated,permission = restore(out/f"pair{len(records)//2}.npz",plane)
            accepted = state(plane,source)
            same(repeated,accepted[0])
            assert np.array_equal(permission,accepted[1])


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source")
    p.add_argument("destination")
    p.add_argument("--fraction",type=float,default=.5,help="Zero uses a secant. Negative uses a scalar zero.")
    p.add_argument("--previous",help="Repeat the entire block including its accepted prefix.")
    p.add_argument("--per-stage",action="store_true",help="Permit a new guess at each distinct stage.")
    a = p.parse_args()
    repeat(a.source,a.destination,a.fraction,a.previous,a.per_stage)
