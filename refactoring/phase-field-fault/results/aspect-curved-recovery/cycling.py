"""Record the unchanged Newton decisions, then challenge a cycle with a new starting point."""
from collections import deque
from time import perf_counter
from types import SimpleNamespace
import hashlib

import numpy as np
from scipy.optimize import brentq

from hold_fe import G, peak, write
from common import Coupled


def fingerprint(state):
    """Include all material fields, including accumulated pointwise variation.

    Hash in-memory bytes only for a before/after check on the same live arrays.
    Across processes compare numerical values (the six padding bytes can differ).
    """
    checksum = hashlib.sha256()
    for value in vars(state).values():
        checksum.update(np.ascontiguousarray(value).view(np.uint8))
    return checksum.digest()


class ObservedNewton(Coupled):
    """Keep the original corrections, classifications, line integrals and acceptance."""

    def __init__(self, plane, mode="original", folder=None):
        super().__init__(plane)
        self.folder = folder
        self.mode = mode
        self.attempts = []
        self.reactions = []
        self.iterates = []
        self.seeds = []
        self.probes = []
        self.search = []
        self.brackets = {}
        self.last = deque(maxlen=4)
        self.watch = ((3644,287),(4131,2084)) if plane.nx==36 else ()

    def dump(self, folder):
        for name,rows in (("trials.csv",self.attempts),("rows.csv.gz",self.reactions),
                          ("iterations.csv.gz",self.iterates),("seeds.csv",self.seeds),
                          ("scalar.csv.gz",self.probes),("backtrack.csv.gz",self.search)):
            if rows:
                write(folder/name,rows)

        for pair,values in self.brackets.items():
            np.savez_compressed(folder/f"bracket{pair}",**values)

    def evaluate(self, parent, u, d, shear, h, base):
        result = super().evaluate(parent,u,d,shear,h,base)
        self.point = (u,d)
        self.residual = result
        self.problem = (parent,shear,h,base)
        return result

    def changed(self, action, before, after, rd, rows=()):
        """Signed variations before classification, pivot or a crossing correction."""
        d = self.point[1]
        for i in np.union1d(np.flatnonzero(before!=after),np.array(rows,dtype=int)):
            self.reactions.append(dict(pair=self.pairs,time=self.time,iteration=self.iterations,
                                       factor=self.corrections,action=action,row=i,free_in=int(before[i]),
                                       free_out=int(after[i]),lower=self.lower[i],d=d[i],
                                       reaction=rd[i],tolerance=self.domain.tol[i]))
        self.mask = after.copy()

    def classify(self, free, converged):
        u,d = self.point
        rm,rd,f,V,data = self.residual
        ratios = abs(rd)/self.domain.tol
        worst = np.argmax(np.where(free,ratios,-1))
        self.changed("classify",self.mask,free,rd,[worst,*(i for i,_ in self.watch)])
        entry = dict(pair=self.pairs,time=self.time,stage=self.stage,iteration=self.iterations,
                     factor=self.corrections,count=free.sum(),mixed=peak(rm),worst=worst,
                     reaction=rd[worst],ratio=ratios[worst],converged=int(converged))
        if self.watch:
            _,_,h,base = self.problem
            C = self.o.integral(data[1]*self.o.R)/G
            for i,key in self.watch:
                entry.update({f"d{i}":d[i],f"r{i}":rd[i],f"C{key}":C[key],f"f{key}":f[key],
                              f"V{key}":V[key],f"slip{key}":base.slip[key]+h*V[key]})
        self.iterates.append(entry)
        self.last.append((u,d,rd,free.copy()))

    def pivot(self, free, lower, d, rd, length):
        assert self.point[1] is d and self.residual[1] is rd
        self.classify(free,False)
        super().pivot(free,lower,d,rd,length)
        self.changed("pivot",self.mask,free,rd)

    def correction(self, rm, rd, data, free):
        assert np.array_equal(free,self.mask)
        du,delta = super().correction(rm,rd,data,free)
        # The caller removes the crossing rows before repeating the constrained solve.
        remaining = free.copy()
        remaining[free] = self.point[1][free]+delta >= self.lower[free]
        if not np.array_equal(remaining,free):
            self.changed("crossing",free,remaining,rd)
        return du,delta

    def solve(self, parent, previous, time, h, target, live):
        self.last.clear()
        self.time = time
        self.stage = "g" if previous is parent else "e"
        self.lower = previous.d
        earlier = self.incoming_stage if previous is parent else parent
        self.mask = previous.d>earlier.d
        self.reference_guess = self.guesses.get(time)
        if self.reference_guess is None and self.mode in ("incoming","unpivoted"):
            self.reference_guess = SimpleNamespace(time=time,u=previous.u,d=previous.d)
        result = super().solve(parent,previous,time,h,target,live)
        rd = self.residual[1]
        self.classify(self.allowed & ((result[1]>self.lower)|(rd<-.5*self.domain.tol)),True)
        return result

    def trial(self, parent, end, pending, relax=False):
        """At most one replacement per stage. Rebuild g and e from n on every retry."""
        self.guesses = {}
        snapshot = fingerprint(parent),fingerprint(self.incoming_stage),np.asarray(pending).copy()
        while True:
            start = perf_counter()
            factors = self.corrections
            evaluations = self.iterations
            failure = None
            try:
                result = super().trial(parent,end,pending,relax)
            except ArithmeticError as exception:
                failure = exception
            finally:
                assert snapshot[0]==fingerprint(parent) and snapshot[1]==fingerprint(self.incoming_stage)
                assert np.array_equal(snapshot[2],pending)
            self.attempts.append(dict(pair=self.pairs,parent=parent.time,end=end,time=self.time,
                                      stage=self.stage,seeds=len(self.guesses),limit=int(failure is not None),
                                      factors=self.corrections-factors,evaluations=self.iterations-evaluations,
                                      unchanged=1,seconds=perf_counter()-start))
            if failure is None:
                return result
            print("Limit",self.attempts[-1],flush=True)
            if (self.mode=="original" or failure.args[0][0]!="Newton" or self.time in self.guesses
                    or len(self.guesses)>=2 or not self.reseed()):
                raise failure
            if self.folder:
                self.dump(self.folder)

    def reseed(self):
        """Probe a phase equation with fixed stage base and material membership."""
        if len(self.last)!=4:
            return False
        left,right = self.last[-2],self.last[-1]
        repeat = all(np.array_equal(self.last[i][3],self.last[i+2][3]) for i in (0,1))
        u0,d0,r0,free0 = left
        u1,d1,r1,free1 = right
        alternating = free0 & free1 & (r0*r1<0) & (d0!=d1)
        merit = np.where(alternating,abs(r1-r0)/self.domain.tol,0)
        i = int(merit.argmax())
        if not repeat or merit[i]<=1:
            return False
        self.brackets[self.pairs] = dict(time=self.time,lower=self.lower,u0=u0,d0=d0,r0=r0,free0=free0,
                                         u1=u1,d1=d1,r1=r1,free1=free1)
        if self.mode=="opposite":
            # An independent choice among bracketed rows, approached in reverse.
            candidates = np.flatnonzero(merit>1)
            if len(candidates)>1:
                i = int(max(candidates,key=lambda j:abs(i-j)))
            u0,d0,r0,u1,d1,r1 = u1,d1,r1,u0,d0,r0
        parent,shear,h,base = self.problem
        start = perf_counter()
        first = len(self.probes)

        def fields(q):
            if q==0:
                return u0,d0
            if q==1:
                return u1,d1
            return u0+q*(u1-u0),d0+q*(d1-d0)

        def probe(q):
            u,d = fields(q)
            assert np.all(d>=self.lower) and max(d)<1
            rm,rd,_,_,_ = Coupled.evaluate(self,parent,u,d,shear,h,base)
            self.probes.append(dict(pair=self.pairs,time=self.time,row=i,weight=q,reaction=rd[i],
                                    d=d[i],mixed=peak(rm),ratio=self.domain.violation(d,self.lower,rd)))
            return rd[i]

        q = brentq(probe,0.,1.)
        u,d = fields(q)
        assert 0<q<1 and self.probes[first]["reaction"]==r0[i] and self.probes[first+1]["reaction"]==r1[i]
        count = self.corrections
        if self.mode in ("guard","opposite","incoming","unpivoted"):
            u,d = self.safeguard(u,d)
        self.guesses[self.time] = SimpleNamespace(time=self.time,u=u,d=d)
        self.seeds.append(dict(pair=self.pairs,time=self.time,stage=self.stage,row=i,weight=q,
                               first=r0[i],second=r1[i],lower=self.lower[i],d0=d0[i],d1=d1[i],
                               probes=len(self.probes)-first,factors=self.corrections-count,seconds=perf_counter()-start))
        print("Seed",self.seeds[-1],flush=True)
        return True

    def measure(self, d, residual):
        """Scaled mixed equation and KKT defects on the entire permitted problem.

        A negative reaction on a held row counts, including rows omitted by a pivot.
        Non-permitted cells are checked after the solve in the virgin test.
        """
        rm,rd = residual[:2]
        phase = np.where(d>self.lower,abs(rd),np.maximum(-rd,0))/self.domain.tol
        worst = np.argmax(np.where(self.allowed,phase,-1))
        return max(peak(rm)/2.e-18,phase[worst]),worst

    def safeguard(self, u, d):
        """Generate an initial iterate only, with at most twelve damped Newton steps."""
        parent,shear,h,base = self.problem
        lower = self.lower

        def evaluate(u,d):
            assert np.all(d>=lower) and d.max()<1
            return Coupled.evaluate(self,parent,u,d,shear,h,base)

        for step in range(12):
            result = evaluate(u,d)
            merit,worst = self.measure(d,result)
            if merit<.5:
                break
            rm,rd,_,_,data = result
            free = self.allowed & ((d>lower)|(rd<-.5*self.domain.tol))
            self.point = u,d
            self.changed("seed classification",self.mask,free,rd,[worst])
            # Test whether postponing a competing row on a stiff ray is
            # responsible for a stalled search. Only change the direction
            # used for seeding. The fresh Newton solve keeps its own pivot.
            if self.mode!="unpivoted":
                Coupled.pivot(self,free,lower,d,rd,data[4])
                self.changed("seed pivot",self.mask,free,rd)
            # Obtain the same feasible full update as in Coupled.solve.
            # As in that solve, reassemble after each bound crossing.
            current = d
            while True:
                if np.any((current>lower)&~free):
                    current = np.where(free,current,lower)
                    self.point = u,current
                    rm,rd,_,_,data = evaluate(u,current)
                du,delta = Coupled.correction(self,rm,rd,data,free)
                full = lower.copy()
                full[free] = current[free]+delta
                crossing = full<lower
                if not crossing.any():
                    break
                free[crossing] = False
                self.changed("seed crossing",self.mask,free,rd)
            for j in range(17):
                scale = 2.**-j
                test_u = u+scale*du
                test_d = full if j==0 else d+scale*(full-d)
                if test_d.max()>=1:
                    continue
                trial = evaluate(test_u,test_d)
                after,index = self.measure(test_d,trial)
                self.search.append(dict(pair=self.pairs,time=self.time,step=step,scale=scale,before=merit,
                                        after=after,worst=worst,row=index,reaction=trial[1][index],
                                        mixed=peak(trial[0]),d=test_d[index],accepted=int(after<merit)))
                if after<merit:
                    u,d = test_u,test_d
                    break
            else:
                break
        return u,d
