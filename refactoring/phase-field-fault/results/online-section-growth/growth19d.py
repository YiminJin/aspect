"""Solve only permitted sections. Search the whole DG grid after each stage."""
import ctypes
import os
import numpy as np
from sections19d import Layout, Registry, columns
from material19d import gather, proposed
from screen19d import screen, tie
from steering import Mechanics, Steering
from chart import loading, peak
from sparse19 import central
from propagate import minimum


class Growth(Steering):
    """The archived fixed-row method consumes a compact view at each attempt."""

    def __init__(self,bulk,spec,width=1,reverse=False):
        self.registry = Registry(bulk,width,reverse)
        self.spec = spec
        Mechanics.__init__(self,None,spec.pressure_MPa*1.e6,spec.birth_age)
        self.library = ctypes.CDLL(os.environ["UMFPACK"])
        self.parity = central(bulk)
        self.stop_cycles = True
        self.checks = []

    def bind(self,parent):
        bulk = self.registry.bulk
        formed = columns(parent.end.d,bulk)
        self.registry.prepare(formed,parent.pending)
        self.permitted = formed|parent.pending
        if self.o is None or not np.array_equal(self.permitted,self.layout_mask):
            self.o = Layout(self.registry,self.permitted)
            self.layout_mask = self.permitted
            self.modes = self.o.modes
        # Reproduce the archived linear subspace, including the change
        # after the 24 µs gate. Every nonzero branch uses the full grid.
        reduced = self.spec.alpha==0 or parent.end.time>=24.e-6-1.e-17
        self.lift = self.parity if reduced and not self.spec.dose_MPa else None
        return gather(parent.end,parent.labels,self.o.labels)

    def evaluate(self,parent,u,d,loads,h,target):
        rm,rd,f,V,data = super().evaluate(parent,u,d,loads,h,target)
        # The inherited stiffness classifier uses reduceat on all grid
        # columns. Give trailing empty ranges an end sentinel. No station
        # or bordered row is created there. Only permitted cells can move.
        phi,F,tau,Hp,denominator,A = data
        return rm,rd,f,V,(phi,F,tau,Hp,np.r_[denominator,0.],A)

    def search(self,u,d,loads,when,stage,surface,direct=False):
        result = screen(self.registry,self.permitted,u,d,*loads,when,stage,surface,direct)
        self.checks.append(result)
        return result.rows

    def stage(self,parent,previous,S,h,target,permitted):
        assert np.array_equal(permitted,self.permitted)
        stage = "mid" if h else "end"
        t = parent.time+h if h else parent.time+2*(previous.time-parent.time)
        try:
            u,d,f,V,rd,A = super().stage(parent,previous,S,h,target,permitted)
        except (ArithmeticError,RuntimeError):
            if self.unconverged is not None:
                values = self.unconverged
                d = values["phase"]
                self.search(values["pressure_and_displacement"],d,S,t,"failed_"+stage,self.o.variation(d))
            raise
        # Virgin columns are absent from the station contraction, so rd
        # there is exactly the complete AT1 surface row, including faces.
        eligible = self.search(u,d,S,t,stage,rd)
        return u,d,f,V,eligible,A

    def parent_minimum(self,old):
        loads = old.shear,self.spec.amplitude(old.time)
        rows = self.search(old.u,old.d,loads,old.time,"parent",self.registry.bulk.direct(old.d),True)
        return min(minimum(self.o,old,rows))

    def decide(self,parent,attempt):
        """Localize the first loss, always restoring the same incoming history."""
        self.checks = []
        self.registry.attempt = attempt
        old = self.bind(parent)
        o = self.o
        queue = parent.targets
        clock = queue[0]
        pending = np.zeros(o.nx,bool)
        signed = self.spec.dose_MPa!=0

        def probe(t,S):
            result = self.trial(old,t,S,parent.pending)
            mid,end = result[:2]
            assert np.array_equal(columns(mid.d,o),self.permitted)
            loading.check_increment(self.spec,self.N,old,mid,end)
            return result

        def violated(s,r):
            return (minimum(o,s,r)<-o.tol/o.mass).any()

        hi = probe(clock,self.spec.shear(clock))
        mid,end,rm,re = hi
        if not violated(end,re):
            if violated(mid,rm):
                raise ArithmeticError("earlier midpoint entry")
            return proposed(self.registry.bulk,parent,o.labels,mid,end,pending,queue[1:]),None,[]
        if parent.pending.any() and not signed:
            raise ArithmeticError("separate entries")

        upper = minimum(o,end,re)
        a,b = self.parent_minimum(old),min(upper)
        assert a>=-max(o.tol/o.mass) and b<0
        left,right = 0.,1.
        for count in range(60):
            if left>0 and 0<=a<2.e-9 and right-left<2.e-6:
                tied = np.flatnonzero((upper<=b+tie)&(lower<=a+tie))
                if len(tied):
                    break
            fraction = a/(a-b)
            t = left+(right-left)*fraction
            if fraction<1.e-6:
                t = left+min((right-left)/2,1.e-6)
            if fraction>1-1.e-6:
                t = right-min((right-left)/2,1.e-6)
            if count>=15 and (left==0 or right==1 or count%3==0):
                t = (left+right)/2
            # The neutral pilot interpolates S between the original end
            # values. The signed hold uses S(t) and evaluates P at both stages.
            when = old.time+t*((clock if signed else end.time)-old.time)
            S = self.spec.shear(when) if signed else old.shear+t*(end.shear-old.shear)
            candidate = probe(when,S)
            rows = minimum(o,candidate[1],candidate[3])
            value = min(rows)
            if value>=0:
                lo,left,a,lower = candidate,t,value,rows
            else:
                hi,right,b,upper = candidate,t,value,rows
        else:
            raise ArithmeticError(("entry",a,b,left,right))
        if violated(lo[0],lo[2]):
            raise ArithmeticError("earlier midpoint entry")
        events = []
        for i in tied:
            col = np.unravel_index(i,o.shape)[1]
            self.registry.get(col)
            pending[col] = True
            events.append(dict(row=i,column=col,lo=lo[1].time,hi=hi[1].time,
                               proposed=clock,probes=count,low=lower[i],high=upper[i]))
        return proposed(self.registry.bulk,parent,o.labels,*lo[:2],pending,queue),hi[:2],events
