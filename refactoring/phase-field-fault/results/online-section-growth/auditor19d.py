"""One-way checks after a decision. This module never supplies a section."""
from time import process_time
import numpy as np
from sections19d import G
from screen19d import tie
from chart import magnitude, peak, wide
from steering import Steering, strain


class FullSearch:
    """Construct the complete guide independently of the candidate registry."""

    def __init__(self,spec):
        self.o = spec.plane()
        self.solver = Steering(self.o,spec)
        self.col = np.repeat(np.tile(np.arange(self.o.nx),self.o.ny),9)
        self.results = []

    def check(self,decision):
        o = self.o
        u,d,S,P = decision.u,decision.d,decision.S,decision.P
        virgin = ~decision.mask[self.col]
        eligible = virgin & o.allowed
        surface = o.direct(d) if decision.direct else o.variation(d)
        start = process_time()
        # Original unprojected stress recovery or the archived projected
        # trial action. Only the virgin part of this vector is used.
        if decision.direct:
            u,v = np.split(u[:o.nu],2)
            e,b = strain(o.metric)
            ex,ey = o.ax@u+P/G*e,o.ay@v-P/G*e
            shear = o.ay@u+o.ax@v+S/G+P/G*b
            Z = o.metric.cos2*shear+o.metric.sin2*(ey-ex)
            tau = G*Z.astype(wide)
            action = o.w*magnitude*tau*tau/(2*G)
        else:
            Z = S/G*o.metric.cos2+P/G*self.solver.modes.projected+o.B@u
            action = o.w*magnitude*(G*Z).astype(wide)**2/(2*G)
        rows = surface-o.N.T@action
        ratio = np.where(eligible,rows/o.mass,np.inf)
        value = ratio.min()
        ties = np.flatnonzero(ratio<=value+tie)
        losses = np.flatnonzero(eligible & (rows < -o.tol))
        cpu = process_time()-start
        result = decision.record
        tested = decision.queried[self.col]
        assert not np.any(tested & ~virgin)
        discrepancy = peak(((decision.rows-rows)/o.mass)[tested])
        slack = np.min((rows/o.mass-decision.bound)[virgin])
        assert discrepancy<tie and slack>=-tie,(result,discrepancy,slack)
        assert abs(value-result["minimum"])<tie
        assert result["ties"]==" ".join(map(str,ties)),(result,ties)
        assert result["losses"]==" ".join(map(str,losses)),(result,losses)
        assert np.all(decision.queried[self.col[ties]])
        assert np.all(decision.queried[self.col[losses]])
        wall = virgin & ~o.allowed
        exterior = (rows/o.mass)[wall].min()
        assert result["exterior"]<=exterior+tie
        assert (result["exterior"]>0)==(exterior>0)
        self.results.append(dict(**result,full_min=value,full_wall=exterior,
                                 discrepancy=discrepancy,slack=slack,full_cpu=cpu))


def expanded(o,state,ids):
    from material19d import gather
    return gather(state,ids,np.arange(o.ns))


def accept(auditor,spec,parent,trial,step):
    """Gate a proposed pair independently, after decisions and before publication."""
    from balance19c import audit, recover
    from verify19c import bounds
    from walls import location
    o,solver = auditor.o,auditor.solver
    old = expanded(o,parent.end,parent.labels)
    mid,end = [expanded(o,s,trial.labels) for s in (trial.mid,trial.end)]
    records,work,final = audit(spec,solver,old,recover(solver,old),mid,end)
    for r,s in zip(records,(mid,end)):
        assert all(0<=r.get(k,work.get(k))<limit for k,limit in bounds.items())
        assert r["components"]==1 and r["min_C"]>0 and r["wall_margin"]>0
        assert r["ratio_age"]<=.43
        assert peak(final["Q"][:,1:]-final["Q"][:,:1])*1.e6/G<1.e-9
        assert np.all(s.theta[trial.labels]>0)
    return [dict(step=step,**r,**work,**location(o,r["wall_row"])) for r in records]
