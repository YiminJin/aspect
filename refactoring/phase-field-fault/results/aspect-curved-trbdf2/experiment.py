"""Bounded FE schedules. Keep accepted states immutable through search, veto and local splitting."""
import resource
import sys
from time import perf_counter
import numpy as np

from stages import ActivationPlane, Coupled, Unpredicted, partition, restore, save, gate, root, keys, tips, table, peak
from onset import parent_file
from evolution import locate
from check_entry import recover

runs = root/"fe"


def same(a,b):
    for s,r in zip(a[:2],b[:2]):
        for k in vars(s):
            assert np.array_equal(getattr(s,k),getattr(r,k)),k
    for x,y in zip(a[2:],b[2:]):
        assert np.array_equal(x,y)


def validate(o,parent,trial):
    g,e,rg,re = trial
    for s,old,residual in ((g,parent,rg),(e,g,re)):
        assert o.violation(s.d,old.d,residual)<1
        assert gate(o,s.theta>0,residual)[0]>=0
        assert np.array_equal(s.theta>0,o.live(s.d))
        assert np.array_equal(old.birth[old.theta>0],s.birth[old.theta>0])
        assert np.all(s.birth[(old.theta==0)&(s.theta>0)]==parent.time)


class Run:
    def __init__(self,o,name,start,depth=0,formed=False):
        self.o,self.name,self.depth = o,name,depth
        self.solver = Coupled(o)
        self.folder = runs/name
        self.folder.mkdir()
        initial,self.pending = restore(start,o)
        self.solver.incoming_stage = initial[0]
        self.old,self.rows = initial[1],initial[3]
        if formed:
            assert not len(self.pending) and np.array_equal(np.flatnonzero(self.old.theta),np.arange(1056,1316))
        else:
            assert self.old.time==5.71875e-6 or len(self.pending)>0
            assert np.array_equal(np.flatnonzero(self.old.theta),np.arange(1154,1218))
        assert not len(self.pending) or np.array_equal(self.pending,keys)
        save(self.folder/"start",initial,self.pending)
        self.clocks = []
        self.events = []
        self.moving = None
        self.start = perf_counter()

    def event(self,trial):
        o,solver,old = self.o,self.solver,self.old
        live = old.theta>0
        assert not len(self.pending)
        save(self.folder/"rejected",trial,[])
        assert gate(o,live,trial[3])[0]<0
        low,high,ties = locate(solver,old,trial,self.rows)
        assert np.array_equal(ties,[3689,4086])
        grant = np.flatnonzero((o.meet[ties//9].sum(axis=0).A1>0)&~live)
        spread = 0.
        for name,pair in (("low",low),("high",high)):
            save(self.folder/name,pair,[])
            for s,rows in zip(pair[:2],pair[2:]):
                rebuilt = recover(o,s)["phase"]
                spread = max(spread,peak(((rebuilt-rows)/o.mass)[ties]))
                assert np.array_equal(s.theta>0,live)
                assert peak((rebuilt-rows)/o.mass)<1.e-12
                for r in (rows,rebuilt):
                    value,ids = gate(o,live,r)
                    assert np.isin(ties,ids).all()
                    if name=="low":
                        assert value>=0
                        if s is pair[1]:
                            assert value<2.e-9 and value>spread
                    elif s is pair[1]:
                        assert value<0
            same(pair,solver.trial(old,pair[1].time,[]))
        width = (high[1].time-low[1].time)/(trial[1].time-old.time)
        assert 0<width<2.e-6 and np.array_equal(grant,keys)
        record = dict(run=self.name,origin=old.time,proposal=trial[1].time,entry=low[1].time,
                      high_time=high[1].time,low=gate(o,live,low[3])[0],high=gate(o,live,high[3])[0],
                      spread=spread,internal=gate(o,live,low[2])[0],width=width,count=len(grant))
        table(self.folder/"event.csv",[record])
        return low,grant

    def accept(self,trial,grant,target,depth):
        g,e,rg,re = trial
        validate(self.o,self.old,trial)
        step = 1+len(self.clocks)
        save(self.folder/f"step{step:03}",trial,grant)
        solver = self.solver
        record = dict(run=self.name,step=step,time=e.time,dt=e.time-self.old.time,target=target,
                      depth=depth,granted=len(grant),live=np.count_nonzero(e.theta),
                      pairs=solver.pairs,corrections=solver.corrections,evaluations=solver.iterations,
                      factor=solver.factor,assembly=solver.assembly,backsolve=solver.backsolve,
                      wall=perf_counter()-self.start,KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        self.clocks.append(record)
        table(self.folder/"cost.csv",self.clocks)
        if (e.theta>0).sum()>64:
            self.moving = e.d>g.d
        print(self.name,step,e.time,record["live"],len(grant),depth,solver.pairs,solver.corrections,
              round(record["wall"],2),float(e.f[1304]),float(e.f[1228]),flush=True)
        self.solver.incoming_stage = g
        self.old,self.rows,self.pending = e,re,grant

    def advance(self,time,depth=0):
        old = self.old
        trial = self.solver.trial(old,time,self.pending)
        g,e,rg,re = trial
        if min(gate(self.o,s.theta>0,r)[0] for s,r in ((g,rg),(e,re)))<0:
            low,grant = self.event(trial)
            self.accept(low,grant,time,depth)
            self.advance(time,depth)
            return
        validate(self.o,old,trial)
        # Detect changes at either stage or across consecutive pairs, from
        # the actual unilateral increment. No prescribed switch time or row.
        first,last = g.d>old.d,e.d>g.d
        change = first!=last
        if self.moving is not None:
            change |= self.moving!=first
        if self.depth and self.moving is not None and change.any():
            for i in np.flatnonzero(change):
                self.events.append(dict(run=self.name,start=old.time,end=time,depth=depth,row=i,
                                        incoming=int(self.moving[i]),internal=int(first[i]),last=int(last[i]),
                                        dg=g.d[i]-old.d[i],de=e.d[i]-g.d[i],
                                        rn=self.rows[i]/self.o.mass[i],rg=rg[i]/self.o.mass[i],re=re[i]/self.o.mass[i]))
            table(self.folder/"changes.csv",self.events)
            if depth<self.depth:
                self.advance(old.time+(time-old.time)/2,depth+1)
                self.advance(time,depth+1)
                return
        self.accept(trial,np.empty(0,int),time,depth)

    def integrate(self,times):
        for time in times:
            self.advance(time)
        assert self.old.time==times[-1]


def calculate(o,name):
    unpredicted = name.startswith("negative")
    name = name.removeprefix("negative")
    fields = name.split("-")
    code = fields[0]
    depth = int(fields[1]) if len(fields)>1 else 0
    hot = code.startswith("t")
    code = code.removeprefix("t")
    if code=="low":
        start = runs/"ramp/step100.npz" if hot else parent_file(100)
        run = Run(o,name,start)
        run.solver = Unpredicted(o)
        run.advance(5.734375e-6)
        proposal = run.solver.trial(run.old,5.75e-6,[])
        low,grant = run.event(proposal)
        run.accept(low,grant,5.75e-6,0)
        return
    free = code[0] in "uv"
    if hot:
        start = runs/("ramp/step100.npz" if free else "tlow/step002.npz")
    else:
        start = parent_file(100 if free else 102)
    run = Run(o,name,start,depth)
    if unpredicted:
        run.solver = Unpredicted(o)
    run.integrate(partition(code,run.old.time))


if __name__=="__main__":
    domain = ActivationPlane()
    for name in sys.argv[1:]:
        calculate(domain,name)
