"""Cold replay, embedded pairs and non-publishing exact wall-time probes."""
from copy import copy
from time import perf_counter
import resource
import sys
import numpy as np

from timing_paths import root
from timing_audit import Observer
from stages import ActivationPlane, Coupled, restore, save, tips, peak, table
from experiment import validate
from trajectories import track, file, directory, work, read, differences, ids, young, write


class Probes:
    def __init__(self,tag):
        self.o = ActivationPlane()
        self.viewer = Observer(self.o)
        self.folder = root/"probes"/tag
        self.folder.mkdir(parents=True)
        self.stages,self.cost,self.x,self.sensitivity = [],[],[],[]
        self.tag = tag

    def test(self,name,index,parent,end,kind,scale=1.):
        pair,pending = parent
        old = pair[1]
        order = len(self.cost)+1
        test = copy(self.o)
        test.tol = self.o.tol*scale
        solver = Coupled(test)
        solver.incoming_stage = pair[0]
        start = perf_counter()
        try:
            new = solver.trial(old,end,pending)
            wall = perf_counter()-start
            validate(self.o,old,new)
        finally:
            self.cost.append(dict(run=name,step=index,case=kind,probe=order,start=old.time,time=end,
                                  scale=scale,pairs=solver.pairs,corrections=solver.corrections,
                                  evaluations=solver.iterations,factor=solver.factor,assembly=solver.assembly,
                                  backsolve=solver.backsolve,wall=perf_counter()-start,
                                  KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
            table(self.folder/"cost.csv",self.cost)
        save(self.folder/f"p{order:04}",new,np.empty(0,int))
        start = self.viewer.fields(old)
        for r,x,z,_ in self.viewer.check(old,new,start):
            r.update(run=name,step=index,probe=order,case=kind,scale=scale)
            self.stages.append(r)
            self.x.append(x)
            self.sensitivity.append(z)
        print(self.tag,name,index,order,kind,end,solver.corrections,round(wall,2),flush=True)
        return new,np.empty(0,int)

    def finish(self):
        table(self.folder/"stages.csv",self.stages)
        np.savez_compressed(self.folder/"fields",trace=self.x,phase=self.sensitivity)


def embedded(probes,name):
    """Probe all split proposals and unflagged pairs before and after the group."""
    a = track(name)
    changes = read(directory(name)/"changes.csv")
    events = {(r["start"],r["end"]):int(r["depth"]) for r in changes}
    start,end = min(x[0] for x in events),max(x[1] for x in events)
    for t,u in zip(a.t[1:-2:2],a.t[3::2]):
        if start-7.e-10<t<end+7.e-10 or (t>a.start and
                (t==a.t[a.first+1] or u==a.t[-1])):
            events.setdefault((t,u),-1)
    for (left,right),depth in sorted(events.items()):
        index = np.flatnonzero(a.t==left).item()//2+1
        parent = restore(file(name,index),probes.o)
        f = probes.test(name,index,parent,right,"full")
        h = probes.test(name,index,parent,left+(right-left)/2,"half")
        b = probes.test(name,index,h,right,"last")
        r,u,s,v,g,e = probes.stages[-6:]
        full,halves = f[0][1],b[0][1]
        metrics = dict(run=name,step=index,probe=len(probes.cost)-2,start=left,end=right,depth=depth,
                       flags=int(depth>=0),phase=peak(full.d-halves.d),
                       support=np.sum((full.theta>0)!=(halves.theta>0)),
                       reaction=peak((f[0][3]-b[0][3])/probes.o.mass),
                       **{k:u[k]-v[k]-e[k] for k in work})
        for key,mask in (("all_",np.ones(len(ids),bool)),("new_",young)):
            metrics.update({key+k:x for k,x in differences(probes.x[-5],probes.x[-1],mask).items()})
        # Only previous observations enter this warning. A release predictor
        # extrapolates a declining held reaction by one proposed interval.
        i = 2*index-1
        for row in tips:
            R,d,m = [f"{k}{row}" for k in ("r","d","move")]
            last = a.rows[i]
            rate = (last[R]-a.rows[i-1][R])/(a.t[i]-a.t[i-1])
            warn = not last[m] and rate<0 and last[R]+(right-left)*rate<=0
            full_mask = [last[m],r[m],u[m]]
            half_mask = [last[m],s[m],v[m],g[m],e[m]]
            yield dict(**metrics,row=row,warning=int(warn),incoming=last[m],margin=last[R],
                       initial_move=r[m],full_move=u[m],first=s[m],middle=v[m],second=g[m],half_move=e[m],
                       full=u[R],half=e[R],full_change=int(len(set(full_mask))>1),
                       half_change=int(len(set(half_mask))>1),dg=r[d]-last[d],de=u[d]-r[d],
                       increment=u[d]-last[d],half_increment=e[d]-last[d])


def tighter(probes,name,times):
    a = track(name)
    for index in sorted({np.argmin(abs(a.t-t))//2 for t in times}):
        parent = restore(file(name,index),probes.o)
        z = probes.test(name,index,parent,a.t[2*index+1],"tighter",.1)[0]
        ref = restore(file(name,index+1),probes.o)[0]
        for k in (0,1):
            i = 2*index+k
            record = probes.stages[-2+k]
            for j in tips:
                row = f"r{j}"
                m = f"move{j}"
                yield dict(run=name,time=a.t[i],step=index+1,stage=k,row=j,probe=len(probes.cost),
                           original=a.rows[i][row],tight=record[row],move=a.rows[i][m],other_move=record[m],
                           original_ratio=a.rows[i]["ratio"],ratio=record["ratio"],
                           force=peak(z[k].f-ref[k].f),rate=peak(z[k].V-ref[k].V),
                           phase=peak(z[k].d-ref[k].d),roundoff=abs(record[row]-record[f"solver{j}"]))


def decisions(probes):
    for a,b,clock in [("e32-7","same16",5.742906026005907e-6),("other16","e32-7",5.742906026005907e-6),
                      ("v64","edge",5.7429408658294985e-6),
                      ("e64-4","cparent",5.742923846642181e-6),("s64-4","cref",5.742923846642181e-6)]:
        for name in ([a] if a=="other16" else [a,b]):
            yield from tighter(probes,name,[clock])


if __name__=="__main__":
    tag,*names = sys.argv[1:]
    p = Probes(tag)
    if tag.startswith("half"):
        write(tag,(r for name in names for r in embedded(p,name)))
    elif tag=="decision":
        write(tag,decisions(p))
    else:
        def samples(name):
            a = track(name)
            return [x[k] for x in a.brackets() for k in ("start","last","end")]
        write(tag,(r for name in names for r in tighter(p,name,samples(name))))
    p.finish()
