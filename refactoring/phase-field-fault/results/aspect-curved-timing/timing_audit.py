"""Reconstruct both stages, including intact reactions, on every accepted step."""
from copy import copy
import sys
import numpy as np

from timing_paths import root
from stages import ActivationPlane, restore, G, gamma, magnitude, peak, wide, table, tips
from audit_tr import Sensitivity, physical, power, recover, all_keys, directory


class Observer:
    """Separate intact samples with A=0 exactly. Retain their drive and full box work."""
    def __init__(self,plane):
        self.full = plane
        o = self.o = copy(plane)
        inside = np.isin(o.station,all_keys)
        self.pick = np.flatnonzero(inside)
        self.out = np.flatnonzero(~inside)
        self.cells = np.unique(o.cell[self.out])
        for key in ("N","B","w","ax","ay","Q1","boundary","cell","station","R"):
            setattr(o,key,getattr(plane,key)[inside])
        o.metric = copy(plane.metric)
        for name in ("cos2","sin2"):
            setattr(o.metric,name,getattr(plane.metric,name)[inside])
        line = plane.rays.line[inside]
        start = plane.first[all_keys]-self.pick[0]
        assert np.all(np.diff(self.pick)==1)
        def integral(x):
            y = np.zeros(plane.ns,dtype=wide)
            y[all_keys] = np.add.reduceat(line*x,start)
            return y
        o.integral = integral
        self.lost = plane.w[self.out].sum(dtype=wide)
        self.load = plane.metric.cos2[self.out]/G
        self.rows = plane.N[self.out].T
        self.shear = plane.B[self.out]
        self.factor = plane.w[self.out]*(magnitude*G/2)
        self.sensitivity = Sensitivity(o)

    def fields(self,s,verify=False):
        assert not s.d.reshape(-1,9)[self.cells].any()
        assert not s.local[self.out].any()
        x = recover(self.o,s)
        Z = self.shear@s.u+s.shear*self.load
        x["phase"] -= self.rows@(self.factor*Z**2)
        x["bulk"] += self.lost*s.shear**2/(2*G)
        x["resultant"] += self.lost*s.shear
        if verify:
            raw = recover(self.full,s)
            assert peak((raw["phase"]-x["phase"])/self.o.mass)<1.e-14
            for k in ("bulk","spring","fracture","resultant","reaction"):
                assert abs(raw[k]-x[k])<1.e-12*max(1.,abs(raw[k]))
        return x

    def stage(self,s):
        v = copy(s)
        v.local = s.local[self.pick]
        return v

    def check(self,old,pair,start,verify=False):
        g,e,rg,re = pair
        dt = e.time-old.time
        assert g.time==float(old.time+gamma*dt) and np.array_equal(g.birth,e.birth)
        states = [self.stage(old)]
        fields = [start]
        for k,(s,r) in enumerate(((g,rg),(e,re))):
            x = self.fields(s,verify)
            v = self.stage(s)
            previous = states[-1]
            result,C,D = physical(self.o,states[0],g,v,previous,fields[-1],x,r,dt,k)
            result.update(stage=k,time=s.time,dt=dt)
            fields.append(x)
            states.append(v)
            result.update(power(self.o,states,fields,dt))
            result.update(max_rate=peak(s.V),dominant=np.argmax(abs(s.V)),
                          changes=np.count_nonzero(s.d>previous.d),
                          symmetry=peak(s.d-s.d[::-1]),paired=peak(s.V-s.V[::-1]))
            for j in tips:
                result[f"inc{j}"] = s.d[j]-previous.d[j]
                result[f"solver{j}"] = r[j]/self.o.mass[j]
            if result["count"]==260:
                coeff = self.sensitivity.evaluate(v,previous,x,result)
            else:
                assert result["count"]==64
                coeff = np.zeros((3,4,260))
                result.update(linear=0.,quadratic=0.)
                for j in tips:
                    result.update({f"move{j}":int(s.d[j]>previous.d[j]),f"r{j}":x["phase"][j]/self.o.mass[j],
                                   f"d{j}":s.d[j]})
            trace = np.array([a[all_keys] for a in (C,D,s.slip,s.theta,s.travel,s.f,s.V)],float)
            yield result,trace,coeff,x


def audit(observer,name):
    folder = root/"fe"/name
    ramp = not (folder/"start.npz").exists()
    plane = observer.full
    old = plane.initial_state() if ramp else restore(folder/"start.npz",plane)[0][1]
    initial = old.slip[1217]
    start = observer.fields(old,True)
    log,trace,coeff = [],[],[]
    files = sorted(folder.glob("step*.npz"))
    for step,file in enumerate(files,1):
        trial,grant = restore(file,plane)
        for r,y,z,x in observer.check(old,trial,start,step==len(files)):
            r.update(run=name,step=step,grant=len(grant),established=trial[r["stage"]].slip[1217]-initial)
            log.append(r)
            trace.append(y)
            coeff.append(z)
        start,old = x,trial[1]
        if step%50==0:
            print(name,step,flush=True)
    table(directory/(name+".csv"),log)
    np.savez_compressed(directory/name,keys=all_keys,trace=trace,phase=coeff)
    print(name,len(log),old.time,max(r["ratio"] for r in log),flush=True)


if __name__=="__main__":
    obs = Observer(ActivationPlane())
    for arg in sys.argv[1:]:
        audit(obs,arg)
