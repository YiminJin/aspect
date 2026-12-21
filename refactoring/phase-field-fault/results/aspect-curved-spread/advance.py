"""Independent full FE continuation, one short checkpoint interval at a time."""
from time import perf_counter
import argparse
import resource
import traceback

import numpy as np

from common import (ActivationPlane, Coupled, data, root, start, gate, wide, alpha,
                    weight, gamma, eta, peak, write, empty, same, work,
                    validate, permissions, recover, check_pair, locate, restore, save)

presets = {"coarse":("python32",32,False), "fine":("python64",32,True),
           "shifted":("history64",32,True)}
inputs = data/"inputs"


def targets(left, right, count, split, offset=0.):
    """Nested physical observations. A split is a full pair to g then a full pair to e."""
    assert left<right<=8.e-6 and 0<=offset<1
    regular = [left+(right-left)*(i+offset)/count for i in range(int(not offset),count)]
    previous = left
    for end in [*regular,right]:
        if split:
            yield float(previous+gamma*(end-previous))
        yield end
        previous = end


def stage_work(states,dt):
    """Per-area integrals of frictional and radiated power on the actual station grid."""
    weights = (alpha,alpha) if len(states)==2 else (weight,weight,alpha)
    friction = sum(w*(s.f-eta*s.V)*s.V for s,w in zip(states,weights))
    radiation = sum(w*eta*s.V**2 for s,w in zip(states,weights))
    return dt*np.array([friction,radiation])


def start_state(o,name):
    pair, pending = restore(start/(name+".npz"),o)
    ledger = np.loadtxt(inputs/(name+"_work.txt"),dtype=wide)
    return pair,pending,ledger,np.zeros((2,o.ns),wide)


def checkpoint(o,path):
    pair, pending = restore(path/"end.npz",o)
    with np.load(path/"ledger.npz") as f:
        return pair,pending,f["totals"],f["areas"]


class Observations:
    """Audit every stage, including all held rows, before publishing the endpoint."""
    def __init__(self, o, baseline, incoming):
        self.o = o
        self.initial = baseline
        self.pair,self.pending,self.totals,self.areas = incoming
        self.fields = recover(o,self.pair[1])
        self.rows, self.stages, self.masks = [], [], []
        self.origin = o.N@baseline.d
        self.seed = baseline.birth==0
        self.audit = 0.

    def accept(self, trial, grant, step, audit_native=None):
        then = perf_counter()
        o,old = self.o,self.pair[1]
        validate(o,old,trial)
        new = np.flatnonzero((trial[0].theta>0)&(old.theta==0))
        assert np.array_equal(new,self.pending), ("Unconsumed permission",self.pending,new)
        previous = old
        prior_move = old.d>self.pair[0].d
        observed = []
        for k,(r,s,C,D,f) in enumerate(check_pair(o,old,trial,self.fields)):
            live = s.theta>0
            motion = s.d>previous.d
            held = o.allowed & ~motion
            assert not np.any(motion & ~o.eligible(live))
            assert np.all(s.travel>=abs(s.slip)-1.e-15)
            solved = trial[2+k]/o.mass
            actual = f["phase"]/o.mass
            near = held & (np.minimum(solved,actual)<=o.tol/o.mass)
            widths = o.ds@(live & ~self.seed)
            step_work = stage_work([old,*trial[:k+1]],r["dt"])
            assert peak(step_work@o.ds-[r["friction"],r["radiation"]]) < 1.e-9
            assert np.min(step_work)>=0
            totals = self.totals+np.array([r[key] for key in work],wide)
            areas = self.areas+step_work
            delta = np.maximum.reduceat(o.N@s.d-self.origin,o.first[:-1])
            assert np.min(delta)>=0
            r.update(step=step,width=widths,max_rate=peak(s.V),max_new_rate=peak(s.V[~self.seed]),
                     min_held=min(solved[held]),min_rebuilt=min(actual[held]),
                     held_row=np.argmin(np.where(held,solved,np.inf)),near=near.sum(),
                     near_held=" ".join(map(str,np.flatnonzero(near))),
                     opposed=np.count_nonzero(held & ((actual<0)!=(solved<0))),
                     virgin=gate(o,live,trial[k+2])[0],moves=motion.sum(),
                     switches=np.count_nonzero(motion!=prior_move),grant=len(grant),
                     raw_ratio=o.violation(s.d,previous.d,trial[k+2]),
                     wall_total=totals[0],friction_total=totals[1],radiation_total=totals[2])
            if audit_native:
                audit_native(k,r,s,f,C,previous,totals,held)
            fields = dict(C=C,D=D,f=s.f,V=s.V,theta=s.theta,birth=s.birth,slip=s.slip,travel=s.travel,
                          change=delta,friction=areas[0],radiation=areas[1])
            observed.append((r,fields,np.packbits(np.stack([motion,s.d>0,solved<0,actual<0,near]),axis=1)))
            previous, prior_move = s,motion
        for row,fields,mask in observed:
            self.rows.append(row)
            self.stages.append(fields)
            self.masks.append(mask)
        self.pair, self.pending = trial,grant
        self.totals,self.areas,self.fields = totals,areas,f
        self.audit += perf_counter()-then

    def store(self,path):
        save(path/"end",self.pair,self.pending)
        np.savez_compressed(path/"ledger",totals=self.totals,areas=self.areas)
        if not self.stages:
            return
        keys = np.flatnonzero(self.pair[1].theta>0)
        values = {field:np.array([r[field][keys] for r in self.stages])
                  for field in self.stages[0]}
        # Preserve all x87 value bits. Remove irrelevant storage padding.
        for v in values.values():
            if v.dtype==wide:
                assert v.itemsize==16 and np.little_endian
                v.view(np.uint8).reshape(-1,16)[:,10:] = 0
        np.savez_compressed(path/"history",keys=keys,time=[r["time"] for r in self.rows],
                            masks=self.masks,**values)
        write(path/"stages.csv.gz",self.rows)


class Continuation:
    def __init__(self,o,obs,path):
        self.o,self.obs,self.path = o,obs,path
        self.solver = Coupled(o)
        self.events,self.attempts = [],[]
        self.origin = perf_counter()
        self.steps = 0
        path.mkdir(parents=True)
        save(path/"start",obs.pair,obs.pending)
        self.last_trial = None

    def propose(self,end):
        old = self.obs.pair[1]
        self.solver.incoming_stage = self.obs.pair[0]
        self.last_trial = None
        trial = self.solver.trial(old,end,self.obs.pending)
        self.last_trial = trial
        margins = [gate(self.o,s.theta>0,r)[0] for s,r in zip(trial[:2],trial[2:])]
        self.attempts.append(dict(parent=old.time,end=end,internal=margins[0],endpoint=margins[1],
                                  accepted=0,probes=0,factors=self.solver.corrections))
        return trial,margins

    def advance(self,target):
        o,obs = self.o,self.obs
        while obs.pair[1].time<target:
            old = obs.pair[1]
            trial,(g,e) = self.propose(target)
            grant = empty
            if min(g,e)<0:
                event = len(self.events)+1
                save(self.path/f"rejected{event}",trial,empty)
                assert not len(obs.pending) and e<0, ("Overlapping or internal gate", old.time,target,g,e)
                before = self.solver.pairs
                low,high,ties = locate(self.solver,old,trial,obs.pair[3])
                save(self.path/f"low{event}",low,empty)
                save(self.path/f"high{event}",high,empty)
                grant, record = permissions(o,old,low,high,target)
                assert record["ties"]==" ".join(map(str,ties))
                for check in (low,high):
                    same(check,self.solver.trial(old,check[1].time,empty))
                self.attempts[-1]["probes"] = self.solver.pairs-before
                self.events.append(dict(step=self.steps+1,**record))
                trial = low
            else:
                self.attempts[-1]["accepted"] = 1
            obs.accept(trial,grant,self.steps+1)
            self.steps += 1
            save(self.path/f"pair{self.steps}",trial,grant)
            if self.steps%8==0 or len(grant):
                print(self.path.name,self.steps,trial[1].time,np.sum(trial[1].theta>0),
                      "new m/s",float(obs.rows[-1]["max_new_rate"]),"gate",float(obs.rows[-1]["virgin"]),
                      "seconds",round(perf_counter()-self.origin,1),flush=True)

    def run(self,clocks):
        np.savetxt(self.path/"targets.txt",clocks,fmt="%.17g")
        try:
            for target in clocks:
                self.advance(target)
                assert self.obs.pair[1].time==target
        except Exception:
            if self.last_trial:
                save(self.path/"unaccepted",self.last_trial,empty)
            (self.path/"failure.txt").write_text(traceback.format_exc())
            raise
        finally:
            self.obs.store(self.path)
            if self.events:
                write(self.path/"events.csv",self.events)
            if self.attempts:
                write(self.path/"attempts.csv",self.attempts)
            self.cost()
        (self.path/"complete").touch()

    def cost(self):
        s = self.solver
        row = dict(time=self.obs.pair[1].time,steps=self.steps,pairs=s.pairs,
                   factors=s.corrections,evaluations=s.iterations,assembly=s.assembly,
                   factor=s.factor,backsolve=s.backsolve,audit=self.obs.audit,
                   elapsed=perf_counter()-self.origin,KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        write(self.path/"cost.csv",[row])
        print(self.path,row,flush=True)


def grid(index,count,split,offset=0.):
    return list(targets((5750+50*(index-1))/1.e9,(5750+50*index)/1.e9,count,split,offset))


def run(o,label,first,last):
    name,count,split = presets[label]
    initial = start_state(o,name)
    parent = initial if first==1 else checkpoint(o,root/label/f"{first-1:02}")
    for index in range(first,last+1):
        path = root/label/f"{index:02}"
        stream = Observations(o,initial[0][1],parent)
        continuation = Continuation(o,stream,path)
        series = grid(index,count,split)
        assert stream.pair[1].time==(5750+50*(index-1))/1.e9
        continuation.run(series)
        parent = checkpoint(o,path)
        same(parent[0],stream.pair)
        assert np.array_equal(parent[1],stream.pending)
        assert np.array_equal(parent[2],stream.totals) and np.array_equal(parent[3],stream.areas)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("label",choices=presets)
    parser.add_argument("first",type=int)
    parser.add_argument("last",type=int)
    args = parser.parse_args()
    assert 1<=args.first<=args.last<=45
    run(ActivationPlane(),args.label,args.first,args.last)
