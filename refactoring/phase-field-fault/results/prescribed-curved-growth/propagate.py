"""Native full-box histories. Durations in seconds except CLI stop time in µs."""
from dataclasses import dataclass
import argparse
import ctypes
from pathlib import Path
import resource
import sys
import time

import numpy as np

from chart import loading, columns, table, save, ell
from operators import Domain
from mechanics import Mechanics, initial
from physical import audit, recover
from sparse19 import central


@dataclass(frozen=True)
class Experiment(loading.Case):
    alpha: float = 0.
    beta: int = 0
    seed: float = .20
    birth_age: float = 1.
    order: int = 8
    normal: int = 4
    split: bool = False

    def plane(self):
        return Domain(self.grid,self.shift,self.alpha,self.beta,self.seed,self.order,self.normal,self.split)


def case(name):
    mesh,bend,alignment,*choices = name.split("_")
    settings = dict(grid=int(mesh[0]),refinement=2 if mesh.endswith("h") else 1,
                    shift=2 if mesh.endswith("s") else 0,alpha={"p":.08,"m":-.08,"f":0.}[bend],
                    beta=int(alignment),birth_age=1.,hold_us=36)
    for option in choices:
        settings.update({"weak":dict(peak_MPa=30),"rest":dict(peak_MPa=0),
                         "strong":dict(pressure_MPa=70),"empty":dict(seed=0.),
                         "split":dict(split=True),"q":dict(order=10,normal=6)}[option])
    return Experiment(8,**settings)


def minimum(o,state,rd):
    mask = ~columns(state.d,o)
    select = np.broadcast_to(mask[None,:,None,None],o.shape).ravel() & o.allowed
    return np.where(select,rd/o.mass,np.inf)


def bracket(solver,old,proposal):
    """Bracket earliest loss of admissibility across all unformed columns."""
    o = solver.o
    hi = proposal
    a = min(minimum(o,old,recover(o,old)["phase"]))
    upper = minimum(o,hi[1],hi[3])
    b = min(upper)
    assert b < 0 and a >= -max(o.tol/o.mass)
    left,right = 0.,1.
    end = proposal[1]
    for count in range(60):
        if left > 0 and 0 <= a < 2.e-9 and right-left < 2.e-6:
            # A second column qualifies only with the same crossing to
            # roundoff in the independently computed one-sided reactions.
            low = minimum(o,lo[1],lo[3])
            ties = np.flatnonzero((upper <= b+1.e-12) & (low <= a+1.e-12))
            if len(ties):
                return lo,hi,ties,count
        fraction = a/(a-b)
        t = left+(right-left)*fraction
        if fraction < 1.e-6:
            t = left+min((right-left)/2,1.e-6)
        if fraction > 1-1.e-6:
            t = right-min((right-left)/2,1.e-6)
        if count >= 15 and (left == 0 or right == 1 or count%3 == 0):
            t = (left+right)/2
        candidate = solver.trial(old,old.time+t*(end.time-old.time),old.shear+t*(end.shear-old.shear))
        rows = minimum(o,candidate[1],candidate[3])
        value = min(rows)
        if value >= 0:
            lo,left,a = candidate,t,value
        else:
            hi,right,b,upper = candidate,t,value,rows
    raise ArithmeticError(("entry",a,b,left,right))


def attempt(spec,solver,old,queue,release):
    o = solver.o
    clock = queue[0]
    assert not old.time < spec.T < clock
    proposal = solver.trial(old,clock,spec.shear(clock),release)
    mid,end,rm,re = proposal
    assert np.array_equal(columns(mid.d,o) & ~columns(old.d,o),release)
    loading.check_increment(spec,solver.N,old,mid,end)
    pending = np.zeros(o.nx,bool)
    def violated(state,rd):
        return (minimum(o,state,rd) < -o.tol/o.mass).any()
    if not (violated(mid,rm) or violated(end,re)):
        return proposal,None,[],pending,queue[1:]
    if release.any() or not violated(end,re):
        raise ArithmeticError("separate entries")
    lo,hi,tied,count = bracket(solver,old,proposal)
    if violated(lo[0],lo[2]):
        raise ArithmeticError("earlier midpoint entry")
    loading.check_increment(spec,solver.N,old,*lo[:2])
    events = []
    for index in tied:
        col = np.unravel_index(index,o.shape)[1]
        pending[col] = True
        events.append(dict(row=index,column=col,lo=lo[1].time,hi=hi[1].time,proposed=clock,
                           probes=count,low=lo[3][index],high=hi[3][index]))
    return lo,hi,events,pending,queue


def advance(root,name,until=44,resume=False,umfpack=None,inversion=False,exhaust=False):
    assert __debug__ and 0 < until <= 44
    spec = case(name)
    folder = root/"work"/name
    wall,cpu = time.perf_counter(),time.process_time()
    o = spec.plane()
    solver = Mechanics(o,spec.pressure_MPa*1.e6,spec.birth_age)
    if umfpack:
        solver.library = ctypes.CDLL(umfpack)
    if inversion:
        solver.lift = central(o)
    solver.stop_cycles = inversion and not exhaust
    def prior(key):
        path = folder/(key+".csv")
        return table(path) if resume and path.exists() else []
    rows,events,retries,costs = map(prior,("audit","events","retries","cost"))
    for r in costs:
        if "backend" not in r:
            r.update(backend="SuperLU",symbolic="",reduced=0)
    if resume:
        assert not (folder/"failed.npz").exists()
        paths = sorted(folder.glob("step*.npz"))
        assert len(paths)*2 == len(rows)
        old,release,queue = loading.restore(spec,paths[-1])
        assert abs(old.time-float(rows[-1]["time"])) < 1.e-18
    else:
        folder.mkdir(parents=True)
        old,release,queue = initial(o,spec.birth_age),np.zeros(o.nx,bool),list(spec.targets())
        loading.snapshot(folder/"start.npz",spec,old,old,old,release,queue)
        np.savez_compressed(folder/"seed.npz",lower=o.core,prepared=o.base,live=o.initial,
                            xi=o.x.x,mass=o.mass)
    start = recover(o,old)
    first = len(rows)//2
    probes = 0
    def flush():
        step = len(rows)//2
        record = dict(step=step,from_step=first,time=old.time,entries=len(events),retries=len(retries),
                      probes=probes,calls=solver.calls,iterations=solver.iterations,
                      corrections=solver.corrections,build=o.build_cpu,assembly=solver.assembly,
                      factor=solver.factor,solve=solver.backsolve,fill=solver.fill,
                      cpu=time.process_time()-cpu,wall=time.perf_counter()-wall,
                      peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      bytes=sum(f.stat().st_size for f in folder.glob("*.npz")),
                      backend="UMFPACK" if umfpack else "SuperLU",
                      symbolic=solver.analysis if umfpack else "",reduced=solver.reduced)
        costs.append(record)
        for key,data in (("audit",rows),("events",events),("retries",retries),("cost",costs)):
            if data:
                save(folder/(key+".csv"),data)
        print(name,step,old.time*1.e6,len(events),solver.corrections,record["cpu"],
              float(max(old.slip))*1.e6,flush=True)

    while queue and old.time < until*1.e-6-1.e-17:
        step = len(rows)//2+1
        assert step <= 750*spec.refinement
        try:
            result,hi,entries,pending,todo = attempt(spec,solver,old,queue,release)
        except (ArithmeticError,RuntimeError) as exc:
            retries.append(dict(step=step,time=old.time,target=queue[0],cause=str(exc)))
            print(retries[-1],flush=True)
            if solver.unconverged is not None:
                np.savez_compressed(folder/f"unconverged{len(retries)}.npz",**solver.unconverged)
            if queue[0]-old.time < 1.e-13 or len(retries)>30:
                loading.snapshot(folder/"failed_parent.npz",spec,old,old,old,release,queue)
                flush()
                raise
            queue.insert(0,.5*(old.time+queue[0]))
            loading.snapshot(folder/f"split{len(retries)}.npz",spec,old,old,old,release,queue)
            continue
        mid,end = result[:2]
        if entries:
            probes += entries[0]["probes"]
            loading.snapshot(folder/f"high{step}.npz",spec,old,*hi[:2],release,queue[1:])
        try:
            checks,work,final = audit(spec,solver,old,start,mid,end)
        except Exception:
            loading.snapshot(folder/"failed_parent.npz",spec,old,old,old,release,queue)
            loading.snapshot(folder/"failed.npz",spec,old,mid,end,pending,todo)
            flush()
            raise
        loading.snapshot(folder/f"step{step:04d}.npz",spec,old,mid,end,pending,todo)
        events.extend(dict(step=step,**r) for r in entries)
        rows.extend(dict(step=step,**r,**work) for r in checks)
        old,start,release,queue = end,final,pending,todo
        if entries or step%25 == 0 or round(old.time*1.e6,9) in (8,16,24,28,40,44):
            flush()
    if not costs or int(costs[-1]["step"]) != len(rows)//2:
        flush()
    assert abs(old.time-until*1.e-6) < 1.e-16
    if not queue:
        assert not release.any()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("name")
    parser.add_argument("until",type=float)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--umfpack")
    parser.add_argument("--inversion",action="store_true")
    parser.add_argument("--exhaust",action="store_true",
                        help="Reproduce the earlier runs using the full 60-iteration limit even on cycles")
    advance(**vars(parser.parse_args()))
