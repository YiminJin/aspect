"""Continue one verified parent. Keep failed proposals separate from acceptance."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import resource
import time
import numpy as np

from steering import Steering, archive, here, base, version
from balance19c import audit, recover
from parents import parent, digest
from chart import loading, columns, table, save
from propagate import minimum, attempt as neutral_attempt
import mechanics
from sparse19 import central, Factor


class MeasuredFactor(Factor):
    """Read UMFPACK numeric diagnostics before solve overwrites Info."""
    pivots = []

    def __init__(self,lib,matrix):
        super().__init__(lib,matrix)
        info = self.storage[1]
        self.pivots.append((info[67],info[71],info[72]))


def attempt(spec,solver,old,queue,release):
    if not spec.dose_MPa:
        return neutral_attempt(spec,solver,old,queue,release)
    o = solver.o
    clock = queue[0]
    new = np.zeros(o.nx,bool)
    def probe(t):
        result = solver.trial(old,t,spec.shear(t),release)
        m,e = result[:2]
        assert np.array_equal(columns(m.d,o) & ~columns(old.d,o),release)
        loading.check_increment(spec,solver.N,old,m,e)
        return result

    hi = probe(clock)
    upper = minimum(o,hi[1],hi[3])
    if not (upper < -o.tol/o.mass).any():
        if (minimum(o,hi[0],hi[2]) < -o.tol/o.mass).any():
            raise ArithmeticError("earlier midpoint entry")
        return hi,None,[],new,queue[1:]
    # An already released column participates also in the probes for
    # the next crossing, even if both fall in the same target interval.
    initial = minimum(o,old,recover(solver,old)["phase"])
    initial[np.broadcast_to(release[None,:,None,None],o.shape).ravel()] = np.inf
    a,b = min(initial),min(upper)
    assert a >= -max(o.tol/o.mass) and b<0
    left,right = 0.,1.
    for count in range(60):
        if left>0 and 0<=a<2.e-9 and right-left<2.e-6:
            tied = np.flatnonzero((upper<=b+1.e-12)&(lower<=a+1.e-12))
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
        candidate = probe(old.time+t*(clock-old.time))
        rows = minimum(o,candidate[1],candidate[3])
        value = min(rows)
        if value>=0:
            lo,left,a,lower = candidate,t,value,rows
        else:
            hi,right,b,upper = candidate,t,value,rows
    else:
        raise ArithmeticError(("entry",a,b,left,right))
    if (minimum(o,lo[0],lo[2]) < -o.tol/o.mass).any():
        raise ArithmeticError("earlier midpoint entry")
    events = []
    for index in tied:
        col = np.unravel_index(index,o.shape)[1]
        new[col] = True
        events.append(dict(row=index,column=col,lo=lo[1].time,hi=hi[1].time,proposed=clock,
                           probes=count,low=lo[3][index],high=hi[3][index]))
    return lo,hi,events,new,queue


def key(name,dose):
    return f"{name}@{dose:+d}"


def manifest(root,name,spec):
    files = [here/(s+".py") for s in ("steering","balance19c","parents","evolve")]
    files.extend((archive.here/"checksums.sha256",archive.previous/"checksums.sha256",
                  Path(os.environ["UMFPACK"]).resolve(),root/"parent"/(name+".json")))
    return dict(base=base,version=version,name=name,branch=json.loads(spec.identity),
                inversion=not spec.dose_MPa,sha256={str(p.name if p.parent!=archive.here
                else "19b2-checksums"):digest(p) for p in files})


def advance(root,name,dose,until=44,resume=False):
    assert __debug__ and dose in (-2,-1,0,1,2) and 28<until<=44
    assert all(os.environ[k]=="1" for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"))
    wall,cpu = time.perf_counter(),time.process_time()
    spec,path,(old,release,queue) = parent(root,name,dose)
    name = key(name,dose)
    folder = root/"work"/name
    settings = manifest(root,path.parent.name,spec)
    file = root/"manifests"/(name+".json")
    if resume:
        assert json.loads(file.read_text())==settings
    else:
        folder.mkdir(parents=True)
        file.write_text(json.dumps(settings,sort_keys=True,indent=2)+"\n")
    o = spec.plane()
    solver = Steering(o,spec)
    solver.library = ctypes.CDLL(os.environ["UMFPACK"])
    if not dose:
        solver.lift = central(o)
    mechanics.Factor = MeasuredFactor
    pivots = MeasuredFactor.pivots
    pivots.clear()
    def prior(key):
        path = folder/(key+".csv")
        return table(path) if resume and path.exists() else []
    rows,events,retries,costs = map(prior,("audit","events","retries","cost"))
    if resume:
        assert not (folder/"failed.npz").exists()
        paths = sorted(folder.glob("step*.npz"))
        assert len(paths)*2 == len(rows)
        old,release,queue = loading.restore(spec,paths[-1])
        assert abs(old.time-float(rows[-1]["time"])) < 1.e-18
    else:
        # Match the incoming stage pair, guesses and remaining absolute times.
        prior_step = int(path.stem[4:])-1
        before = loading.read(path.with_name(f"step{prior_step:04d}.npz"))[1]
        loading.snapshot(folder/"start.npz",spec,before,*loading.read(path),release,queue)
    start = recover(solver,old)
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
                      backend="UMFPACK",rcond=min((p[0] for p in pivots),default=1.),
                      min_pivot=min((p[1] for p in pivots),default=1.),
                      weak_pivots=sum(p[0]<1.e-12 for p in pivots),
                      symbolic=solver.analysis,reduced=solver.reduced)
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
        if not dose:
            reference = path.with_name("step%04d.npz"%(int(path.stem[4:])+step))
            for a,b in zip(loading.read(reference),(mid,end)):
                assert loading.same(a,b),(step,[k for k in vars(a) if not np.array_equal(vars(a)[k],vars(b)[k])])
            _,mask,targets = loading.restore(archive.case(path.parent.name),reference)
            assert np.array_equal(mask,pending) and targets==todo
        if entries or step%25 == 0 or round(old.time*1.e6,9) in (30,32,34,36,38,40,42,44):
            flush()
    if not costs or int(costs[-1]["step"]) != len(rows)//2:
        flush()
    assert abs(old.time-until*1.e-6) < 1.e-16
    if not queue:
        assert not release.any()


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("name")
    parser.add_argument("dose",type=int)
    parser.add_argument("--until",type=float,default=44.)
    parser.add_argument("--resume",action="store_true")
    advance(**vars(parser.parse_args()))
