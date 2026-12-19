"""Private one-thread histories. No archive reader or reference event input."""
import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import resource
import time
import numpy as np

from sections19d import Bulk, inputs, columns
from growth19d import Growth
from material19d import prepare, restore
from auditor19d import FullSearch, accept
from chart import save, peak


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def archive_pair(path,states,labels):
    fields = {prefix+"_"+k:v for prefix,s in zip(("mid","end"),states) for k,v in vars(s).items()}
    np.savez_compressed(path,labels=labels,**fields)


def record_decision(solver,auditor):
    # All decisions of this attempt are complete. No field, label, normal,
    # minimum or permission comes back from the independent search.
    for result in solver.checks:
        auditor.check(result)
    solver.checks.clear()


def run(root,tag,until,start=None,width=1,reverse=False):
    if not __debug__:
        raise RuntimeError("The physical checks require enabled Python assertions")
    start_cpu,start_wall = time.process_time(),time.perf_counter()
    spec = inputs("3_f_0_split" if tag.startswith("flat") else "3_p_0",2 if tag.startswith("plus") else 0)
    dest = root/tag
    dest.mkdir()
    bulk = Bulk(spec)
    solver = Growth(bulk,spec,width,reverse)
    registry = solver.registry
    if start is None:
        assert not spec.dose_MPa
        parent = prepare(registry,spec)
    else:
        initial = replace(spec,dose_MPa=0) if spec.dose_MPa and start.parent.name=="rise" else spec
        parent = restore(start,initial,bulk)
        if spec.dose_MPa and initial!=spec:
            assert abs(parent.end.time-28.e-6)<1.e-16
        registry.prepare(columns(parent.end.d,bulk),parent.pending)
    parent.save(dest/"start.npz",spec)
    config = dict(spec=json.loads(spec.identity),width=width,reverse=reverse,
                  source=f"{start.parent.name}/{start.name}" if start else "preparation",
                  link=digest(start) if start else "",start=digest(dest/"start.npz"),
                  start_us=float(parent.end.time*1.e6),until=until)
    (dest/"manifest.json").write_text(json.dumps(config,indent=2,sort_keys=True)+"\n")
    build = time.process_time()-start_cpu
    auditor = FullSearch(spec)
    audit_cpu = time.process_time()-start_cpu-build
    work,events,retries,attempts,costs,history = [],[],[],[],[],[]
    step = 0

    def flush():
        cost = dict(step=step,us=parent.end.time*1.e6,calls=solver.calls,
                    iterations=solver.iterations,corrections=solver.corrections,reduced=solver.reduced,
                    attempts=len(attempts),retries=len(retries),entries=len(events),
                    cpu=time.process_time()-start_cpu,wall=time.perf_counter()-start_wall,
                    build=build,audit_cpu=audit_cpu,assembly=solver.assembly,factor=solver.factor,
                    solve=solver.backsolve,peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        costs.append(cost)
        for name,rows in (("cost",costs),("events",events),("retries",retries),("attempts",attempts),
                          ("audit",work),("geometry",registry.log),("history",history),
                          ("screen",auditor.results)):
            if rows:
                save(dest/(name+".csv"),rows)
        print(tag,step,cost["us"],len(parent.labels),len(events),cost["corrections"],cost["cpu"],flush=True)

    while parent.end.time<until*1.e-6-1.e-17:
        seq = len(attempts)+1
        assert seq<750
        start_attempt = time.process_time()
        previous = solver.corrections
        clock = parent.targets[0]
        report = dict(attempt=seq,step=step+1,old=parent.end.time,target=clock,
                      parent_labels=len(parent.labels),permissions=int(parent.pending.sum()))
        try:
            trial,high,entries = solver.decide(parent,seq)
        except (ArithmeticError,RuntimeError) as error:
            report.update(outcome="retry",corrections=solver.corrections-previous,
                          cpu=time.process_time()-start_attempt,checks=len(solver.checks))
            attempts.append(report)
            retries.append(dict(**report,cause=str(error)))
            print(retries[-1],flush=True)
            if solver.unconverged:
                info = solver.unconverged
                np.savez_compressed(dest/f"failed{seq}.npz",**info)
            parent.save(dest/f"parent{seq}.npz",spec)
            t = time.process_time()
            record_decision(solver,auditor)
            audit_cpu += time.process_time()-t
            registry.retain(columns(parent.end.d,bulk),parent.pending,"rollback")
            if clock-parent.end.time<1.e-13 or len(retries)>30:
                flush()
                raise
            parent = replace(parent,targets=((clock+parent.end.time)/2,*parent.targets))
            parent.save(dest/f"split{seq}.npz",spec)
            continue
        report.update(outcome="entry" if entries else "regular",corrections=solver.corrections-previous,
                      cpu=time.process_time()-start_attempt,checks=len(solver.checks))
        attempts.append(report)
        t = time.process_time()
        try:
            record_decision(solver,auditor)
            checks = accept(auditor,spec,parent,trial,step+1)
        except Exception:
            trial.save(dest/"vetoed.npz",spec)
            flush()
            raise
        audit_cpu += time.process_time()-t
        step += 1
        if high:
            archive_pair(dest/f"high{step}.npz",high,trial.labels)
        events.extend(dict(step=step,attempt=seq,**r) for r in entries)
        registry.record("pending",np.flatnonzero(trial.pending))
        registry.record("activate",np.flatnonzero(parent.pending))
        registry.retain(columns(trial.end.d,bulk),trial.pending,"discard")
        work.extend(checks)
        history.append(dict(step=step,attempt=seq,us=trial.end.time*1.e6,
                            columns=len(np.unique(bulk.x.cell[trial.labels])),labels=len(trial.labels),
                            pending=int(trial.pending.sum()),exposed=len(registry.groups),
                            max_slip_um=1.e6*peak(trial.end.slip)))
        trial.save(dest/f"step{step:04d}.npz",spec)
        parent = trial
        if step%25==0 or entries or round(parent.end.time*1.e6,9) in (8,16,24,28,32,40,until):
            flush()
    assert abs(parent.end.time*1.e6-until)<1.e-9
    return dest/f"step{step:04d}.npz"


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("tag")
    parser.add_argument("until",type=float)
    parser.add_argument("--start",type=Path)
    parser.add_argument("--width",type=int,default=1)
    parser.add_argument("--reverse",action="store_true")
    run(**vars(parser.parse_args()))
