"""Perturb only an entry clock starting from one neutral pre-grant state."""
from pathlib import Path
import argparse
import ctypes
import os
import numpy as np
from check20b import (cases, inputs, reference, FullSearch, audit, recover, save, read, G,
                      peak, wide, loading, bounds)


def experiment(raw,run,j,last,station,out):
    spec = inputs(cases[run])
    parent_dir = reference(cases[run])
    full = FullSearch(spec)
    o,solver = full.o,full.solver
    solver.library = ctypes.CDLL(os.environ["UMFPACK"])
    assert solver.lift is None
    def history(k):
        return loading.read(parent_dir/f"step{k:04d}.npz")
    def native(k):
        return read(raw/run/f"step{k:04d}.bin",o)

    # Both continuations start from precisely the same native Python endpoint.
    # The grant is verified by both histories independently before this test.
    before = history(j-1)[1]
    parent = [before,before]
    low = native(j)
    ref_times = [history(j)[1].time,low.end.state.time]
    assert 0<abs(ref_times[0]-ref_times[1])<1.e-12
    assert np.array_equal(low.pending,np.unique(low.ties//9%o.nx))
    with np.load(parent_dir/f"step{j:04d}.npz") as meta:
        assert np.array_equal(np.flatnonzero(meta["next_release"]),low.pending)
    print(run,j,last,"address",station,"x",o.x.x[station],"pre-grant birth",before.birth[station],
          "clocks",ref_times,"separation",ref_times[1]-ref_times[0],flush=True)
    rows = []
    for k in range(j,last+1):
        pair = native(k)
        reference_pair = history(k)
        times = ref_times if k==j else [reference_pair[1].time]*2
        if k>j:
            assert pair.end.state.time==times[0]
        release = np.isin(np.arange(o.nx),low.pending) if k==j+1 else np.zeros(o.nx,bool)
        variants = []
        for old,time in zip(parent,times):
            mid,end,*_ = solver.trial(old,time,spec.shear(time),release)
            checks,work,_ = audit(spec,solver,old,recover(solver,old),mid,end)
            for row in checks:
                row.update(work)
                assert all(row[q]<v for q,v in bounds.items())
            variants.append((mid,end))
        for stage,label in enumerate(("mid","end")):
            p,q = (v[stage] for v in variants)
            p0,q0 = reference_pair[stage],getattr(pair,label).state
            fp,fq = recover(solver,p),recover(solver,q)
            native_fields = recover(solver,q0)
            # Exact quotient difference for the uncondensed inventory equation.
            def terms(s,fields):
                return o.integral(fields["F"]*fields["Z"])[station],o.integral(fields["F"])[station]/G
            drive1,c1 = terms(p,fp)
            drive2,c2 = terms(q,fq)
            delta = q.f[station]-p.f[station]
            observed = q0.f[station]-p0.f[station]
            if c2>0:
                drive = (drive2-drive1)/c2
                capacity = -p.f[station]*(c2-c1)/c2
                slip = -(q.slip[station]-p.slip[station])/c2
            else:
                drive = capacity = slip = wide(0)
            rows.append(dict(run=run,step=k,stage=label,time=q.time,station=station,x=o.x.x[station],
                             ref_f=p0.f[station],native_f=q0.f[station],observed_Pa=observed,
                             shifted_Pa=delta,unexplained_Pa=observed-delta,replay_C=c2,
                             drive_Pa=drive,capacity_Pa=capacity,inventory_Pa=slip,
                             closure_Pa=delta-drive-capacity-slip,slip=q.slip[station],dU=q.slip[station]-p.slip[station],
                             rate=q.V[station],dV=q.V[station]-p.V[station],age=q.theta[station],
                             dtheta=q.theta[station]-p.theta[station],max_ref_f=peak(p0.f-p.f),
                             max_native_f=peak(q0.f-q.f),max_native_V=peak(q0.V-q.V),
                             max_native_U=peak(q0.slip-q.slip),max_native_phase=peak(q0.d-q.d),
                             max_native_energy=max(abs(fq[t]-native_fields[t]) for t in ("bulk","spring","fracture"))))
        parent = [v[1] for v in variants]
        print(k,"observed / shifted / unexplained",*(float(rows[-1][s]) for s in
              ("observed_Pa","shifted_Pa","unexplained_Pa")),"closure",rows[-1]["closure_Pa"],flush=True)
        save(out,rows)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw",type=Path)
    parser.add_argument("run",choices=cases)
    for key in ("j","last","station"):
        parser.add_argument(key,type=int)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    experiment(**vars(args))
