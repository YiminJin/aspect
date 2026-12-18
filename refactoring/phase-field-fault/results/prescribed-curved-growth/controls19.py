"""Analytic null paths, physical all-row margins and release replay."""
from dataclasses import replace
from pathlib import Path
import ctypes
import os
import sys

import numpy as np

from chart import loading, G, columns, save, table, peak, ell
from mechanics import Mechanics, initial
from propagate import case, attempt
from physical import recover,audit
from sparse19 import central


def nulls(root):
    results = []
    for tag in ("f","p","m"):
        for mode in ("rest","empty"):
            name = "3_"+tag+"_0_"+mode
            spec = case(name)
            o = spec.plane()
            s = initial(o,spec.birth_age)
            solver = Mechanics(o,6.e6,spec.birth_age)
            # For the unseeded solution the only changing row is affine
            # in S^2. The all-time minimum is attained at the peak.
            sample = s
            baseline = recover(o,s)
            low = 1.
            for t in (spec.T,44.e-6):
                trial = solver.trial(sample,t,spec.shear(t))
                mid,end = trial[:2]
                assert np.array_equal(end.d,o.base) and not end.u.any() and not end.slip.any()
                for state in (mid,end):
                    current = recover(o,state)
                    if mode == "empty":
                        exact = o.N.T@(o.w*(1-(state.shear*o.metric.cos2/85.e6)**2))*60000/o.mass
                        assert min(exact) >= 1-(82/85)**2-1.e-14
                        assert peak(current["phase"]/o.mass-exact)<1.e-13
                        low = min(low,min(exact))
                    else:
                        assert peak(state.theta[s.theta>0]-spec.birth_age-state.time)<1.e-14
                _,_,baseline = audit(spec,solver,sample,baseline,mid,end)
                sample = end
            results.append(dict(name=name,rows=len(o.base),min_margin=low if mode=="empty" else "",
                                d_change=peak(sample.d-s.d),slip=peak(sample.slip),
                                clocks=np.count_nonzero(sample.theta),time=sample.time))
    save(root/"data/null.csv",results)


def replay(root,name):
    spec = case(name)
    folder = root/"work"/name
    events = table(folder/"events.csv")
    step = int(events[0]["step"])
    o = spec.plane()
    solver = Mechanics(o,spec.pressure_MPa*1.e6,spec.birth_age)
    cost = table(folder/"cost.csv")
    first = next(row for row in cost if int(row["step"])>=step)
    if first["backend"]=="UMFPACK":
        solver.library = ctypes.CDLL(os.environ["UMFPACK"])
    if int(first["reduced"]):
        solver.lift = central(o)
    source = folder/f"step{step-1:04d}.npz"
    parent,release,queue = loading.restore(spec,source)
    def identical(pair,file):
        assert all(loading.same(a,b) for a,b in zip(pair,loading.read(file)))
    lo,hi,tied,pending,todo = attempt(spec,solver,parent,queue,release)
    file = folder/f"step{step:04d}.npz"
    identical(lo,file)
    identical(hi,folder/f"high{step}.npz")
    old,incoming,targets = loading.restore(spec,file)
    assert np.array_equal(pending,incoming) and todo==targets and pending.sum()==2
    assert loading.same(parent,loading.restore(spec,source)[0])
    assert not old.theta[pending[o.x.cell]].any()
    pair,_,_,_,_ = attempt(spec,solver,old,todo,pending)
    identical(pair,folder/f"step{step+1:04d}.npz")
    try:
        loading.restore(replace(spec,birth_age=2.),file)
    except ValueError:
        pass
    else:
        raise AssertionError("wrong birth clock accepted")
    # Discard a converged trial at first release. Split from the same low
    # parent and compare direct execution with two cold native restores.
    split = root/("retry-"+name)
    split.mkdir(exist_ok=True)
    revised = [.5*(old.time+todo[0]),*todo]
    loading.snapshot(split/"retry.npz",spec,old,*pair[:2],pending,todo[1:])
    checkpoint = split/"low.npz"
    loading.snapshot(checkpoint,spec,old,old,old,pending,revised)
    before = recover(o,old)
    for j in range(2):
        fresh,m,q = loading.restore(spec,checkpoint)
        result,_,_,next_release,next_queue = attempt(spec,solver,old,revised,pending)
        check = attempt(spec,solver,fresh,q,m)[0]
        assert all(loading.same(x,y) for x,y in zip(result[:2],check[:2]))
        assert all(np.array_equal(x,y) for x,y in zip(result[2:],check[2:]))
        _,_,before = audit(spec,solver,old,before,*result[:2])
        checkpoint = split/f"half{j}.npz"
        loading.snapshot(checkpoint,spec,old,*result[:2],next_release,next_queue)
        old,pending,revised = result[1],next_release,next_queue
    assert old.time == todo[0] and (old.birth[incoming[o.x.cell]]==lo[1].time).all()
    save(root/f"data/replay-{name}.csv",[dict(name=name,step=step,columns=incoming.sum(),
         events=len(tied),time=lo[1].time,upper=hi[1].time,target=todo[0],
         exact_bracket=1,exact_outgoing=1,exact_halves=2,bad_clock_refused=1)])


if __name__ == "__main__":
    base = Path(sys.argv[1])
    for name in sys.argv[2:]:
        if name == "null":
            nulls(base)
        else:
            replay(base,name)
