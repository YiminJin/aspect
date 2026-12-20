"""Check fresh solves, inactive permissions, restart, obstacle release and repeated physical probes."""
import csv
import numpy as np
from stages import root, Coupled, ActivationPlane, keys, tips, table, peak, restore
from experiment import same, validate
from audit_tr import check_pair
from check_entry import compare, checks, recover


def repeat(o):
    folder = root/"fe/e16"
    initial,pending = restore(folder/"start.npz",o)
    parent = initial[1]
    g,e = [restore(folder/f"step{j:03}.npz",o)[0] for j in (1,2)]
    solver = Coupled(o)
    solver.incoming_stage = initial[0]
    veto = solver.trial(parent,e[1].time,pending)
    validate(o,parent,veto)
    # The veto discarded all trial changes. No accepted state is owned by the solver.
    actual = solver.trial(parent,g[1].time,pending)
    independent,permission = restore(folder/"start.npz",o)
    same(initial,independent)
    same(g,actual)
    assert np.array_equal(permission,pending)
    solver = Coupled(o)
    solver.incoming_stage = independent[0]
    unused = np.array([1,o.ns-2])
    augmented = solver.trial(independent[1],g[1].time,np.sort(np.r_[permission,unused]))
    for s,t in zip(augmented[:2],g[:2]):
        assert not s.theta[unused].any() and np.isinf(s.birth[unused]).all()
        assert np.array_equal(s.theta>0,t.theta>0)
        metrics = compare(o,s,t,recover(o,s),recover(o,t))
        checks(metrics)
        yield dict(case="unused",time=s.time,**metrics)
    # Cold restore after permission and after the moving rows change.
    for j in (1,12):
        previous,_ = restore(folder/f"step{j:03}.npz",o)
        solver = Coupled(o)
        solver.incoming_stage = previous[0]
        reference,_ = restore(folder/f"step{j+1:03}.npz",o)
        repeated = solver.trial(previous[1],reference[1].time,[])
        same(reference,repeated)
        yield dict(case="restored",time=reference[1].time,step=j+1)


def obstacle(o,name,reference=False):
    folder = root/"fe"/name
    prev,_ = restore(folder/"start.npz",o)
    for i,path in enumerate(sorted(folder.glob("step*.npz")),1):
        actual,_ = restore(path,o)
        old = prev[1]
        g,e,rg,re = actual
        # Test the pair(s) with a change and a neighboring pair.
        if np.any((g.d[tips]>old.d[tips])!=(e.d[tips]>g.d[tips])) or (
                old.theta[keys].any() and np.any((old.d[tips]>prev[0].d[tips])!=(g.d[tips]>old.d[tips]))):
            solver = Coupled(o)
            solver.incoming_stage = prev[0]
            if reference:
                solver.reference_guess = e
            try:
                other = solver.trial(old,e.time,[],relax=True)
            except ArithmeticError as exception:
                print("Relaxed comparison failed",name,i,str(exception),flush=True)
                yield dict(run=name,step=i,failed=1)
            else:
                assert np.array_equal(g.d,other[0].d)
                alt,r = other[1],other[3]
                rel = o.violation(alt.d,old.d,r)
                assert rel<1
                for j in tips:
                    yield dict(run=name,step=i,time=e.time,row=j,failed=0,healing=max(0.,g.d[j]-alt.d[j]),
                               violation=rel,change=alt.d[j]-e.d[j],force=peak(alt.f-e.f),rate=peak(alt.V-e.V),
                               internal=g.d[j],end=e.d[j],alternative=alt.d[j],reaction=r[j]/o.mass[j])
        prev = actual


def probes(o,name):
    folder = root/"fe"/name
    with (folder/"event.csv").open() as stream:
        origin = float(next(csv.DictReader(stream))["origin"])
    for path in sorted(folder.glob("step*.npz")):
        with np.load(path) as data:
            if float(data["etime"])==origin:
                old = restore(path,o)[0][1]
                break
    else:
        raise ValueError((name,origin))
    start = recover(o,old)
    for key in ("low","high","rejected"):
        pair,_ = restore(folder/(key+".npz"),o)
        for r,s,C,D,f in check_pair(o,old,pair,start,True):
            assert r["count"]==64 and not r["added"]
            yield dict(run=name,case=key,**r)


def relaxation(o):
    answers = []
    for name in ("e8","e16","e32","e32-4","s32","u16","u32","u32-4","u64","v64"):
        answers.extend(obstacle(o,name,True))
        table(root/"relaxed.csv",answers)


if __name__=="__main__":
    o = ActivationPlane()
    table(root/"repeat.csv",list(repeat(o)))
    result = []
    for name in ("e8","e16","e32","e32-4","s32","u16","u32","u32-4","u64","v64"):
        result.extend(obstacle(o,name))
        table(root/"obstacle.csv",result)
        print(name,len(result),flush=True)
    result = []
    for event in sorted((root/"fe").glob("*/event.csv")):
        result.extend(probes(o,event.parent.name))
        table(root/"probes.csv",result)
    relaxation(o)
