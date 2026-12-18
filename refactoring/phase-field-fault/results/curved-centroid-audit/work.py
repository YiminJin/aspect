"""Reopen the offending proposal and audit both wall lifts on the active ramp."""
from pathlib import Path
from copy import copy
import sys
import numpy as np

from archive import case, archive, loading, save, table
from chart import G
from mechanics import Mechanics
from physical import recover, audit
from wall import action, alternate


def tests(o):
    other = alternate(o)
    correction = tuple(a-b for a,b in zip((*o.test,o.boundary),o.nodal_test))
    def reaction(state,fields):
        def work(trial):
            return action(o,state,fields["A"],*trial)
        return np.array([fields["resultant"],fields["reaction"],work(o.nodal_test),
                         work(correction),work(other),work((*o.test,o.boundary))])
    return reaction


def compare(name,i,start,end,old,state):
    wall,fixed,nodal,extra,alt,recomputed = (state.shear-old.shear)/(2*G)*(start+end)
    row = dict(name=name,step=i,us=state.time*1.e6,wall=wall,old_gap=wall-nodal,
               omitted=extra,gap=wall-fixed,alternative=wall-alt,
               additivity=fixed-nodal-extra,action=fixed-recomputed)
    assert max(abs(row[k]) for k in ("gap","alternative","action","additivity"))<1.e-9,row
    if case(name).beta==0:
        assert abs(extra)<1.e-11
    return row


def replay(root):
    name = "3_f_1"
    folder = root/"rejection/work"/name
    spec = case(name)
    o = spec.plane()
    solver = Mechanics(o,spec.pressure_MPa*1.e6,spec.birth_age)
    old,release,queue = loading.restore(spec,folder/"failed_parent.npz")
    mid,end = loading.read(folder/"failed.npz")
    assert abs(old.time-.75e-6)<1.e-16 and abs(end.time-.875e-6)<1.e-16
    assert queue[0]==end.time and not release.any()
    start = recover(o,old)
    checks,work,final = audit(spec,solver,old,start,mid,end)
    test = tests(o)
    r = compare(name,49,test(old,start),test(end,final),old,end)
    legacy = copy(o)
    legacy.test,legacy.boundary = o.nodal_test[:2],o.nodal_test[2]
    nodal = (end.shear-old.shear)/(2*G)*sum(recover(legacy,s)["reaction"] for s in (old,end))
    r["as_rejected"] = work["wall"]-nodal
    assert abs(r["as_rejected"]-r["old_gap"])<1.e-13
    r["energy_gap"] = work["identity"]
    assert abs(r["old_gap"]+1.47402e-9)<1.e-14 and abs(r["omitted"]+1.47436e-9)<1.e-14
    assert abs(r["gap"]-3.36e-13)<1.e-14
    save(root/"data/replay.csv",[r])
    print(r)


def ramp(root,name):
    folder = (archive if name=="3_p_0" else root)/"work"/name
    o = case(name).plane()
    old = loading.read(folder/"start.npz")[1]
    test = tests(o)
    start = test(old,recover(o,old))
    data = []
    for i,path in enumerate(sorted(folder.glob("step*.npz")),1):
        state = loading.read(path)[1]
        end = test(state,recover(o,state))
        data.append(compare(name,i,start,end,old,state))
        start,old = end,state
        if abs(old.time-8.e-6)<1.e-17:
            break
    if name=="3_f_1":
        donor = root/"rejection/work"/name
        for i in range(50):
            file = f"step{i:04d}.npz" if i else "start.npz"
            with np.load(folder/file) as fresh,np.load(donor/(file if i<49 else "failed.npz")) as ref:
                assert fresh.files==ref.files
                for k in fresh.files:
                    assert np.array_equal(fresh[k],ref[k]),(i,k)
    save(root/"data"/("ramp-"+name+".csv"),data)
    print(name,len(data),data[-1]["us"],max(abs(r["gap"]) for r in data),flush=True)


if __name__=="__main__":
    root = Path(sys.argv[1])
    for name in sys.argv[2:]:
        if name=="failure":
            replay(root)
        else:
            ramp(root,name)
