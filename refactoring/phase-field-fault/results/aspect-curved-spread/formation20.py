"""Fresh, vetoed and cold trials across a repeated entry. Keep the original gate."""
from time import perf_counter
import sys

import numpy as np

from common import (ActivationPlane, root, Coupled, empty, gate, permissions, validate,
                    check_pair, recover, restore, read, write, same, native_read,
                    wide, peak)
from native import runs
from native_audit import confirm_restart, costs
from cases import aspect


def replay_fe(o,path):
    cold = []
    for j,event in enumerate(read(path/"events.csv"),1):
        then = perf_counter()
        k = int(event["step"])
        original = path/(f"pair{k-1}.npz" if k>1 else "start.npz")
        parent,grant = restore(original,o)
        old = parent[1]
        assert not len(grant)
        low,high,rejected = (restore(path/f"{label}{j}.npz",o)[0]
                             for label in ("low","high","rejected"))
        solver = Coupled(o)
        solver.incoming_stage = parent[0]
        # Make an unsuccessful advance first. Check both stages including the
        # sign violation on the blocked set before discarding the candidate.
        for trial in (rejected,high,low):
            same(solver.trial(old,trial[1].time,empty),trial)
            same(parent,restore(original,o)[0])
        rebuilt = list(check_pair(o,old,rejected,recover(o,old),restricted=True))
        assert gate(o,old.theta>0,rejected[3])[0]<0 and rebuilt[1][0]["minimum"]<0
        pending,record = permissions(o,old,low,high,rejected[1].time)
        for key,value in record.items():
            assert str(value)==event[key],(key,value,event[key])
        committed,armed = restore(path/f"pair{k}.npz",o)
        same(committed,low)
        assert np.array_equal(armed,pending)
        next_step,after = restore(path/f"pair{k+1}.npz",o)
        assert not len(after)
        fresh = Coupled(o)
        fresh.incoming_stage = committed[0]
        resumed = fresh.trial(committed[1],next_step[1].time,armed)
        same(resumed,next_step)
        validate(o,committed[1],resumed)
        live = old.theta>0
        records = list(check_pair(o,committed[1],resumed,recover(o,committed[1])))
        for r,s,C,D,f in records:
            added = (s.theta>0)&~live
            assert np.array_equal(np.flatnonzero(added),armed)
            assert np.all(s.birth[added]==committed[1].time)
            assert np.array_equal(s.birth[live],old.birth[live])
            assert min(C[added])>0 and min(s.theta[added])>0
        cold.append(dict(step=k,time=committed[1].time,keys=len(armed),
                         width=o.ds[armed].sum(),low=record["low1_rebuilt"],high=record["high1_rebuilt"],
                         rejected=rebuilt[1][0]["minimum"],first=resumed[0].time,
                         min_C=min(records[0][2][armed]),first_V=peak(resumed[0].V[armed]),
                         elapsed=perf_counter()-then,pairs=solver.pairs+fresh.pairs,
                         factors=solver.corrections+fresh.corrections))
    write(path/"cold.csv",cold)
    print(path,cold,flush=True)


def replay_native(o,name):
    source = runs/name
    for event in read(source/"events.csv"):
        j = int(event["step"])
        before = np.loadtxt(source/"accepted.txt",dtype=wide,ndmin=2)
        targets = [float(t) for t in before[j:j+2,2]]
        assert targets
        control = name+"-permission"+str(j)
        path = runs/control
        if not path.exists():
            aspect(control,"handoff",targets,restart=source/f"permission{j}.bin")
        results = np.loadtxt(path/"accepted.txt",dtype=wide,ndmin=2)
        assert np.array_equal(results[:,8:],before[j:j+len(targets),8:])
        assert np.array_equal(np.loadtxt(path/"opening.txt",dtype=wide),before[j-1,17:20])
        parent = native_read(path/"start.bin",o)
        assert len(parent.pending) and len(parent.ties)
        count = 0
        for k in range(len(targets)+1):
            left = source/f"pair{j+k}.bin"
            right = path/(f"pair{k}.bin" if k else "start.bin")
            count += confirm_restart(left,right)
        row = dict(costs(path),equal_values=count,grants=len(parent.pending),work_difference=0)
        write(path/"split.csv",[row])
        print(control,row,flush=True)


if __name__=="__main__":
    o = ActivationPlane()
    for name in sys.argv[1:]:
        if name.startswith("@"):
            replay_native(o,name[1:])
        else:
            replay_fe(o,root/name)
