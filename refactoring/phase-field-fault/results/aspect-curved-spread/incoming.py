"""Verify both complete restart pairs at 5.75 µs, including the work omitted by write_pair."""
import shutil

import numpy as np

from common import (ActivationPlane, data, prior, start, root, first_time, read, write,
                    recover, restore, native_read, peak, wide, G, compare, checks)
from fixed import archived_states, compare_fields

inputs = data/"inputs"


def carry():
    inputs.mkdir(exist_ok=True)
    o = ActivationPlane()
    reports = []
    for n in ("32","64"):
        label = "active"+n
        clock = root/f"python{n}_proposals.csv"
        shutil.copyfile(clock,inputs/clock.name)
        cost, = read(root/("regen"+n)/"fe"/label/"done.csv")
        write(inputs/("regenerated"+n+".csv"), [cost])
        native = root/"native"/("cold"+n)
        left = native_read(native/"start.bin",o)
        right, grant = restore(start/("python"+n+".npz"),o)
        assert not len(left.pending) and not len(left.ties) and not len(grant)
        ledger = [r for r in read(prior/"data/ledger.csv.gz") if r["run"]==label][-1]
        work = np.array([ledger["ledger_"+f] for f in ("wall","friction","radiation")],wide)
        assert np.array_equal(work,np.loadtxt(native/"opening.txt",dtype=wide))
        initial = np.loadtxt(root/("python"+n)/"work.txt",dtype=wide)
        assert peak(work-initial)<1.e-9
        # The last two archived frames contain all phase and point histories.
        from collections import deque
        frames = deque(archived_states(o,label),maxlen=2)
        for k,side in enumerate((left.mid,left.end)):
            record = frames.popleft()
            compare_fields(o,side.s,side.rows,record,0,side.A)
            compare_fields(o,right[k],right[2+k],record,1)
            f = recover(o,side.s)
            live = side.s.theta>0
            assert np.array_equal(side.keys,np.flatnonzero(live))
            assert np.array_equal(side.s.birth,right[k].birth)
            assert set(side.s.birth[live])=={0.,wide(read(root/("python"+n)/"formation.csv")[0]["low"]).astype(float)}
            C = o.integral(f["F"]*o.R)/G
            metrics = compare(o,side.s,right[k],f,recover(o,right[k]))
            metrics.update(stage=k,time=side.s.time,run=label,capacity=peak(C[live]/side.C[live]-1),
                           phase=peak((side.rows-f["phase"])/o.mass),ledger=peak(work-initial),
                           count=len(side.keys),pending=len(left.pending),exact_archive=1,
                           wall=abs(work[0]-initial[0]))
            checks(metrics)
            reports.append(metrics)
        assert left.end.s.time==right[1].time==first_time
        print(label, "full pairs exact, work differences",work-initial)
    write(inputs/"restart.csv",reports)
    for label in ("python32","python64","history64"):
        for name in ("stages.csv.gz","cost.csv","formation.csv","work.txt"):
            shutil.copyfile(root/label/name,inputs/(label+"_"+name))


if __name__=="__main__":
    carry()
