"""Check each retained independent interval, including the low, high and first positive stages."""
import gc
import sys
import numpy as np
from check_entry import root, restore, Plane, recover, checks, stage, work, table, peak, gate
from plane import G


def review(name):
    strike, normal = (8 if name=="along" else 6),(8 if name=="across" else 6)
    o = Plane(strike,normal)
    folder = root/name
    files = sorted(folder.glob("step*.npz"))
    begin = 86 if name in ("ref","along","across") else 0
    initial = files[begin-1] if begin else folder/"start.npz"
    pair,pending = restore(initial,o)
    old = origin = pair[1]
    foot = np.flatnonzero(old.theta)[-1]
    before = recover(o,old)
    records = []
    rows = []
    entry = None
    for j,path in enumerate(files[begin:],begin+1):
        pair,grant = restore(path,o)
        mid,end,rm,re = pair
        half = (end.time-old.time)/2
        assert half>0 and np.array_equal(mid.birth,end.birth)
        assert np.isin(np.flatnonzero((end.theta>0)&(old.theta==0)),pending).all()
        if len(grant):
            assert not len(pending) and entry is None
            entry = j
            high,_ = restore(folder/f"high{j:03}.npz",o)
            rejected,_ = restore(folder/f"rejected{j:03}.npz",o)
            minimum,tied = gate(o,old.theta>0,re)
            hi,upper = gate(o,old.theta>0,high[3])
            assert gate(o,old.theta>0,rm)[0]>=0 and 0<=minimum<2.e-9 and hi<0
            assert 0<(high[1].time-end.time)/(rejected[1].time-old.time)<2.e-6
            common = np.intersect1d(tied,upper)
            assert np.array_equal(common,[3689,4086])
            assert np.array_equal(grant,np.flatnonzero((o.meet[common//9].sum(axis=0).A1>0)&(old.theta==0)))
        start = before
        for k,(prior,s) in enumerate(((old,mid),(mid,end))):
            f = recover(o,s)
            stats = stage(o,old,prior,before,s,f,mid,half,(k+1)*half)
            record = dict(run=name,step=j,stage=k,dt=2*half,grant=len(grant),**stats)
            if k:
                record.update(work(o,old,mid,end,start,f))
            checks(record)
            records.append(record)
            before = f
            # Compare a common foot and an arclength integral, independent of station IDs.
            newborn = (s.theta>0)&(origin.theta==0)
            rows.append(dict(run=name,step=j,stage=k,time=s.time,grant=len(grant),live=stats["count"],
                             foot=o.rays.foot[foot],slip=s.slip[foot]-origin.slip[foot],
                             volume=o.ds@(s.slip-origin.slip),new_slip=peak(s.slip[newborn]),
                             width=sum(o.ds[newborn]),total_phase=o.mass@s.d,
                             first=s.d[4086],opposite=s.d[3768],first_r=f["phase"][4086]/o.mass[4086],
                             other_r=f["phase"][3768]/o.mass[3768]))
        old,pending = end,grant
    assert entry and len(files)-entry>=2 and not len(pending)
    table(root/(name+"-audit.csv"),records)
    table(root/(name+"-trace.csv"),rows)
    print(name,len(records),"equilibria checked",flush=True)


if __name__=="__main__":
    for case in sys.argv[1:]:
        review(case)
        gc.collect()
