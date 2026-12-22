"""Read back complete checkpoint fields and reassemble physical checks outside the solver."""
import argparse
from pathlib import Path

import numpy as np

from hold_fe import (ActivationPlane, check_pair, peak, recover, root, restore, read,
                     same, trace, wide, write)
from common import empty
from fields import pairs
from hold_witness import verify_pair


def virgin(o, live, residual):
    # Construct the veto set from section-cell incidence, independently of gate().
    blocked = np.asarray(o.meet[:,~live].getnnz(axis=1)).ravel()>0
    ids = np.flatnonzero(o.allowed & np.repeat(blocked,9))
    assert np.min(residual[~o.allowed])>0
    v = residual[ids]/o.mass[ids]
    return min(v),ids[v<=min(v)+1.e-12]


def verify_events(o, folder, previous, low, serial, event):
    """Check both assembled signs, the tied rows, their entire support and the veto."""
    old = previous[0][1]
    live = old.theta>0
    high = restore(folder/f"high{serial}.npz",o)[0]
    denied = restore(folder/f"rejected{serial}.npz",o)[0]
    same(restore(folder/f"low{serial}.npz",o)[0],low)
    assert (old.time,low[1].time,high[1].time,denied[1].time)==tuple(
        float(event[k]) for k in ("parent","low","high","proposal"))
    assert 0<(high[1].time-low[1].time)/(denied[1].time-old.time)<2.e-6
    attempt, = [r for r in read(folder/"attempts.csv") if not int(r["accepted"])
                and float(r["parent"])==old.time and float(r["end"])==denied[1].time]
    ties = [[],[]]
    out = []
    for label,trial in (("low",low),("high",high),("denied",denied)):
        for k,(r,s,C,D,f) in enumerate(check_pair(o,old,trial,recover(o,old),restricted=True)):
            assert np.array_equal(live,s.theta>0)
            a,b = (virgin(o,live,v) for v in (trial[k+2],f["phase"]))
            if label=="denied":
                # The thrown-away proposal can have crossed at g already. Neither
                # stage can be published. Check the recorded signs without assuming
                # the same g sign as the two short, localized witnesses.
                assert a[0]==wide(attempt[("internal","endpoint")[k]])
                assert (a[0]<0)==(b[0]<0)
                if k:
                    assert a[0]<0
            elif label=="low" or k==0:
                assert a[0]>=0 and b[0]>=0
            else:
                assert a[0]<0 and b[0]<0
            if k and label!="denied":
                ties[0].append(a[1])
                ties[1].append(b[1])
            if label!="denied":
                for tag,v in (("solved",a),("rebuilt",b)):
                    assert wide(event[f"{label}{k}_{tag}"])==v[0]
            out.append(dict(step=event["step"],stage=k,event=label,time=s.time,
                            solved=a[0],rebuilt=b[0],rows=" ".join(map(str,a[1])),
                            independently_tied=" ".join(map(str,b[1])),kkt=r["ratio"],
                            energy=r["identity"],mixed=r["momentum"]))
    ids = np.fromstring(event["ties"],dtype=int,sep=" ")
    assert len(ids) and all(np.array_equal(np.intersect1d(*t),ids) for t in ties)
    assert 0<=wide(event["spread"])<min(wide(event["low1_"+key]) for key in ("solved","rebuilt"))
    touched = np.asarray(o.meet[ids//9,:].getnnz(axis=0)).ravel()>0
    grant = np.flatnonzero(touched & ~live)
    assert np.array_equal(grant,np.fromstring(event["keys"],dtype=int,sep=" "))
    return grant,out


def reassemble(o,folder):
    previous = restore(folder/"start.npz",o)
    final = restore(folder/"end.npz",o)
    history = trace(folder)
    times = read(folder/"stages.csv.gz")
    records,witnesses = [],[]
    events = read(folder/"events.csv") if (folder/"events.csv").is_file() else []
    index = {int(e["step"]):i for i,e in enumerate(events)}
    if (folder/"fields.npz").is_file():
        observations = pairs(o,folder)
    else:
        observations = (restore(folder/f"pair{j}.npz",o)[0] for j in range(1,len(times)//2+1))
    for j,trial in enumerate(observations,1):
        saved = times[2*j-2:2*j]
        metrics = verify_pair(o,folder,previous,trial,saved)
        old = previous[0][1]
        for k,r in enumerate(metrics):
            s = trial[k]
            i = 2*j-2+k
            actual = trial[2+k]
            assembled = recover(o,s)["phase"]
            assert peak(abs(assembled-actual)/o.mass)<1.e-12
            a,b = virgin(o,s.theta>0,actual),virgin(o,s.theta>0,assembled)
            assert min(a[0],b[0])>=0 and a[0]==wide(saved[k]["virgin"]) and b[0]==wide(saved[k]["minimum"])
            move = s.d>old.d
            held = o.allowed & ~move
            masks = [move,s.d>0,actual<0,assembled<0,held & (np.minimum(actual/o.mass,assembled/o.mass)<=o.tol/o.mass)]
            assert np.array_equal(np.packbits(np.stack(masks),axis=1),history["masks"][i])
            for values in (actual,assembled):
                assert max(abs(values[move]/o.tol[move]),default=0)<1 and min(values[held]/o.tol[held])>=-1
            r.update(step=j,virgin=a[0],rebuilt=b[0],tie_count=len(a[1]),
                     tie_mismatch=len(np.setxor1d(a[1],b[1])),held_opposed=int(saved[k]["opposed"]),
                     solved_kkt=saved[k]["raw_ratio"],balance=saved[k]["divergence"],
                     age=saved[k]["age"],law=saved[k]["law"],inventory=saved[k]["inventory"])
            assert r["power"]==0 and wide(saved[k]["wall_rule"])==0
            records.append(r)
            old = s
        grant = empty
        if j in index:
            grant,rows = verify_events(o,folder,previous,trial,index[j]+1,events[index[j]])
            witnesses.extend(rows)
        previous = trial,grant
    same(previous[0],final[0])
    assert np.array_equal(previous[1],final[1]) and len(records)==len(times)
    with np.load(folder/"ledger.npz") as ledger:
        assert np.array_equal(ledger["totals"],[wide(times[-1][k+"_total"]) for k in ("wall","friction","radiation")])
        assert np.array_equal(ledger["areas"][:,history["keys"]],[history[k][-1] for k in ("friction","radiation")])
    return records,witnesses


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names",nargs="+")
    p.add_argument("--n",type=int,default=3)
    p.add_argument("--data",type=Path,default=root)
    a = p.parse_args()
    o = ActivationPlane(n=a.n)
    for name in a.names:
        rows,witnesses = reassemble(o,a.data/name)
        output = root/"checks"/name
        output.mkdir(exist_ok=True,parents=True)
        write(output/"physical.csv.gz",rows)
        if witnesses:
            write(output/"events.csv",witnesses)
        print(name,len(rows),"stages",len(witnesses),"witness stages",
              "max independent KKT",max(r["kkt"] for r in rows),flush=True)
