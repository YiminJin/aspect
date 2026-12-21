"""Audit a native interval against the FE equations, its own ledger and the FE solution."""
from time import perf_counter
import gzip
import re
import sys

import numpy as np

from common import (ActivationPlane, root, peak, read, write, wide, save, restore, as_trial, native_read,
                    permissions, checks, recover, same, work, energy)
from matched_stages import audit_stage
from native import runs
from advance import Observations, presets, checkpoint
from comparison import Frame, differences


def confirm_restart(before, after):
    def values(path):
        if path.is_file():
            return np.fromfile(path,wide)
        return np.frombuffer(gzip.decompress(path.with_suffix(".bin.gz").read_bytes()),wide)
    x,y = values(before),values(after)
    assert np.isfinite(x).all() and np.array_equal(x,y), (before,after)
    assert np.array_equal(np.signbit(x),np.signbit(y)), (before,after)
    return len(x)


def costs(folder):
    raw = (folder/"run.log").read_text()
    trace,exit_log = raw.split("Private TR-BDF2 replay complete")
    elapsed,cpu,memory = re.findall(r"Process 0 seconds ([\d.]+) cpu ([\d.]+) KiB (\d+)",exit_log)[-1]
    residuals = [float(v) for v in re.findall(r"maximum true relative residual ([\d.e+-]+)",trace)]
    factors = [int(v) for v in re.findall(r"Growing UMFPACK factorizations (\d+)",trace)]
    records = np.loadtxt(folder/"accepted.txt",dtype=wide,ndmin=2)
    final = records[-1]
    assert sum(factors)==final[5] and max(residuals)<8.e-13
    return dict(run=folder.name,elapsed=elapsed,cpu=cpu,KiB=memory,steps=len(records),
                pairs=int(final[3]),factors=sum(factors),corrections=int(final[4]),
                true_residual=max(residuals),time=final[2])


def incoming(o, label, i):
    baseline = runs/("cold"+presets[label][0][-2:])/"start.bin"
    initial = native_read(baseline,o).end.s
    folder = runs/f"{label}{i:02}"
    parent = native_read(folder/"start.bin",o)
    ledger = np.loadtxt(folder/"opening.txt",dtype=wide)
    areas = np.zeros((2,o.ns),wide)
    if i>1:
        previous = runs/f"{label}{i-1:02}"
        last,grant,totals,areas = checkpoint(o,previous)
        same(as_trial(parent),last)
        assert np.array_equal(parent.pending,grant) and peak(totals-ledger)<1.e-9
        accepted = np.loadtxt(previous/"accepted.txt",dtype=wide,ndmin=2)
        confirm_restart(previous/f"pair{len(accepted)}.bin",folder/"start.bin")
        assert np.array_equal(ledger,accepted[-1,17:20])
    else:
        confirm_restart(baseline,folder/"start.bin")
        assert np.array_equal(initial.birth,parent.end.s.birth)
    return Observations(o,initial,(as_trial(parent),parent.pending,ledger,areas))


def permission(o, folder, old, native, ledger):
    if len(native.pending)==0:
        assert not len(native.ties)
        return None
    suffix = str(int(ledger[3]))
    low,high = (as_trial(native_read(folder/(label+suffix+".bin"),o)) for label in ("low","high"))
    report = np.loadtxt(folder/("formation"+suffix+".txt"),dtype=wide)
    assert report[0]==old.time and report[2]==low[1].time and report[3]==high[1].time
    same(low,as_trial(native))
    grant,record = permissions(o,old,low,high,float(report[1]))
    assert np.array_equal(grant,native.pending)
    assert record["ties"]==" ".join(map(str,native.ties))
    return dict(step=int(ledger[0]),**record)


def compare_interval(o, folder, source, stream):
    then = perf_counter()
    previous = restore(source/"start.npz",o)[0][1]
    refs = read(source/"stages.csv.gz")
    accounting = np.loadtxt(folder/"accepted.txt",dtype=wide,ndmin=2)
    assert len(refs)==2*len(accounting)
    opening = np.loadtxt(folder/"opening.txt",dtype=wide)
    matches,events = [],[]
    save(folder/"start",stream.pair,stream.pending)
    for step,ledger in enumerate(accounting,1):
        current = native_read(folder/f"pair{step}.bin",o)
        pair = as_trial(current)
        other,pending = restore(source/f"pair{step}.npz",o)
        assert np.array_equal(current.pending,pending)
        origin = stream.pair[1]
        event = permission(o,folder,origin,current,ledger)
        if event:
            events.append(event)
        before = opening if step==1 else accounting[step-2,17:20]

        def validate_native(k,r,s,f,C,old,totals,held):
            audit_stage(o,folder.name,step,k,current,old,s,f,C,r,ledger,before)
            r["accumulated"] = peak(totals-ledger[17:20]) if k else 0.
            assert r["accumulated"]<1.e-9
            u = other[0] if k else previous
            left = Frame(s,old,pair[k+2],f,k)
            right = Frame(other[k],u,other[k+2],recover(o,other[k]),k)
            row = differences(o,left,right,(old,u),stream.seed,True)
            row.update(step=step)
            reference = refs[2*(step-1)+k]
            for key in (*work,"raw","numerical","obstacle",*energy):
                row[key+"_gap"] = abs(r[key]-wide(reference[key]))
            matches.append(row)
        stream.accept(pair,current.pending,step,validate_native)
        previous = other[1]
    stream.store(folder)
    if events:
        write(folder/"events.csv",events)
    assert len(events)==len(list(folder.glob("formation*.txt")))
    write(folder/"comparison.csv.gz",matches)
    cost = costs(folder)
    cost.update(audit=perf_counter()-then)
    write(folder/"cost.csv",[cost])
    print(folder.name,len(matches),{k:max(float(r[k]) for r in matches) for k in
          ("force","speed","original","actual","left_sub","right_sub","move","actual_held_signs")},
          cost,flush=True)
    for r in matches:
        checks(r)
        assert r["move"]==r["net"]==r["mask_difference"]==0
        assert r["signed_reversals"]==r["actual_held_signs"]==r["rebuilt_held_signs"]==0
        assert max(r[k] for k in ("actual","rebuilt","left_sub","right_sub"))<.5
    (folder/"complete").touch()


if __name__=="__main__":
    label,first,last = sys.argv[1:]
    o = ActivationPlane()
    for i in range(int(first),int(last)+1):
        compare_interval(o,runs/f"{label}{i:02}",root/label/f"{i:02}",incoming(o,label,i))
