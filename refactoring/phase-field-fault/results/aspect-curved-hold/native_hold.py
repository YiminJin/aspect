"""Continue the ASPECT archive. Only the grid of requested times comes from the FE run."""
import argparse
import gzip
import shutil

import numpy as np

from hold_fe import (ActivationPlane, archived, checkpoint, corner, data, peak, read, root, same,
                     wide, write, Observations)
import cases
from common import as_trial, native_read
from native import runs
from native_audit import compare_interval, confirm_restart, costs
from formation20 import replay_native
from free_entry import run as independent_search, overlap
from compact import compact, expand
from phase_samples import store_phase

cases.root = root/"fixed"
assert runs==cases.native==root/"native"


def checkpoint33():
    """This is the native archive written by 20C.9 on its coarse path."""
    old = data/"states/@coarse/33/committed.bin.gz"
    path = runs/"ramp33/committed.bin"
    path.parent.mkdir(exist_ok=True,parents=True)
    raw = gzip.decompress(old.read_bytes())
    if not path.exists():
        path.write_bytes(raw)
    assert path.read_bytes()==raw
    return path


def incoming(o, folder, previous):
    start = folder/"start.bin"
    parent = native_read(start,o)
    opening = np.loadtxt(folder/"opening.txt",dtype=wide)
    if previous=="ramp33":
        pair,grant,totals,areas = archived(o,"@coarse","33")
        ledger = data/"blocks/@coarse/33/accepted.txt.gz"
        equal = 0  # No final full dump here. Compare the two restored stages instead.
    else:
        pair,grant,totals,areas = checkpoint(o,runs/previous)
        ledger = runs/previous/"accepted.txt"
        equal = confirm_restart(ledger.parent/f"pair{len(ledger.read_text().splitlines())}.bin",start)
    actual = as_trial(parent)
    same(actual,pair)
    assert np.array_equal(parent.pending,grant)
    before = np.loadtxt(ledger,dtype=wide,ndmin=2)[-1,17:20]
    assert np.array_equal(opening,before) and peak(opening-totals)<1.e-9
    assert (folder/"restart.bin").read_bytes()==(runs/previous/"committed.bin").read_bytes()
    write(folder/"restart.csv",[dict(previous=previous,time=pair[1].time,equal=equal,
                                     pending=len(grant),work=peak(opening-totals))])
    return Observations(o,pair[1],(actual,parent.pending,opening,areas))


def accepted_times(source):
    assert (source/"complete").is_file()
    return [float(r["time"]) for r in read(source/"stages.csv.gz") if int(r["stage"])]


def hold_audit(folder):
    rows = read(folder/"stages.csv.gz")
    ledger = np.loadtxt(folder/"accepted.txt",dtype=wide,ndmin=2)
    opening = np.loadtxt(folder/"opening.txt",dtype=wide)
    assert all(wide(r["external"])==wide(r["wall_rule"])==0 and
               wide(r["wall_total"])==opening[0] and wide(r["shear_lift"])==82.e6 for r in rows)
    assert np.all(ledger[:,[8,11,14]]==0) and np.all(ledger[:,17]==opening[0])


def matched(o, label, index, previous, search):
    tag = f"{index:02}"
    name = label+tag
    source,folder = root/label/tag,runs/name
    if previous=="ramp33":
        checkpoint33()
    if not folder.exists():
        assert shutil.disk_usage(root).free>2*2**30
        cases.aspect(name,"handoff",accepted_times(source),restart=runs/previous/"committed.bin")
    if not (folder/"complete").exists():
        stream = incoming(o,folder,previous)
        compare_interval(o,folder,source,stream)
    if not (folder/"phase.npz").is_file():
        expand(root,name)
        store_phase(folder,o)
    if label!="ramp":
        hold_audit(folder)
    if (source/"events.csv").exists():
        # Replay the next two pairs from the serialized permission.
        expand(root,name)
        replay_native(o,name)
        for control in runs.glob(name+"-permission*"):
            compact(root,control.name)
        if search:
            # On the unsplit requests ASPECT does not see the FE event time.
            free = f"free-{label}{tag}"
            if not (runs/free/"complete").is_file():
                independent_search(o,label,index,label,stream=incoming(o,folder,previous))
            expand(root,free)
            overlap(label,index,label)
            compact(root,free)
    compact(root,name)
    return name


def cross_corner(o):
    """Continue the last ramp block across the stop. Reject a longer hold and retry."""
    old,stop,pilot = (runs/name for name in ("ramp44","ramp45","coarse01"))
    before = np.loadtxt(stop/"accepted.txt",dtype=wide,ndmin=2)
    after = np.loadtxt(pilot/"accepted.txt",dtype=wide,ndmin=2)
    assert float(before[-1,2])==corner and float(after[0,1])>corner
    clock = [float(t) for t in after[:2,2]]
    expand(root,stop.name)
    identities = []
    for name,times,restart,veto in (
            ("across",[float(t) for t in before[:,2]]+clock,old,0.),
            ("rollback",clock,stop,float(after[2,2]))):
        path = runs/name
        if not path.exists():
            cases.aspect(name,"handoff",times,veto=veto,restart=restart/"committed.bin")
        count = confirm_restart(restart/f"pair{len((restart/'accepted.txt').read_text().splitlines())}.bin",
                                path/"start.bin")
        if veto:
            count += confirm_restart(path/"start.bin",path/"after.bin")
            discarded = native_read(path/"rejected.bin",o)
            assert discarded.end.s.time==veto
        controls = [] if veto else [stop/f"pair{i+1}.bin" for i in range(len(before))]
        controls.extend(pilot/f"pair{i+1}.bin" for i in range(2))
        for i,other in enumerate(controls,1):
            count += confirm_restart(other,path/f"pair{i}.bin")
        ledger = np.loadtxt(path/"accepted.txt",dtype=wide,ndmin=2)
        assert np.array_equal(ledger[-2:,8:],after[:2,8:])
        assert np.all(ledger[-2:,[8,11,14]]==0)
        if not veto:
            assert np.array_equal(ledger[:-2,8:],before[:,8:])
        row = dict(costs(path),equal=count,veto=veto)
        print(row,flush=True)
        write(path/"split.csv",[row])
        identities.append(row)
        compact(root,name)
    compact(root,stop.name)
    write(runs/"corner.csv",identities)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("label")
    p.add_argument("first",type=int,nargs="?")
    p.add_argument("last",type=int,nargs="?")
    p.add_argument("--previous")
    p.add_argument("--search",action="store_true",help="Also localize hold formations on unsplit requests.")
    a = p.parse_args()
    o = ActivationPlane()
    if a.label=="corner":
        cross_corner(o)
    else:
        previous = a.previous or f"{a.label}{a.first-1:02}"
        for i in range(a.first,a.last+1):
            previous = matched(o,a.label,i,previous,a.label=="ramp" or a.search)
