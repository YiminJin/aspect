"""Observe a native hold after independently localized births. Never align birth times."""
from time import perf_counter

import numpy as np

from native_hold import (ActivationPlane, cases, compact, costs, hold_audit, incoming, peak,
                         read, root, runs, store_phase, wide, write)
from common import as_trial, checks, compare, native_read, recover, restore, save
from comparison import Frame, differences
from matched_stages import audit_stage


def observe():
    source = root/"coarse/16"
    previous = "free-coarse15"
    folder = runs/"coarse16"
    assert (runs/previous/"complete").is_file()
    assert not (source/"events.csv").exists()
    times = np.loadtxt(source/"targets.txt",ndmin=1)
    if not folder.exists():
        cases.aspect(folder.name,"handoff",list(times),restart=runs/previous/"committed.bin",free=True)

    o = ActivationPlane()
    start = perf_counter()
    stream = incoming(o,folder,previous)
    save(folder/"start",stream.pair,stream.pending)
    clock = np.loadtxt(folder/"accepted.txt",dtype=wide,ndmin=2)
    assert np.array_equal(times,clock[:,2])
    before = np.loadtxt(folder/"opening.txt",dtype=wide)
    last = restore(source/"start.npz",o)[0][1]
    rows = []
    for step,ledger in enumerate(clock,1):
        native = native_read(folder/f"pair{step}.bin",o)
        pair = as_trial(native)
        other,grant = restore(source/f"pair{step}.npz",o)
        assert not len(grant) and not len(native.pending)

        def inspect(k,r,s,f,C,old,totals,held):
            audit_stage(o,folder.name,step,k,native,old,s,f,C,r,ledger,before)
            r["accumulated"] = peak(totals-ledger[17:20]) if k else 0.
            assert r["accumulated"]<1.e-9
            # Clocks of these observations agree, clocks of formation differ.
            base = other[0] if k else last
            left = Frame(s,old,pair[k+2],f,k)
            right = Frame(other[k],base,other[k+2],recover(o,other[k]),k)
            row = differences(o,left,right,(old,base),stream.seed)
            row.update(compare(o,s,other[k],f,right.fields),step=step)
            assert row["origins"]==row["clock"]>0
            rows.append(row)
        stream.accept(pair,native.pending,step,inspect)
        last,before = other[1],ledger[17:20]
    stream.store(folder)
    write(folder/"common_stages.csv.gz",rows)
    hold_audit(folder)
    cost = costs(folder)
    cost.update(audit=perf_counter()-start)
    write(folder/"cost.csv",[cost])
    print("Native observations after separate grant",cost,flush=True)
    for row in rows:
        checks(row)
        assert all(row[k]==0 for k in ("move","net","mask_difference","signed_reversals",
                                        "actual_held_signs","rebuilt_held_signs"))
        assert max(row[k] for k in ("actual","rebuilt","left_sub","right_sub"))<.5
    (folder/"complete").touch()
    store_phase(folder,o)
    compact(root,folder.name)


if __name__=="__main__":
    observe()
