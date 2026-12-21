"""Do not prescribe the insertion time. Compare the resulting proposal to the fixed replay."""
import argparse

import numpy as np

from common import (ActivationPlane, as_trial, native_read, root, read, write, wide, peak, same, save,
                    gate, check_pair, recover)
from cases import aspect
from native import runs
from native_audit import audit_stage, costs, incoming, permission, confirm_restart


def run(o,label,index,tag):
    source = root/label/f"{index:02}"
    matched = runs/f"{label}{index:02}"
    name = f"free-{tag}{index:02}"
    folder = runs/name
    if not folder.exists():
        targets = np.loadtxt(source/"targets.txt",ndmin=1)
        aspect(name,"handoff",list(targets),restart=matched/"restart.bin",free=True)
    confirm_restart(matched/"start.bin",folder/"start.bin")
    stream = incoming(o,label,index)
    save(folder/"start",stream.pair,stream.pending)
    steps = np.loadtxt(folder/"accepted.txt",dtype=wide,ndmin=2)
    fixed = np.loadtxt(matched/"accepted.txt",dtype=wide,ndmin=2)
    opening = np.loadtxt(folder/"opening.txt",dtype=wide)
    assert np.array_equal(opening,stream.totals)
    assert len(steps)==len(fixed)
    stops = read(source/"events.csv")
    comparisons,events = [],[]
    for j,ledger in enumerate(steps,1):
        pair = native_read(folder/f"pair{j}.bin",o)
        parent = stream.pair[1]
        event = permission(o,folder,parent,pair,ledger)
        if event:
            reference = stops[len(events)]
            event["delta_low"] = event["low"]-float(reference["low"])
            event["delta_high"] = event["high"]-float(reference["high"])
            event["proposal_gap"] = event["proposal"]-float(reference["proposal"])
            assert event["keys"]==reference["keys"] and event["ties"]==reference["ties"]
            assert j==int(reference["step"])
            vetoed = as_trial(native_read(folder/f"rejected{j-1}.bin",o))
            audit = list(check_pair(o,parent,vetoed,recover(o,parent),restricted=True))
            assert gate(o,parent.theta>0,vetoed[3])[0]<0 and audit[1][0]["minimum"]<0
            event["veto"] = audit[1][0]["minimum"]
            events.append(event)
        before = steps[j-2,17:20] if j>1 else opening

        def inspect(k,r,s,f,C,old,totals,held):
            audit_stage(o,name,j,k,pair,old,s,f,C,r,ledger,before)
            r["accumulated"] = peak(totals-ledger[17:20]) if k else 0.
            assert r["accumulated"]<1.e-9
        stream.accept(as_trial(pair),pair.pending,j,inspect)
        for k in (0,1):
            difference = float(ledger[1+k])-float(fixed[j-1,1+k])
            comparisons.append(dict(step=j,stage=k,time=float(ledger[1+k]),
                                    recorded=float(fixed[j-1,1+k]),deviation=difference))
    assert len(events)==len(stops)
    stream.store(folder)
    write(folder/"events.csv",events)
    write(folder/"clocks.csv",comparisons)
    write(folder/"cost.csv",[costs(folder)])
    deviations = [abs(r["deviation"]) for r in comparisons]
    print(name,"unequal stages",np.count_nonzero(deviations),"max |s|",max(deviations),
          "low delta s",[e["delta_low"] for e in events],flush=True)
    assert max(deviations)<1.e-12
    if not any(deviations):
        same(stream.pair,as_trial(native_read(matched/f"pair{len(steps)}.bin",o)))
        assert np.array_equal(steps[:,8:],fixed[:,8:])
    (folder/"complete").touch()


def overlap(label,index,tag):
    """Compare the common serialized prefix up to the first unequal proposal, if any."""
    recorded = runs/f"{label}{index:02}"
    free = runs/f"free-{tag}{index:02}"
    clocks = read(free/"clocks.csv")
    assert (free/"complete").is_file() and len(clocks)%2==0
    prefix = next((int(r["step"])-1 for r in clocks if float(r["deviation"])!=0),len(clocks)//2)
    if prefix<len(clocks)//2:
        print("Independent proposals differ after pair",prefix)
    rows = []
    for j in range(prefix+1):
        name = f"pair{j}.bin" if j else "start.bin"
        count = confirm_restart(recorded/name,free/name)
        rows.append(dict(step=j,name=name,equal=count))
    write(free/"overlap.csv",rows)
    print(label,index,"identical serialized prefix values",sum(r["equal"] for r in rows))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("label",choices=("coarse","fine"))
    parser.add_argument("index",type=int)
    parser.add_argument("--tag",help="Name a separate localization interval on the same native history.")
    parser.add_argument("--overlap",action="store_true")
    args = parser.parse_args()
    tag = args.tag or args.label
    assert tag.replace("-","").isalnum()
    if args.overlap:
        overlap(args.label,args.index,tag)
    else:
        run(ActivationPlane(),args.label,args.index,tag)
