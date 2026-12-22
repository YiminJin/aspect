"""Trace both late formation searches and cross-check unequal proposal times."""
import argparse
from pathlib import Path
import resource
from time import perf_counter

from hold_fe import ActivationPlane, data, read, root, write
from localization import independent, replay
from verify20 import archived_trial


def check(location,output):
    o = ActivationPlane()
    proposals,matched = [],[]
    for n in ("41","43"):
        native = location/"native"/("free-ramp"+n)
        event, = read(native/"events.csv")
        fixed, = read(data/"blocks/coarse"/n/"events.csv")
        assert event["keys"]==fixed["keys"] and event["ties"]==fixed["ties"]
        assert event["step"]==fixed["step"] and float(event["proposal"])==float(fixed["proposal"])
        step = int(event["step"])
        parent = f"pair{step-1}"
        reference = data/"states/coarse"/n
        origin,grant = archived_trial(o,reference,parent,False)
        observed,other = archived_trial(o,native,parent,True)
        assert not len(grant) and not len(other)
        rows = list(independent(o,reference,origin,native,event,step))
        proposals.extend(dict(block=n,**r) for r in rows)
        unequal = [r for r in read(native/"clocks.csv") if float(r["deviation"])!=0]
        print(n,len(rows),"proposal comparisons,",len(unequal),"unequal stage times",flush=True)
        if unequal:
            assert int(unequal[0]["step"])==step
            suffix = list(replay(o,origin,observed,native,native,step))
            for r in suffix:
                assert not any(int(r[k]) for k in ("support","signed_reversals","move","net",
                                                    "actual_held_signs","rebuilt_held_signs"))
            matched.extend(dict(block=n,**r) for r in suffix)
            print(n,len(suffix),"matched stages. Largest gaps (m/s, Pa)",
                  max(r["speed"] for r in suffix),max(r["force"] for r in suffix),flush=True)
    output.mkdir(exist_ok=True,parents=True)
    write(output/"proposals.csv",proposals)
    if matched:
        write(output/"matched_suffix.csv",matched)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data",type=Path,nargs="?",default=root/"reduced")
    parser.add_argument("output",type=Path,nargs="?",default=root/"search")
    args = parser.parse_args()
    start = perf_counter()
    check(args.data,args.output)
    stats = resource.getrusage(resource.RUSAGE_SELF)
    print("elapsed",perf_counter()-start,"cpu",stats.ru_utime+stats.ru_stime,"KiB",stats.ru_maxrss)
