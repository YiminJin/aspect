"""Check accidental agreement of a whole step and its halves near a movement change."""
from shutil import copyfile
import sys

import numpy as np

from adaptive_ramp import ActivationPlane, Integrator, base, here, mismatch, restored, write
from audit_archive import certified
from fe_stream import established, read, root
from local_defects import resolve

folder = here/"data/replay"


def prepare():
    # Postprocessing only. No part of this selection feeds a loading path.
    defects = [r for p in sorted((root/"defect/iAll").glob("differences*.csv.gz")) for r in read(p)]
    worst = max(defects, key=lambda r:float(r["spread"]))
    k = int(worst["knot"])
    source = base/"iAll"
    r = read(source/f"trials{k:03}.csv.gz")[int(worst["index"])-1]
    copyfile(source/f"state{k:03}_{r['parent']}.npz", folder/"alias.npz")
    write(folder/"alias.csv", [dict(knot=k, **r)])


def check(levels):
    request, = read(folder/"alias.csv")
    plane = ActivationPlane()
    study = Integrator(plane)
    start = study.initial(restored(folder/"alias.npz", plane))
    end = float(request["end"])
    assert start.time == float(request["start"])
    whole = study.solve(start, end, "whole")
    left = study.solve(start, (start.time+end)/2, "left")
    right = study.solve(left, end, "right")
    error = mismatch(whole.x, right.x)
    assert error["mixed"] < .01 and whole.changed
    times = np.array([left.pair[0].time, left.time, right.pair[0].time, end])
    print("Whole versus halves", error["mixed"], times, flush=True)
    kept = np.array(study.signals[2:6])
    costs, rows, flags = [], [], []
    for n in levels:
        for shift in (0., .31):
            first = len(study.trials)
            # The additional high-density checks stop at the first disputed g.
            clocks = times[:1] if n > 256 else times
            x = resolve(study, start, clocks, n, shift, end)
            for i, (v, w) in enumerate(zip(kept, x)):
                delta = mismatch(v, w)
                j = delta["mixed_key"]-established[0]
                rows.append(dict(pieces=n, shift=shift, index=i, time=times[i], candidate=v[-1, j],
                                 value=w[-1, j], **delta))
            previous, t = start.moving, start.time
            for j in range(first, len(study.trials)):
                if study.trials[j]["kind"] != "local_reference":
                    continue
                for m in (2*j, 2*j+1):
                    mask = study.masks[m][0]
                    instant = study.receipts[m]["time"]
                    for row in np.flatnonzero(np.unpackbits(mask ^ previous)):
                        flags.append(dict(pieces=n, shift=shift, start=t, time=instant, row=row,
                                          moving=np.unpackbits(mask)[row]))
                    previous, t = mask, instant
            costs.append(dict(pieces=n, shift=shift, **study.meter.cost()))
            print(n, shift, rows[-len(x)]["mixed"], rows[-1]["mixed"], costs[-1]["elapsed"], flush=True)
    if levels[-1] == 16:
        assert max(r["mixed"] for r in rows) > .9
        return
    destination = root/("alias" if levels[0] == 4 else "extra"+str(levels[0]))
    destination.mkdir(exist_ok=True)
    study.store(destination, "001")
    write(destination/"samples.csv", rows)
    write(destination/"changes.csv", flags)
    write(destination/"cost.csv", costs)
    write(destination/"audit.csv", [certified("alias", destination/"stages001.csv.gz")])


if __name__ == "__main__":
    if "--prepare" in sys.argv:
        prepare()
    if "--extra" in sys.argv:
        check([int(sys.argv[-1])])
    else:
        check([4, 16] if "--short" in sys.argv else [4, 16, 32, 64, 128])
