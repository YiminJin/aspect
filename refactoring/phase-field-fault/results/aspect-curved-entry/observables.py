"""ASPECT histories at the preselected foot and on the common loaded interval."""
import numpy as np
from check_entry import root, Plane, table, read, ledger, peak
from entry_limits import native

main = root/"rising/stage"
o = Plane(samples=main/"geometry0.txt")
window = read(main/"step0086.bin",o).end
short = read(main/"step0100.bin",o).end
assert window.s.time==5.5e-6 and short.s.time==5.71875e-6
foot = window.keys[-1]
assert np.array_equal(window.keys,short.keys) and foot==1217
initial = ledger(main)[100]
records = []
for name,last in native.items():
    path = root/name/"stage"
    log = ledger(path)
    assert max(log)==last
    for j in sorted(log):
        if j<=100:
            continue
        pair = read(path/f"step{j:04}.bin",o)
        end = pair.end
        s = end.s
        born = (s.theta>0)&(short.s.theta==0)
        assert np.array_equal(s.birth[short.keys],short.s.birth[short.keys])
        records.append(dict(run=name,step=j,time=s.time,key=foot,x=o.rays.foot[foot],
                            grant=len(pair.pending),live=len(end.keys),points=np.sum(np.diff(o.first)[end.keys]),width=np.sum(o.ds[born]),
                            slip=s.slip[foot]-window.s.slip[foot],increment=s.slip[foot]-short.s.slip[foot],
                            volume=o.ds@(s.slip-short.s.slip),force=s.f[foot],age=s.theta[foot],
                            speed=s.V[foot],travel=s.travel[foot]-short.s.travel[foot],
                            new_slip=peak(s.slip[born]),external=log[j][0]-initial[0],
                            friction=log[j][1]-initial[1],radiation=log[j][2]-initial[2],
                            storage=sum(log[j][3:]-initial[3:])))
table(root/"observables.csv",records)
