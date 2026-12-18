"""Compare fixed feet with a moving observation .25 ℓ behind the finite trace."""
from pathlib import Path
import sys
import numpy as np

from archive import History, archived, jobs, save
from chart import ell
from sections19 import panels,axial
from slices import marker,traces,section_set
from drive import times,Points


def follow(h):
    o = h.o
    for side in (1,-1):
        segments = list(panels(o,side))
        points,z,w = section_set(o,side,16,False)
        for us in times:
            i,f,s = h.sample("t"+str(us))
            front = axial(o,s.d,side,segments)["s020"]
            xi = side*(front-.25)*ell
            label = np.argmin(abs(o.x.x-xi))
            mask = points.label==label
            assert mask.any()
            native = Points(o,points.label[mask],z[mask])
            previous,mid = h.read(i-1)[1],h.read(i)[0]
            a,b,c = [native.evaluate(state)["A"] for state in (previous,mid,s)]
            station = marker(o,s,h.prepared,o.x.x[label],o.x.cell[label])
            def centroid(field):
                weight = w[mask]*field
                return 1000*(weight@z[mask])/weight.sum()
            D = centroid(native.phase(s.d-h.prepared))
            assert abs(D-station["normal"])<1.e-8
            for j in traces(o,xi):
                row = marker(o,s,h.prepared,xi,j)
                yield dict(name=h.name,side=side,us=us,s020=front,xi=xi/ell,**row,
                           station=o.x.x[label]/ell,station_width=station["width"],D_mm=D,
                           A_mm=centroid(abs(c)),motion_mm=centroid(abs(c-b)+abs(b-a)))


if __name__=="__main__":
    root = Path(sys.argv[1])
    for name in sys.argv[2:] or archived+list(jobs.values()):
        if "_f_" not in name:
            save(root/"data"/("track-"+name+".csv"),list(follow(History(root,name))))
