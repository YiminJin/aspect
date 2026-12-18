"""Compare fixed feet with a moving observation .25 ℓ behind the finite trace."""
from pathlib import Path
import sys

from archive import History, archived, jobs, save
from chart import ell
from sections19 import panels,axial
from slices import marker,traces
from drive import times


def follow(h):
    o = h.o
    for side in (1,-1):
        segments = list(panels(o,side))
        for us in times:
            i,f,s = h.sample("t"+str(us))
            front = axial(o,s.d,side,segments)["s020"]
            xi = side*(front-.25)*ell
            for j in traces(o,xi):
                row = marker(o,s,h.prepared,xi,j)
                yield dict(name=h.name,side=side,us=us,s020=front,xi=xi/ell,**row)


if __name__=="__main__":
    root = Path(sys.argv[1])
    for name in sys.argv[2:] or archived+list(jobs.values()):
        if "_f_" not in name:
            save(root/"data"/("track-"+name+".csv"),list(follow(History(root,name))))
