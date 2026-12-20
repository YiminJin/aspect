"""All observed mobility changes, including the earlier release before permission."""
from trajectories import track, arrivals, series, write
from comparisons import original
from stages import ActivationPlane, tips
import numpy as np

precursor = (2746,2755,5020,5029)


def scan(o,name):
    a = track(name)
    previous = None
    times = []
    for i,t in enumerate(a.t):
        d,increment,r = original(name,i)
        moving = increment>0
        if i:
            for j in np.flatnonzero(moving!=previous):
                times.append(j)
                yield dict(run=name,time=t,start=a.t[i-1],stage=i%2,step=i//2+1,
                           row=j,d=d[j],increment=increment[j],move=int(moving[j]),
                           before=old[j]/o.mass[j],after=r[j]/o.mass[j],count=a.rows[i]["count"])
        previous,old = moving,r
    expected = list(tips)
    if a.first:
        expected += [*precursor,3689,4086]
    assert sorted(times)==sorted(expected),(name,times)


if __name__=="__main__":
    plane = ActivationPlane()
    runs = [*arrivals,*series("r8"),*series("pending"),"pending_e64-4","pending_w64","s64-4",
            "r8_w64","r8_v64-4","r8_u64","r8_early"]
    write("precursor_changes",(r for name in runs for r in scan(plane,name)))
