"""Use original stage observations on both sides of each transition."""
import numpy as np

from trajectories import track, series, tips
from envelopes import box


def witnesses(source):
    labels = series(source)
    envelope = box(labels[2:])
    for label in labels:
        path = track(label)
        for k in (0,2):
            release = tips[k+1]
            stop = tips[k]
            for side,left,right,moving in [
                    ("before",envelope["release_start"]-12.e-12,envelope["release_start"]-3.e-12,(1,0)),
                    ("between",envelope["release_end"]+3.e-12,envelope["stop_start"]-3.e-12,(1,1)),
                    ("after",envelope["stop_end"]+3.e-12,envelope["stop_end"]+12.e-12,(0,1))]:
                i = np.flatnonzero((path.t>left)&(path.t<right))
                if not len(i):
                    continue
                assert np.all(path.moving[i,k:k+2]==moving)
                for j,step in zip((stop,release),moving):
                    inc = np.array([path.rows[x][f"inc{j}"] for x in i])
                    margin = np.array([path.rows[x][f"r{j}"] for x in i])
                    assert min(inc)>0 if step else min(margin)>2.4e-12
                    yield dict(run=label,case=side,row=j,move=step,count=len(i),
                               first=path.t[i[0]],last=path.t[i[-1]],min_inc=min(inc),max_inc=max(inc),
                               minimum=min(margin),maximum=max(margin))
