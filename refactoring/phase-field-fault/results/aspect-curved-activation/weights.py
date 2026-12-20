"""Locate the largest fractional line-weight differences and measure their absolute errors."""
import numpy as np
from precise_rays import Chart, ray_grid
from windows import root, Plane
from check_entry import table


def locate():
    chart = Chart()
    q = ray_grid(chart)
    raw = np.fromfile(root/"observe/samples.bin").reshape(-1,8)
    legacy = Plane()
    for case,line in (("native",raw[:,7]/raw[:,6]),("legacy",legacy.rays.line)):
        diff = abs(line/q.line-1)
        for group,test in (("all",np.ones(len(line),bool)),("entry",(q.k>=1056)&(q.k<=1315))):
            i = np.argmax(test*diff)
            key = int(q.k[i])
            sample = list(chart.samples(key))[i-q.first[key]]
            assert sample[0]==raw[i,0] and sample[1]==raw[i,1]
            ref = sample[10]
            yield dict(case=case,group=group,key=key,span=sample[1],cell=sample[0],line=float(ref),
                       relative=float(abs(float(line[i])/ref-1)),corrected=float(abs(float(q.line[i])/ref-1)),
                       absolute=float(abs(float(line[i])-ref)),largest_absolute=max((test*abs(line-q.line))))


if __name__=="__main__":
    table(root/"weights.csv",list(locate()))
