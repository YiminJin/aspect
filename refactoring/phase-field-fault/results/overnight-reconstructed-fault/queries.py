"""Freeze experiments before the C++ evaluation. All coordinates are in m."""
from pathlib import Path
import sys

import numpy as np


def rule(panels, order, start=0., length=1.):
    x, w = np.polynomial.legendre.leggauss(order)
    return (start+length*(np.arange(panels)[:,None]+(1+x)/2)/panels).ravel(), np.tile(w*length/(2*panels), panels)


grids = (16,32,64,128)
directions = ((0,0.),(0,.37),(23,0.),(23,.37),(45,0.),(45,.37),(67,0.),(67,.37))
labels = rule(4,8)[0]
front = .371
fronts = np.linspace(.32,.56,49)
fixed = np.arange(.32,.521,.001)
steps = (.0005,.00025)
positions = (.25,.42,.48,.58,.79)
panel_counts = (4,8,16,32,64)
samples = np.r_[labels,.5,.4201]
orders = (2,4,8,16)


def schedule():
    for angle, shift in directions:
        def series(points, head=front, amplitude=1., perturb=0., order=8):
            for s in points:
                yield angle, shift, head, amplitude, s, perturb, order
        for panels in panel_counts:
            yield from series(rule(panels,4)[0])
        for order in orders:
            yield from series(samples,order=order)
        yield from series(fixed)
        yield from series([-.0001,.0001,.9999,1.0001])
        for head in fronts:
            yield from series([.5],head)
        for head in fronts[::12]:
            yield from series(labels,head)
        for amplitude in (0.,-1.,2.):
            yield from series(samples,amplitude=amplitude)
        for amplitude in (0.,1.,2.):
            for epsilon in (0.,*steps,*(-x for x in steps)):
                yield from series(positions,amplitude=amplitude,perturb=epsilon)


if __name__ == "__main__":
    queries = list(dict.fromkeys(schedule()))
    for n in grids:
        np.savetxt(Path(sys.argv[1])/f"queries-{n}",queries,"%.17g")
    print(len(queries),"queries per grid")
