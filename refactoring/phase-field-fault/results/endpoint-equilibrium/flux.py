"""Boundary exchange in the second elastic step. Resolve strips narrower than a Gauss offset."""
from pathlib import Path
import sys
import numpy as np
from numpy.polynomial.legendre import leggauss, legvander

from publication import width, dx, dy, nodes, dt, save


def exchange(leg, order):
    x,y,w,u,v = leg[:,:5].T
    ix,iy = (x/dx).astype(int),(y/dy).astype(int)
    permutation = np.lexsort((np.round(y/dy-iy,10),np.round(x/dx-ix,10),iy,ix))
    def grid(a):
        return a[permutation].reshape(2,256,8,8)
    inverse = np.linalg.inv(legvander(nodes,7))
    def basis(x):
        return legvander(x,7)@inverse
    q,weights = leggauss(order)
    weights /= 2
    mapped = basis(q)
    distances = []
    total = np.zeros(3)
    # For each y integrate the material initially within |u|dt of
    # the downstream wall. All exterior fields in the fixture vanish.
    gauss,gauss_weights = leggauss(4)
    for side,index in ((-1,0),(1,1)):
        speed = (basis(side)@grid(u)[index])[:,0,:]@mapped.T
        strip = dt*np.maximum(0.,side*speed)
        distances.append(strip.max())
        xi = side*(1-strip[:,:,None]*(gauss+1)/dx)
        moments = ((basis(xi)*gauss_weights[None,None,:,None]).sum(axis=2)/2)
        for j,col in enumerate((10,12,6)):
            values = grid(leg[:,col])[index]@mapped.T
            mean = np.einsum("ijk,ikj->ij",moments,values)
            total[j] -= dy/width*np.sum((mean*strip)@weights)
    return dict(order=order,slip=total[0],signed=total[1],phase=total[2],
                strip=max(distances),offset=dx*(1+nodes[0])/2,
                normal=max(abs(v)),spread=np.ptp(grid(u),axis=(0,2)).max())


if __name__=="__main__":
    root,out = map(Path,sys.argv[1:3])
    legs = np.loadtxt(root/"original/twin/legs.txt").reshape(4,-1,20)
    save(out,"exchange",[dict(leg=name,**exchange(leg,n))
                         for name,leg in zip(("incoming","outgoing"),legs[2:]) for n in (8,16,32,64,128)])
