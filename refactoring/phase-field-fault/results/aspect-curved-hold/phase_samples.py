"""Retain the true DG phase histories behind the connected-curve measurements."""
import numpy as np

from front import ell, entrance, outside, arclength, basis


def store_phase(folder,o=None):
    from hold_fe import read
    observations = read(folder/"stages.csv.gz")
    assert (folder/"complete").exists()
    with np.load(folder/"end.npz") as end:
        active = np.flatnonzero(end["ed"])
        shape = end["ed"].shape
        values = np.empty((len(observations),len(active)),dtype=end["ed"].dtype)
    with np.load(folder/"start.npz") as start:
        previous = start["ed"]
    assert len(observations)%2==0
    for i in range(len(observations)//2):
        if o is None:
            with np.load(folder/f"pair{i+1}.npz") as a:
                states = [(a[stage+"time"],a[stage+"d"]) for stage in ("m","e")]
        else:
            from common import native_read
            pair = native_read(folder/f"pair{i+1}.bin",o)
            states = [(q.s.time,q.s.d) for q in (pair.mid,pair.end)]
        for j,(time,d) in enumerate(states,2*i):
            assert time==float(observations[j]["time"]) and np.all(d>=previous)
            values[j] = d[active]
            assert np.count_nonzero(d)==np.count_nonzero(values[j])
            previous = d
    with np.load(folder/"end.npz") as end:
        assert np.array_equal(previous,end["ed"])
    if values.dtype==np.longdouble:
        values.view(np.uint8).reshape(-1,16)[:,10:] = 0
    np.savez_compressed(folder/"phase",rows=active,shape=shape,phase=values)


def phases(folder):
    with np.load(folder/"phase.npz") as f:
        ix,values = f["rows"],f["phase"]
        field = np.zeros(f["shape"],values.dtype)
    for row in values:
        field[ix] = row
        yield field.copy()


def nominal_grid():
    from hold_fe import data, read
    points = read(data.parent.parent/"aspect-curved-replay/data/sections.csv")
    return tuple(np.array([float(p[name]) for p in points]) for name in ("x_m","ds_m"))


class Stations:
    """Strike positions in metres, true line weights and both traces on the flat part."""
    def __init__(self,nx,x,ds):
        ny = nx*2//3
        self.nx = nx
        self.x,self.ds = np.asarray(x,float),np.asarray(ds,float)
        self.s = np.sign(self.x)*arclength(abs(self.x))
        assert np.all(np.diff(self.s)>0) and np.all(ds>0)
        assert abs(np.sum(self.ds)-2*arclength(.375))<1.e-12
        assert abs(self.s[0]+self.s[-1])<1.e-14
        t = np.clip((abs(self.x)-entrance)/(outside-entrance),0.,1.)
        y = np.sign(x)*16*.08*(outside-entrance)*t**3*(1/3-t/2+t**2/5)
        h = .75/nx
        ix = np.floor(self.x/h).astype(int)
        u = self.x/h-ix
        assert 0<min(u) and max(u)<1
        self.traces = []
        for side in (-1,1):
            iy = np.where((y<0)|((y==0)&(side<0)),-1,0)
            v = y/h-iy
            assert min(v)>=0 and max(v)<=1
            cell = nx*(iy+ny//2)+ix+nx//2
            indices = 9*cell[:,None]+np.arange(9)
            weights = np.array([a*b for b in basis(v) for a in basis(u)]).T
            assert np.max(abs(weights.sum(axis=1)-1))<1.e-15
            self.traces.append((indices,weights))
        self.sides = {side:np.flatnonzero(self.x*side>0)[::side] for side in (-1,1)}

    def phase(self,d):
        return np.minimum.reduce([np.sum(d[i]*w,axis=1) for i,w in self.traces])

    def locate(self,side,q):
        out = self.sides[side]
        j = np.searchsorted(abs(self.x[out]),q*ell)
        inner,outer = out[j-1],out[j]
        w = (side*q*ell-self.x[inner])/(self.x[outer]-self.x[inner])
        assert 0<w<=1
        return inner,outer,w
