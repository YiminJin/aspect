"""Signed Q2 gauges in metres. Positive-quadrant coordinates are physical."""
from types import SimpleNamespace
import numpy as np

from archives import ell, loading
from wall import displacement

G = loading.G
spacings = (0.5, 1., 1.5, 4.)
sites = {"axis":(0.,0.), "M":(2.,2.5), "W":(1.5,1.5), "window":(1.45,1.55)}
thresholds = np.array([9558.08136,12194.42729])*1.e-9


def point(n, size, x):
    coordinate = x/size
    assert 0 <= coordinate <= n+1.e-12
    i = min(int(coordinate), n-1)
    t = coordinate-i
    row = np.zeros(2*n+1)
    row[2*i:2*i+3] = [(1-t)*(1-2*t), 4*t*(1-t), t*(2*t-1)]
    return row


def strike(o, name):
    """Exact cell moments of the three nodal functions, clipped at both ends."""
    a,b = np.array(sites[name])*ell
    size = o.x.h
    if a == b:
        return point(o.nx,size,a)

    def primitive(t):
        return np.array([t-1.5*t**2+2*t**3/3, 2*t**2-4*t**3/3, 2*t**3/3-.5*t**2])

    row = np.zeros(2*o.nx+1)
    for i in range(o.nx):
        left,right = max(0.,a/size-i),min(1.,b/size-i)
        if right > left:
            row[2*i:2*i+3] += (primitive(right)-primitive(left))*size/(b-a)
    assert abs(row.sum()-1.) < 1.e-14
    return row


class Gauges:
    def __init__(self, o, names=tuple(sites), heights=spacings):
        self.o = o
        self.x = np.stack([strike(o,name) for name in names])
        self.h = np.array(heights)*ell
        self.y = np.stack([point(o.ny,o.y.h,h) for h in self.h])

    def jumps(self, u, shear, translation=0.):
        """A constant translation is even. The mixed correction and affine shear are odd."""
        assert u.size == self.o.nu+self.o.nx*self.o.ny
        along,_ = displacement(self.o, SimpleNamespace(u=u))
        upper = self.y@along@self.x.T+self.h[:,None]*(shear/G)
        return (translation+upper)-(translation-upper)

    def signal(self, u, shear):
        return self.jumps(u,shear)-2*self.h[:,None]*(shear/G)


def crossings(t, signal, levels):
    """Classify the entire hold. Count each increasing crossing at its right endpoint."""
    rows = []
    for threshold in levels:
        a,b = signal[:-1],signal[1:]
        up, = np.where((a < threshold) & (threshold <= b))
        down = np.count_nonzero((b < threshold) & (threshold <= a))
        flat = np.count_nonzero((a == threshold) & (b == threshold))
        status = "unique" if len(up) == 1 and not down+flat else "ambiguous"
        row = dict(target_nm=threshold*1.e9, up=len(up), down=down, flat=flat,
                   status=status if len(up) else "absent")
        if len(up):
            i = up[0]
            alpha = (threshold-a[i])/(b[i]-a[i])
            slope = (b[i]-a[i])/(t[i+1]-t[i])
            row.update(index=i,left=t[i],right=t[i+1],alpha=alpha,
                       time=t[i]+alpha*(t[i+1]-t[i]),slope_m_s=slope)
            assert 0 < alpha <= 1 and slope > 0
        rows.append(row)
    return rows


def blend(x, row):
    i,f = row["index"],row["alpha"]
    return x[i]+f*(x[i+1]-x[i])


def increment(x, rows):
    a,b = rows
    assert a["time"] < b["time"]
    return blend(x,b)-blend(x,a)
