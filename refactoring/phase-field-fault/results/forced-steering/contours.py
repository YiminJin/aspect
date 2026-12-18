"""Fixed x widths with separate DG traces and enclosures of the two extrema."""
import numpy as np
from steering import archive
from chart import ell
from sections19 import restriction
from windows19 import cartesian_profile

locations = (1.75,2.,2.25,2.40,2.50)


class Vertical:
    def __init__(self,o,x):
        self.traces = o.chart.alpha==0 and min(abs(o.x.edges-x))<1.e-14
        data = list(cartesian_profile(o,x,256))
        self.y,self.i,self.j,self.a,self.b = map(np.array,zip(*data))

    def intervals(self,d):
        blocks = np.asarray(d,float)[self.i,self.j]
        phase = np.einsum("iaj,iab,ibj->ij",self.a,blocks,self.b)
        if self.traces:
            pairs = [("both",self.y[::2],np.minimum(phase[::2],phase[1::2])),
                     ("left",self.y[::2],phase[::2]),("right",self.y[1::2],phase[1::2])]
        else:
            pairs = [("both",self.y,phase)]
        for trace,y,field in pairs:
            for stride in (4,1):
                line = y[:,::stride].ravel()*1000
                f = field[:,::stride].ravel()
                inside = f>=.020
                assert not inside[0] and not inside[-1]
                k = np.flatnonzero(inside[1:]!=inside[:-1])
                edges = line[k]+(.020-f[k])*(line[k+1]-line[k])/(f[k+1]-f[k])
                low,high = edges if len(edges)==2 else (np.nan,np.nan)
                yield dict(trace=trace,n=256//stride,intervals=len(edges)//2,
                           low=low,high=high,center=(low+high)/2,width=high-low,
                           edges="|".join(f"{y:.10g}" for y in edges))

    def measure(self,d):
        rows = list(self.intervals(d))
        nominal = rows[1]
        supported = all(r["intervals"]==1 for r in rows)
        error = max(abs(r["center"]-nominal["center"]) for r in rows) if supported else np.nan
        return dict(center=nominal["center"],width=nominal["width"],error=error,
                    supported=int(supported)),rows


def extremum(o,d,side,tolerance=.001,band=.005):
    """Bound x on subcells by monotonicity in xi and affine dependence on y.

    Retain all possible y values within 'band' mm of the furthest point.
    Negative side is reflected only in the search ordering.
    """
    cells = np.asarray(d,float).reshape(o.shape)
    i,j = np.where(cells.max(axis=(2,3))>=.020)
    keep = side*(o.x.edges[j]+o.x.h/2)>0
    i,j = i[keep],j[keep]
    lower,upper = o.y.edges[i],o.y.edges[i+1]
    left,right = o.x.edges[j],o.x.edges[j+1]
    if side<0:
        left,right = right,left
    D = cells[i,j,:,::side]
    a,b = restriction(0.,.5),restriction(.5,1.)
    best = -np.inf
    for _ in range(24):
        p = o.chart.at(right,lower)
        q = o.chart.at(right,upper)
        limit = 1000*np.maximum(side*p.x,side*q.x)
        # Actual vertex samples give a lower bound, including at jumps.
        for j,x in ((0,left),(2,right)):
            for i,y in ((0,lower),(2,upper)):
                m = o.chart.at(x,y)
                score = np.where(D[:,i,j]>=.020,1000*side*m.x,-np.inf)
                k = score.argmax()
                if score[k]>best:
                    best = score[k]
                    height = 1000*m.y[k]
        maybe = (limit>=best-band)&(D.max(axis=(1,2))>=.020)
        if max(limit[maybe])-best<tolerance:
            # y is monotone in rho and xi on each side.
            low,high = [1000*o.chart.at(left,t).y for t in (lower,upper)]
            return dict(x_mm=side*best,y_mm=height,x_error=max(limit[maybe])-best,
                        band_mm=band,y_min=min(np.minimum(low,1000*p.y)[maybe]),
                        y_max=max(np.maximum(high,1000*q.y)[maybe]))
        left,right,lower,upper,D = [v[maybe] for v in (left,right,lower,upper,D)]
        x,y = (left+right)/2,(lower+upper)/2
        left,right = np.r_[left,left,x,x],np.r_[x,x,right,right]
        lower,upper = np.r_[lower,y,lower,y],np.r_[y,upper,y,upper]
        D = np.concatenate([r@D@s.T for s in (a,b) for r in (a,b)])
    raise ArithmeticError("extremum enclosure")


def check():
    o = archive.case("3_f_0_split").plane()
    def square(t):
        return np.stack((t[:-1]**2,t[:-1]*t[1:],t[1:]**2),axis=1)
    for shift in (0.,.12):
        X = square(o.x.edges/ell)
        Y = square(o.y.edges/ell-shift)
        d = .11-.01*X[None,:,None,:]-.04*Y[:,None,:,None]
        for side in (-1,1):
            result = extremum(o,d,side)
            assert abs(side*result["x_mm"]-3000*ell)<.001
            assert result["y_min"]<=1000*ell*shift<=result["y_max"]
            for x in locations:
                c,_ = Vertical(o,side*x*ell).measure(d)
                assert abs(c["center"]-1000*ell*shift)<.0001
                assert abs(c["width"]-1000*ell*np.sqrt(9-x*x))<.0002
                print(side,x,shift,c,flush=True)


if __name__=="__main__":
    check()
