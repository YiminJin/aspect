"""Connected physical horizontal exits with independent restricted-hull bounds."""
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from steering import archive, previous, peak
from chart import guide, ell, L, save
from sections19 import restriction, values


class Horizontal:
    """One half-line. Each cut cell owns both of its endpoint traces."""
    def __init__(self,o,side,height):
        self.o,self.side,self.y = o,side,height*ell
        knots = [*o.x.edges[o.nx//2:],1.5*ell,4*ell]
        for rho in o.y.edges[1:-1]:
            def residual(r):
                return o.chart.at(side*r,rho).y-self.y
            if residual(0.)*residual(L)<0:
                knots.append(brentq(residual,0.,L,xtol=1.e-16))
        edges = np.unique(knots)
        keep = np.diff(edges)>1.e-14
        self.a,self.b = edges[:-1][keep],edges[1:][keep]
        xi = side*(self.a+self.b)/2
        rho = o.chart.ordinate(xi,self.y)
        self.j = np.searchsorted(o.x.edges,xi)-1
        self.i = np.searchsorted(o.y.edges,rho)-1
        # The prescribed nonzero levels never follow a DG edge.
        assert np.min(abs(o.y.edges[:,None]-rho))>1.e-14
        self.samples = {}
        for n in (8,32):
            r = self.a[:,None]+(self.b-self.a)[:,None]*np.linspace(0,1,n+1)
            s,t = self.local(r,np.arange(len(r))[:,None])
            self.samples[n] = r,values(t),values(s)

    def local(self,r,k):
        o = self.o
        xi = self.side*r
        return ((xi-o.x.edges[self.j[k]])/o.x.h,
                (o.chart.ordinate(xi,self.y)-o.y.edges[self.i[k]])/o.y.h)

    def physical(self,r):
        height,slope,_ = guide(self.side*r,self.o.chart.alpha)
        return (r-self.side*slope*(self.y-height))*1000

    def roots(self,cells,level,n):
        r,v,u = self.samples[n]
        gap = np.einsum("aij,iak,kij->ij",v,cells,u)-level
        inside = gap>=0
        first = bool(inside[0,0])
        exits,entries = [],[]
        for k,j in zip(*np.where(inside[:,1:]!=inside[:,:-1])):
            def residual(x):
                s,t = self.local(x,k)
                return values(t)@cells[k]@values(s)-level
            l,h = r[k,j:j+2]
            if abs(gap[k,j])<1.e-15:
                p = l
            elif abs(gap[k,j+1])<1.e-15:
                p = h
            else:
                p = brentq(residual,l,h,xtol=2.e-15)
            (exits if inside[k,j] else entries).append((p,"root"))
        for k in np.flatnonzero(inside[:-1,-1]!=inside[1:,0]):
            (exits if inside[k,-1] else entries).append((r[k,-1],"jump"))
        return first,sorted(exits),sorted(entries)

    def bound(self,cells,level):
        """Monotone rho and xi bound each arc by a Bernstein rectangle."""
        def search(k,left,right):
            s,t = self.local(left,k)
            u,v = self.local(right,k)
            control = restriction(t,v)@cells[k]@restriction(s,u).T
            if np.min(control)>=level:
                return None
            if control[0,0]<level or right-left<2.e-13:
                return left
            mid = (left+right)/2
            first = search(k,left,mid)
            return first if first is not None else search(k,mid,right)

        for k in np.flatnonzero(cells.min(axis=(1,2))<level):
            first = search(k,self.a[k],self.b[k])
            if first is not None:
                return first
        return L

    def measure(self,d,level=.020,verify=True):
        blocks = np.asarray(d,float).reshape(self.o.shape)[self.i,self.j]
        start,exits,entries = self.roots(blocks,level,32)
        r,kind = exits[0] if start and exits else (None,"no_exit" if start else "no_center")
        error = 0.
        ambiguous = False
        if verify and r is not None:
            first,low,extra = self.roots(blocks,level,8)
            if not first or not low or len(exits)!=len(low) or len(extra)!=len(entries):
                ambiguous = True
            other = self.bound(blocks,level)
            error = max(abs(self.physical(r)-self.physical(t)) for t in
                        (other,low[0][0] if low else 0.))
            ambiguous |= error>1.e-7
        return dict(exit_mm=self.physical(r) if r is not None else np.nan,kind=kind,
                    extra=len(entries),ambiguous=int(ambiguous),error_mm=error,
                    next_mm=self.physical(entries[0][0]) if entries else np.nan)


def tests(dest):
    o = archive.case("3_f_0_split").plane()
    # Exact tensor coefficients of a shifted symmetric ellipse.
    def parabola(edges,c):
        x = edges/ell-c
        return np.stack([x[:-1]**2,x[:-1]*x[1:],x[1:]**2],axis=-1)
    rows = []
    for shift in (0.,.12):
        d = .11-.01*parabola(o.x.edges,0.)[None,:,None,:]-.04*parabola(o.y.edges,shift)[:,None,:,None]
        for side in (-1,1):
            for h in (-.3,.3):
                value = Horizontal(o,side,h).measure(d)
                expected = ell*1000*np.sqrt(9-4*(h-shift)**2)
                assert abs(expected-value["exit_mm"])<1.e-8 and not value["ambiguous"]
                rows.append(dict(shift=shift,side=side,y_ell=h,expected=expected,**value))
    probe = Horizontal(o,1,.3)
    d = np.full(o.shape,.10)
    d[:,o.nx//2+3] = 0.
    result = probe.measure(d)
    assert result["extra"]==1 and result["kind"]=="jump"
    assert abs(result["exit_mm"]-1000*ell)<1.e-9
    assert probe.measure(d*0)["kind"]=="no_center"
    assert probe.measure(d+1)["kind"]=="no_exit"
    h = archive.History(previous,"3_p_0")
    for us,expected in ((28,-.62311),(40,-.88866)):
        s = h.sample("t"+str(us))[2]
        upper,lower = [Horizontal(h.o,1,y).measure(s.d)["exit_mm"] for y in (.3,-.3)]
        assert abs((upper-lower)/2-expected)<.005
        if us==40:
            assert max(abs(upper-149.78361),abs(lower-151.56092))<.005
        print(us,upper,lower,(upper-lower)/2,flush=True)
    save(dest/"manufactured.csv",rows)


if __name__=="__main__":
    tests(Path(sys.argv[1]))
