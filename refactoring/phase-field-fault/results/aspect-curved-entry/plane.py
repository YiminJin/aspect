"""Independent Cartesian Q2/Q1 and DG2 assembly. Free clipping or matched sample coordinates."""
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
from scipy import sparse as sp
from stage_20c2_checks import strikes, graph

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent/"prescribed-curved-growth"))
from operators import Domain
from chart import ell, G, density, magnitude, wide, scale, peak, State, balance, age, Dc, a, b, eta
from mechanics import Mechanics
from physical import recover

compression = 6.e6


def rays(alpha, strike, normal):
    """Intersect graph normals with all horizontal and vertical planes in y."""
    feet, weights = strikes(alpha, strike)
    height, p, dd = graph(feet, alpha)
    g = np.hypot(1., p)
    horizontal = np.tile(np.linspace(-4.,4.,25), (len(p),1))
    crossing = np.zeros((len(p),35))
    oblique = p != 0
    crossing[oblique] = (height[oblique,None]+
                         (feet[oblique,None]-np.linspace(-6.,6.,37)[None,1:-1])/p[oblique,None])
    crossing[~oblique] = 4.
    edges = np.sort(np.c_[horizontal, crossing.clip(-4,4)], axis=1)
    k, j = np.nonzero(np.diff(edges)>1.e-12)
    lo, hi = edges[k,j], edges[k,j+1]
    orders = np.where(oblique[k], normal, 4)
    size = np.cumsum(orders)
    station = np.repeat(k, orders)
    y, w = np.empty((2,size[-1]))
    for order in np.unique(orders):
        q, wn = np.polynomial.legendre.leggauss(order)
        mask = orders==order
        idx = (size[mask,None]-order)+np.arange(order)
        length = (hi-lo)[mask,None]
        y[idx] = lo[mask,None]+.5*length*(1+q)
        w[idx] = .5*length*wn
    x = feet[station]-p[station]*(y-height[station])
    J = 1-dd[station]*(y-height[station])/g[station]**2
    assert min(J)>.595 and min(w)>0
    return SimpleNamespace(x=x, y=y, foot=feet, station=station, ds=weights*g*ell,
                           cosine=(1-p**2)/g**2, sine=2*p/g**2, J=J, line=w*g[station]*ell/J)


def element(t, h):
    return (np.array([(1-t)*(1-2*t), 4*t*(1-t), t*(2*t-1)]),
            np.array([4*t-3, 4-8*t, 4*t-1])/h, np.array([(1-t)**2,2*t*(1-t),t*t]))


def tensor(values, ids, size):
    points = ids.shape[0]
    return sp.csr_matrix((values.T.ravel(),ids.ravel(),np.arange(points+1)*ids.shape[1]),
                         shape=(points,size))


class Plane(Domain):
    def __init__(self, strike=6, normal=6, alpha=.08, samples=None):
        # Cartesian mass, gradients, both traces, constraints and relaxed disk.
        super().__init__(split=True)
        self.volume = self.w
        self.mass[:] = density*self.x.h**2/9
        r = self.rays = rays(alpha,strike,normal)
        self.station, self.ds = k, ds = r.station, r.ds
        self.ns = len(ds)
        self.first = np.searchsorted(k,np.arange(self.ns+1))
        ix, iy = (np.floor(3*t).astype(int) for t in (r.x+6, r.y+4))
        u, v = 3*(r.x+6)-ix, 3*(r.y+4)-iy
        if samples:
            # Independent Cartesian FE basis and contractions on the *same*
            # binary64 rule. Topology comes from the independent clipped rays.
            # Do not form 1-u by subtracting two dimensional coordinates.
            table = np.loadtxt(samples)
            index,keys,span,foot,unit_x,unit_y,arclength,area_per_length = table[table[:,0].argsort()].T
            assert np.array_equal(index,np.arange(len(k))) and np.array_equal(keys,k)
            assert peak(unit_x-u)<1.e-10 and peak(unit_y-v)<1.e-10
            assert peak(foot/ell-r.foot[k])<1.e-12 and peak(arclength-ds[k])<1.e-12
            assert peak(area_per_length-r.line*r.J**2)<1.e-12
            r.foot = foot[self.first[:-1]]/ell
            height,p,dd = graph(r.foot,alpha)
            r.cosine, r.sine = (1-p*p)/(1+p*p),2*p/(1+p*p)
            u,v = unit_x,unit_y
            r.x,r.y = (ix+u)/3-6,(iy+v)/3-4
            r.J = 1-dd[k]*(r.y-height[k])/(1+p[k]**2)
            r.line = area_per_length/r.J**2
            ds[:] = arclength[self.first[:-1]]
        self.R = 1/r.J**2
        self.w = ds[k]*r.line/self.R
        self.metric = SimpleNamespace(cos2=r.cosine[k], sin2=r.sine[k])
        self.cell = c = iy*self.nx+ix
        self.meet = sp.csr_matrix((np.ones(len(k),bool),(c,k)),shape=(self.nx*self.ny,self.ns))
        assert min(u.min(),v.min())>0 and max(u.max(),v.max())<1
        X, Dx, P = element(u,self.x.h)
        Y, Dy, Q = element(v,self.y.h)
        i = np.arange(9)
        x,y = i%3,i//3
        self.N = tensor(Q[y]*P[x],9*c[:,None]+i,len(self.mass))
        ids = ((2*iy[:,None]+y)*(2*self.nx+1)+2*ix[:,None]+x)
        gx = tensor(Y[y]*Dx[x],ids,self.full_nodes)
        gy = tensor(Dy[y]*X[x],ids,self.full_nodes)
        self.ax,self.ay = gx[:,self.free],gy[:,self.free]
        m = self.metric
        Bx = scale(m.cos2,gy)-scale(m.sin2,gx)
        By = scale(m.cos2,self.ax)+scale(m.sin2,self.ay)
        self.B = sp.hstack([Bx[:,self.free], By, sp.csr_matrix((len(k),self.K.shape[0]-self.nu))],format="csr")
        lift = np.repeat(np.linspace(-4*ell,4*ell,2*self.ny+1),2*self.nx+1)
        lift[self.free] = 0
        self.boundary = Bx@lift
        j = np.arange(4)
        ids = ((iy[:,None]+j//2)*(self.nx+1)+ix[:,None]+j%2)
        self.Q1 = tensor(np.array([1-v,v])[j//2]*np.array([1-u,u])[j%2],ids,(self.nx+1)*(self.ny+1))

    def direct(self, d):
        """Differentiate the Cartesian fracture terms without the assembled Hessian."""
        weights = getattr(self,"volume",self.w)
        row = sum(D.T@(weights*(D@d)) for D in self.grad)
        for jump,mean,w,penalty in self.faces:
            delta = jump@d
            row += jump.T@(w*(penalty*delta-mean@d))-mean.T@(w*delta)
        return self.mass+2*density*ell**2*row

    def integral(self, values):
        return np.add.reduceat(self.rays.line*values, self.first[:-1])

    def live(self, d):
        return self.meet.T@d.reshape(-1,9).any(axis=1)

    def eligible(self, live):
        return self.allowed & np.repeat(~(self.meet@~live),9)

    def initial_state(self):
        zero = np.zeros(self.ns,wide)
        live = self.live(self.base)
        return State(0.,0.,np.zeros(self.K.shape[0],wide),self.base,zero,zero,live.astype(wide),
                     zero,zero,np.zeros(len(self.w),wide),np.where(live,0.,np.inf))


def read(path, o):
    """Native dumps retain both walls and the pinned pressure. Restrict only after checking them."""
    with path.open("rb") as stream:
        def take(n=1):
            values = np.fromfile(stream, wide, count=n)
            assert len(values)==n and np.isfinite(values).all()
            return values
        def ids():
            return take(int(take()[0])).astype(int)

        target,retry = take(2)
        pending,ties = ids(),ids()
        def stage():
            time,shear,n = take(3)
            n = int(n)
            u = take(2*o.full_nodes).reshape(2,-1)
            walls = np.ones(o.full_nodes,bool)
            walls[o.free] = False
            p = take(o.K.shape[0]-o.nu+1)
            assert p[0]==0 and not u[:,walls].any()
            mixed = np.r_[u[:,o.free].ravel(),p[1:]]
            d,rows,mask = take(3*len(o.mass)).reshape(3,-1)
            fields = take(8*n).reshape(n,8)
            keys = fields[:,0].astype(int)
            assert np.array_equal(np.flatnonzero(o.live(d)),keys)
            birth,theta,V,f,slip,travel,C = np.zeros((7,o.ns),wide)
            birth.fill(np.inf)
            for full, values in zip((birth,theta,V,f,slip,travel,C),fields.T[1:]):
                full[keys] = values
            indices = np.flatnonzero(np.isin(o.station,keys))
            A,variation = np.zeros((2,len(o.w)),wide)
            A[indices],variation[indices] = take(2*len(indices)).reshape(2,-1)
            state = State(float(time),float(shear),mixed,d,f,V,theta,slip,travel,variation,birth)
            return SimpleNamespace(s=state,rows=rows,lower=mask,keys=keys,A=A,C=C)
        mid,end = stage(),stage()
        assert not stream.read()
        return SimpleNamespace(target=int(target), retry=retry, pending=pending,ties=ties,mid=mid,end=end)
