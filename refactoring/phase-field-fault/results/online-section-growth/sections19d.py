"""Fixed mapped bulk grid and guarded, column-local material sections."""
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
from scipy import sparse

here = Path(__file__).resolve().parent
prior = here.parent/"forced-steering"
sys.path.insert(0,str(prior))
from steering import Branch, strain, projection
from operators import Domain, gram
from chart import Axis, Chart, G, L, H, grid, product, scale, peak, columns
from propagate import case


def inputs(name,dose=0):
    return Branch(**vars(case(name)),dose_MPa=dose)


class Bulk(Domain):
    """Keep the 19B grid and its quadrature. Stop before projecting any shear."""

    def __init__(self,spec):
        assert not spec.shift and (spec.split or spec.alpha or spec.beta)
        self.chart = Chart(spec.alpha,spec.beta)
        self.nx,self.ny = 12*spec.grid,8*spec.grid
        self.shape = self.ny,self.nx,3,3
        self.x = Axis(self.nx,L,spec.order,True)
        self.y = Axis(self.ny,H,spec.normal)
        self.metric = grid(self.chart,self.x.x,self.y.x)
        self.w = np.kron(self.y.w,self.x.w)*self.metric.det
        self.cell = np.repeat(self.y.cell,len(self.x.x))*self.nx+np.tile(self.x.cell,len(self.y.x))
        self.phase()
        self.gx,self.gy = self.derivatives(self.y,self.metric)
        self.e,self.b = strain(self.metric)
        # The chart is used by the grid even on completely intact columns.
        # Keep Cartesian derivatives and areas, no station metric or transfer.
        del self.metric
        self.mixed(max(8,spec.order))
        self.core = self.obstacle(spec.seed)
        self.base = self.relax()
        self.initial = columns(self.base,self)
        indices = np.arange(len(self.base)).reshape(self.shape)
        self.row_columns = indices.transpose(1,0,2,3).reshape(self.nx,-1)
        self.column_of = np.repeat(np.tile(np.arange(self.nx),self.ny),9)
        assert min(self.N.data)>=0 and min(self.mass)>0 and min(self.w)>0

    def mixed(self,order):
        # Same assembly order and pressure pin as Domain.mixed. The archived
        # implementation continues on to build B and the wall projection.
        y = Axis(self.ny,H,order)
        m = grid(self.chart,self.x.x,y.x)
        w = np.kron(y.w,self.x.w)*m.det
        self.full_nodes = (2*self.nx+1)*(2*self.ny+1)
        self.free = np.arange(self.full_nodes).reshape(2*self.ny+1,-1)[1:-1,1:-1].ravel()
        self.nu = 2*len(self.free)
        gx,gy = self.derivatives(y,m)
        dx,dy = gx[:,self.free],gy[:,self.free]
        div = sparse.hstack((dx,dy),format="csr")
        shear = sparse.hstack((dy,dx),format="csr")
        self.C = -gram(product(y.p,self.x.p),w,div)
        K = 2*sparse.block_diag((gram(dx,w,dx),gram(dy,w,dy)))+gram(shear,w,shear)-2/3*gram(div,w,div)
        self.K = sparse.bmat([[K,self.C[1:].T],[self.C[1:],None]],format="csr")
        e,b = strain(m)
        self.action = np.r_[dx.T@(2*w*e)+dy.T@(w*b),
                            dy.T@(-2*w*e)+dx.T@(w*b),np.zeros(self.C.shape[0]-1)]
        self.ax,self.ay = self.gx[:,self.free],self.gy[:,self.free]

    def cartesian(self,u,S,P):
        """Engineering shear and difference of normal strains, including both lifts."""
        a,b = np.split(u[:self.nu],2)
        shear = self.ay@a+self.ax@b+S/G+P/G*self.b
        difference = (self.ay@b-P/G*self.e)-(self.ax@a+P/G*self.e)
        return shear,difference


class SectionGroup:
    """All Gauss labels of a strike cell, including any split panels. No clocks."""

    def __init__(self,bulk,column):
        x,y = bulk.x,bulk.y
        self.column = column
        self.labels = j = np.flatnonzero(x.cell==column)
        assert len(j) and np.all((x.edges[column]<x.x[j]) & (x.x[j]<x.edges[column+1]))
        self.points = q = (np.arange(len(y.x))[:,None]*len(x.x)+j).ravel()
        self.rows = bulk.row_columns[column]
        self.test = bulk.N[q][:,self.rows].T.tocsr()
        m = grid(bulk.chart,x.x[j],y.x)
        assert np.all(m.J>0) and np.all(m.yr>0)
        self.ds = x.w[j]*m.g[:len(j)]
        self.R = 1/m.J**2
        self.weights = (bulk.w[q]*self.R).reshape(-1,len(j))/self.ds
        assert peak(self.weights-(np.repeat(y.w,len(j))*m.g*m.yr/m.J).reshape(self.weights.shape))<1.e-15
        self.cos2,self.sin2 = m.cos2,m.sin2
        self.projected = projection(m)
        gx,gy = bulk.gx[q],bulk.gy[q]
        a = scale(m.cos2,gy)-scale(m.sin2,gx)
        b = scale(m.cos2,gx)+scale(m.sin2,gy)
        p = sparse.csr_matrix((len(q),bulk.C.shape[0]-1))
        self.B = sparse.hstack([a[:,bulk.free],b[:,bulk.free],p],format="csr")


class Registry:
    """Geometry creation and physical publication are independent operations."""

    def __init__(self,bulk,width=1,reverse=False):
        self.bulk = bulk
        self.width,self.reverse = width,reverse
        self.groups = {}
        self.log = []
        self.attempt = 0

    def record(self,event,cols):
        for j in cols:
            self.log.append(dict(attempt=self.attempt,event=event,column=int(j),
                                 count=int(np.count_nonzero(self.bulk.x.cell==j))))

    def expose(self,cols,reason):
        added = sorted(set(map(int,cols))-self.groups.keys(),reverse=self.reverse)
        for j in added:
            self.groups[j] = SectionGroup(self.bulk,j)
        self.record(reason,added)

    def get(self,j):
        if j not in self.groups:
            raise LookupError(("unexposed normal",j))
        return self.groups[j]

    def neighborhood(self,mask):
        assert mask.dtype==bool
        occupied = np.flatnonzero(mask)
        cells = np.arange(self.bulk.nx)
        return cells[(cells>=occupied[0]-self.width)&(cells<=occupied[-1]+self.width)&~mask]

    def prepare(self,formed,pending):
        self.expose(np.flatnonzero(formed),"restore")
        self.expose(np.flatnonzero(pending),"permission")
        self.expose(self.neighborhood(formed|pending),"provisional")

    def retain(self,formed,pending,event):
        keep = set(np.flatnonzero(formed|pending))|set(self.neighborhood(formed|pending))
        discarded = sorted(self.groups.keys()-keep)
        for j in discarded:
            del self.groups[j]
        self.record(event,discarded)


class Layout:
    """Numerical view of permitted columns in native quadrature order.

    Material identity is the global split-panel Gauss index. Local vector
    offsets are temporary. DG coefficients and the mixed system stay global.
    """

    integral = Domain.integral

    def __init__(self,registry,mask):
        bulk = registry.bulk
        groups = [registry.get(j) for j in np.flatnonzero(mask)]
        self.labels = np.concatenate([g.labels for g in groups])
        self.ns = len(self.labels)
        self.x = SimpleNamespace(cell=bulk.x.cell[self.labels])
        self.nx,self.ny,self.shape = bulk.nx,bulk.ny,bulk.shape
        self.starts = np.searchsorted(self.x.cell,np.arange(self.nx))
        self.station = np.tile(np.arange(self.ns),len(bulk.y.x))
        points = np.concatenate([g.points for g in groups])
        order = np.argsort(points)
        q = points[order]
        assert np.array_equal(q%len(bulk.x.x),self.labels[self.station])
        self.cell,self.w = bulk.cell[q],bulk.w[q]
        self.N = bulk.N[q]
        self.B = sparse.vstack([g.B for g in groups],format="csr")[order]
        self.ds = np.concatenate([g.ds for g in groups])
        self.weights = np.hstack([g.weights for g in groups])
        def join(name):
            return np.concatenate([getattr(g,name) for g in groups])[order]
        self.R = join("R")
        self.metric = SimpleNamespace(cos2=join("cos2"))
        self.modes = SimpleNamespace(action=bulk.action,projected=join("projected"))
        self.mass,self.tol,self.allowed = bulk.mass,bulk.tol,bulk.allowed
        self.L,self.K,self.variation = bulk.L,bulk.K,bulk.variation
