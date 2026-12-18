"""Full Cartesian Taylor–Hood and interior-penalty Bernstein operators."""
import time

import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import splu

from chart import Axis, Chart, L, H, ell, density, G, columns, peak, wide, product, grid, scale


def gram(A,w,B):
    return (A.T@scale(w,B)).tocsr()


class Domain:
    def __init__(self,n=3,shift=0,alpha=0.,beta=0,seed=.2,order=8,normal=4,split=False):
        start = time.process_time()
        self.chart = Chart(alpha,beta)
        self.nx,self.ny = 12*n+2*shift,8*n
        self.shape = (self.ny,self.nx,3,3)
        self.x = x = Axis(self.nx,L,order,split or alpha != 0 or beta != 0)
        self.y = y = Axis(self.ny,H,normal)
        self.ns = len(x.x)
        self.metric = m = grid(self.chart,x.x,y.x)
        self.w = np.kron(y.w,x.w)*m.det
        self.ds = x.w*np.hypot(1, self.chart.at(x.x,0.).p)
        self.R = 1/m.J**2
        self.weights = (self.w*self.R).reshape(-1,self.ns)/self.ds
        self.station = np.tile(np.arange(self.ns),len(y.x))
        self.cell = (np.repeat(y.cell,self.ns)*self.nx+np.tile(x.cell,len(y.x)))
        self.starts = np.searchsorted(x.cell,np.arange(self.nx))
        self.phase()
        self.mixed(max(order,8))
        self.core = self.obstacle(seed)
        self.base = self.relax()
        self.initial = columns(self.base,self)
        self.build_cpu = time.process_time()-start

    def integral(self,values):
        return np.sum(self.weights*values.reshape(-1,self.ns),axis=0)

    def phase(self):
        x,y = self.x,self.y
        allowed = np.ones(self.shape,bool)
        allowed[0,:,0,:] = allowed[-1,:,-1,:] = False
        allowed[:,0,:,0] = allowed[:,-1,:,-1] = False
        self.allowed = allowed.ravel()
        order = np.arange(allowed.size).reshape(self.ny,3,self.nx,3).transpose(0,2,1,3).ravel()
        def basis(a,b):
            return product(a,b)[:,order]
        self.N = basis(y.P,x.P)
        self.mass = density*(self.N.T@self.w)
        widths = self.x.h*self.metric.base/self.metric.g
        local = np.full(self.nx*self.ny,x.h)
        np.minimum.at(local,self.cell,widths)
        self.tol = 1.e-10*np.repeat(local,9)/3
        dx,dy = self.metric.gradients(basis(y.P,x.D),basis(y.D,x.P))
        self.grad = dx,dy
        surface = gram(dx,self.w,dx)+gram(dy,self.w,dy)
        self.faces = []
        for vertical in (True,False):
            if vertical:
                metric = grid(self.chart,x.edges[1:-1],y.x)
                nx,ny = 1/metric.g,metric.p/metric.g
                area = metric.g*metric.yr
                weights = np.repeat(y.w,x.n-1)*area
                width = x.h*metric.det/area
            else:
                metric = grid(self.chart,x.x,y.edges[1:-1])
                tx,ty = metric.base-metric.p*metric.yx,metric.yx
                area = np.hypot(tx,ty)
                nx,ny = -ty/area,tx/area
                weights = np.tile(x.w,y.n-1)*area
                width = y.h*metric.det/area
            traces,flux = [],[]
            for right in (False,True):
                X,Xs = x.boundary(right) if vertical else (x.P,x.D)
                Y,Yr = (y.P,y.D) if vertical else y.boundary(right)
                traces.append(basis(Y,X))
                gx,gy = metric.gradients(basis(Y,Xs),basis(Yr,X))
                flux.append(scale(nx,gx)+scale(ny,gy))
            jump,mean = traces[0]-traces[1],(flux[0]+flux[1])/2
            self.faces.append((jump,mean,weights,90/width))
            mixed = gram(jump,weights,mean)
            surface += gram(jump,weights*90/width,jump)-mixed-mixed.T
        self.surface = (2*density*ell**2*surface).tocsr()
        self.L = self.surface.astype(float)

    def variation(self,d):
        return self.mass+self.surface@d

    def direct(self,d):
        """Independent action before matrix contraction, including both face fluxes."""
        row = sum(D.T@(self.w*(D@d)) for D in self.grad)
        for jump,mean,w,penalty in self.faces:
            delta = jump@d
            row += jump.T@(w*(penalty*delta-mean@d))-mean.T@(w*delta)
        return self.mass+2*density*ell**2*row

    def obstacle(self,seed):
        s = np.linspace(-L,L,2*self.nx+1)
        r = np.linspace(-H,H,2*self.ny+1)
        point = self.chart.at(s[None,:],r[:,None])
        d = seed*np.maximum(1-(point.x**2+point.y**2)/(1.25*ell)**2,0.)**2
        return np.lib.stride_tricks.sliding_window_view(d,(3,3))[::2,::2].astype(wide).ravel()

    def violation(self,d,lower,rd):
        assert min(d-lower) >= 0 and max(d) < 1 and not d[~self.allowed].any()
        moving = d > lower
        return max(peak((rd/self.tol)[moving]),-min((rd/self.tol)[self.allowed & ~moving]))

    def relax(self):
        d = self.core.copy()
        for _ in range(100):
            rows = self.variation(d)
            free = self.allowed & ((d > self.core) | (rows < -self.tol/4))
            if peak((rows/self.tol)[free]) < .5:
                assert self.violation(d,self.core,self.direct(d)) < 1
                d.setflags(write=False)
                return d
            while True:
                fixed = np.where(free,0.,self.core-d)
                delta = splu(self.L[free][:,free].tocsc()).solve(
                    np.asarray(-(rows+self.surface@fixed)[free],float))
                trial = self.core.copy()
                trial[free] = d[free]+delta
                if np.all(trial >= self.core):
                    d = trial
                    break
                free[trial < self.core] = False
        raise ArithmeticError("preparation")

    def derivatives(self,y,m):
        return m.gradients(product(y.u,self.x.d),product(y.d,self.x.u))

    def mixed(self,order):
        x = self.x
        y = Axis(self.ny,H,order)
        m = grid(self.chart,x.x,y.x)
        w = np.kron(y.w,x.w)*m.det
        self.full_nodes = (2*self.nx+1)*(2*self.ny+1)
        self.free = idx = np.arange(self.full_nodes).reshape(2*self.ny+1,-1)[1:-1,1:-1].ravel()
        self.nu = 2*len(idx)
        gx,gy = self.derivatives(y,m)
        dx,dy = gx[:,idx],gy[:,idx]
        div = sp.hstack((dx,dy),format="csr")
        shear = sp.hstack((dy,dx),format="csr")
        self.div = div
        self.pressure = P = product(y.p,x.p)
        self.mean = P.T@w/np.sum(w)
        self.C = -gram(P,w,div)
        K = 2*sp.block_diag((gram(dx,w,dx),gram(dy,w,dy)))+gram(shear,w,shear)-2/3*gram(div,w,div)
        # Eliminate one redundant pressure coordinate only in the factorization.
        self.K0 = K.tocsr()
        self.K = sp.bmat([[K,self.C[1:].T],[self.C[1:],None]],format="csr")
        self.mixed_weights = w
        # Virtual displacement equal to y on the walls and zero on free nodes.
        lift = self.chart.at(np.linspace(-L,L,2*x.n+1)[None,:],
                             np.linspace(-H,H,2*y.n+1)[:,None]).y.ravel()
        lift[idx] = 0
        self.test = gx@lift,gy@lift
        self.exx,self.eyy,self.shear = dx,dy,shear
        gx,gy = self.derivatives(self.y,self.metric)
        m = self.metric
        A = scale(m.cos2,gy)-scale(m.sin2,gx)
        B = scale(m.cos2,gx)+scale(m.sin2,gy)
        self.boundary = A@lift
        self.B = sp.hstack([A[:,idx],B[:,idx],sp.csr_matrix((len(self.w),P.shape[1]-1))],format="csr")
        self.Q1 = product(self.y.p,x.p)
        self.ax,self.ay = gx[:,idx],gy[:,idx]
        assert peak(self.C.T@np.ones(P.shape[1])) < 1.e-13
        assert peak(shear.T@w) < 1.e-13

    def pressure_nodes(self,u):
        p = np.r_[0.,u[self.nu:]]
        return G*(p-self.mean@p)
