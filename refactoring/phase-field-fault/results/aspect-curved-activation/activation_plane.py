"""Independent full-plane solve on regenerated quadrature. Use the existing Cartesian bulk."""
from types import SimpleNamespace
import numpy as np
from scipy import sparse as sp

from precise_rays import Chart, ray_grid
from windows import root
from plane import Plane, Domain, density, scale, tensor, G, magnitude, peak


def element(a,b,h):
    """Q2 value, physical derivative and Bernstein value using both face distances."""
    return (np.array([b*(b-a),4*a*b,a*(a-b)]),
            np.array([a-3*b,4*(b-a),3*a-b])/h,
            np.array([b*b,2*a*b,a*a]))


def product(a,b):
    # Retain accuracy through the tensor product, then store the sparse
    # basis in the precision of the FE solver. No subtraction from unity.
    return np.array([x*y for y in b for x in a],dtype=float)


class ActivationPlane(Plane):
    def __init__(self,strike=6,normal=6):
        Domain.__init__(self,split=True)
        self.volume = self.w
        self.mass[:] = density*self.x.h**2/9
        q = ray_grid(Chart(strike,normal))
        self.station,self.ds,self.cell,self.first = q.k,q.ds.astype(float),q.cell,q.first
        self.ns = len(q.ds)
        self.rays = SimpleNamespace(line=q.line.astype(float),foot=q.foot/0.0625)
        self.R = q.R.astype(float)
        self.w = (q.ds[q.k]*q.line/q.R).astype(float)
        self.metric = SimpleNamespace(cos2=q.cos[q.k].astype(float),sin2=q.sin[q.k].astype(float))
        self.meet = sp.csr_matrix((np.ones(len(q.k),bool),(q.cell,q.k)),shape=(self.nx*self.ny,self.ns))
        x,dx,bx = element(q.u,q.U,q.X)
        y,dy,by = element(q.v,q.V,q.Y)
        i = np.arange(9)
        self.N = tensor(product(bx,by),9*q.cell[:,None]+i,len(self.mass))
        nodes = (2*q.iy[:,None]+i//3)*(2*self.nx+1)+2*q.ix[:,None]+i%3
        gx = tensor(product(dx,y),nodes,self.full_nodes)
        gy = tensor(product(x,dy),nodes,self.full_nodes)
        self.ax,self.ay = gx[:,self.free],gy[:,self.free]
        m = self.metric
        Bx = scale(m.cos2,gy)-scale(m.sin2,gx)
        By = scale(m.cos2,self.ax)+scale(m.sin2,self.ay)
        self.B = sp.hstack([Bx[:,self.free],By,sp.csr_matrix((len(q.k),self.K.shape[0]-self.nu))],format="csr")
        lift = np.repeat(np.linspace(-.25,.25,2*self.ny+1),2*self.nx+1)
        lift[self.free] = 0.
        self.boundary = Bx@lift
        j = np.arange(4)
        ids = (q.iy[:,None]+j//2)*(self.nx+1)+q.ix[:,None]+j%2
        self.Q1 = tensor(product([q.U,q.u],[q.V,q.v]),ids,(self.nx+1)*(self.ny+1))


def moments(o,s):
    phi = o.N@s.d
    H = magnitude*phi*(1+phi)/(1-phi)**2
    F = H/(1+H)
    Z = o.B@s.u+o.metric.cos2*(s.shear/G)
    return o.integral(F*o.R)/G,o.integral(F*Z)


def section_error(C,D,f,U):
    value = C*f
    scale = abs(D)+abs(value)+abs(U)
    return np.divide(abs(D-value-U),scale,out=np.zeros_like(scale),where=scale!=0)
