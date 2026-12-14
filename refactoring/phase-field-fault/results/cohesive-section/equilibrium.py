"""Static simple shear on a centered, initially intact Bernstein DGQ2 slab."""
from pathlib import Path
import sys
import csv

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy import sparse

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"thin-fault-limit"))
from slab import surface, interpolation

G, toughness, strength = 1.e6, 1., 1000.
precision = np.longdouble


def save(folder,name,rows):
    with (folder/(name+".csv")).open("w") as stream:
        writer = csv.DictWriter(stream,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def check(actual,expected,atol=1.e-10,rtol=1.e-9):
    np.testing.assert_allclose(actual,expected,atol=atol,rtol=rtol)


def compliance(d,m):
    return m*d*(1+d)/(1-d)**2


def slope(d,m):
    return m*(1+3*d)/(1-d)**3


def basis(y):
    return np.column_stack(((1-y)**2,2*y*(1-y),y*y))


class Section:
    """Use full physical volume and face measures, eliminating only reflection."""
    def __init__(self,cells,ell=1/32,order=8,m=None):
        self.cells,self.ell,self.order = cells,ell,order
        self.dx = 8/cells
        self.dz = ell*self.dx
        self.Kf = 3*toughness/(8*ell)
        self.m = 2*G*self.Kf/strength**2 if m is None else m
        self.nodes = np.linspace(-4,4,cells+1)
        # Two independent traces at each interior face. Reverse both
        # the cell order and the Bernstein coefficients under reflection.
        j = np.arange(3*cells)
        self.ids = np.minimum(j,j[::-1])
        self.count = max(self.ids)+1
        self.fold = sparse.csr_matrix((np.ones(len(j)),(j,self.ids)))
        self.mass = np.full(3*cells,self.dz/3)
        self.stiffness = (8*ell*surface(cells,1/8)).tocsr()
        self.K = (self.fold.T@self.stiffness@self.fold).tocsr()
        self.control_x = (self.nodes[:-1,None]+self.dx*np.array([0.,.5,1.])).ravel()[:self.count]
        xi,w = leggauss(order)
        self.weights = np.tile(w*self.dz/2,cells)
        self.x = (self.nodes[:-1,None]+self.dx*(1+xi)/2).ravel()
        self.N = interpolation(basis((1+xi)/2),cells)
        self.P = (self.N@self.fold).tocsr()
        check(self.N.T@self.weights,self.mass,1.e-16,0.)


    def initial(self,u,width):
        # A compact polynomial is a numerical iterate, never a physical obstacle.
        shape = np.maximum(0.,1-(self.control_x/width)**2)**2
        return np.asarray(min(.4,u)*shape,dtype=precision)

    def evaluate(self,D,u,tangent=False):
        """Assemble all physical rows before wall or obstacle replacement."""
        d = self.P@D
        H = compliance(d,self.m)
        I = self.weights@H
        assert I>0 and d.min()>=0 and d.max()<1
        t = G*(u*toughness/strength)/I
        load = t*t/(2*G)
        b = self.N.T@(self.weights*slope(d,self.m))
        surface_row = self.Kf*(self.mass+self.stiffness@D[self.ids])
        R = surface_row-load*b
        state = dict(D=D,u=u,t=t,I=I,R=R,surface_row=surface_row)
        if tangent:
            curvature = 6*self.m*(1+d)/(1-d)**4
            local = self.P.T@sparse.diags(np.asarray(load*self.weights*curvature,float))@self.P
            state["fixed"] = self.Kf*self.K-local
            state["coupling"] = np.asarray(self.fold.T@b*np.sqrt(2*load/I),float)
        return state

    def projected(self,state,lower):
        D,R = state["D"][self.ids],state["R"]
        p = D-np.clip(D-R/(self.Kf*self.mass),lower[self.ids],1.)
        p[0] = p[-1] = 0.
        return p


def tangent_check(s,D,u):
    """Check a fixed-slip action while retaining every nonzero phase row."""
    state = s.evaluate(D,u,True)
    direction = D*(1-D)*(1+.25*np.cos(2*s.control_x))
    elastic = state["fixed"]@direction
    b = state["coupling"]
    exact = elastic+b*(b@direction)
    differences = []
    for eps in (1.e-3,1.e-4,1.e-5,1.e-6):
        minus,plus = [s.evaluate(D+sign*eps*direction,u) for sign in (-1,1)]
        fd = s.fold.T@(plus["R"]-minus["R"])/(2*eps)
        differences.append(dict(cells=s.cells,u=u,eps=eps,norm=max(abs(exact)),
                                error=max(abs(exact-fd)),frozen_error=max(abs(elastic-fd))))
    return differences

if __name__=="__main__":
    rows = []
    for n in (64,128,256):
        section = Section(n)
        for u,width in ((.05,1.4),(.5,2.2)):
            rows += tangent_check(section,section.initial(u,width),u)
    save(Path(sys.argv[1]),"directions",rows)
    for row in rows:
        if row["eps"]==1.e-5:
            assert row["error"]<1.e-10+1.e-9*row["norm"]<row["frozen_error"],row
