"""Stationary section at fixed wall velocity, with local Maxwell history."""
from pathlib import Path
import sys

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.sparse import diags, kron, eye, csr_matrix

from common import check, compliance, density, phase, G, eta

# Use Stage 7's exact Bernstein cell/face matrix on the smaller coupled
# grids. Large frozen sweeps use its equivalent sparse tensor construction.
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"first-activation"))
from section import interpolation, surface_matrix

beta = 1.e5
wall = .00253333333333333


def surface(n,ell):
    cell = kron(eye(n),2*np.eye(3)-np.full((3,3),2/3))
    jump = np.array([0,0,1,-1,0,0])
    flux = np.array([0,-1,1,-1,1,0])
    block = 90*np.outer(jump,jump)-np.outer(jump,flux)-np.outer(flux,jump)
    indices = (3*np.arange(n-1)[:,None]+np.arange(6)).ravel()
    face = csr_matrix((np.tile(block.ravel(),n-1),
                       (np.repeat(indices,6),np.tile(indices.reshape(-1,6),(1,6)).ravel())),
                      shape=(3*n,3*n))
    matrix = (2*ell**2*n*(cell+face)).tocsr()
    if n<=128:
        check(matrix.toarray(),surface_matrix(n)*(ell/.25)**2,1.e-12,0.)
    return matrix


def energy(coeff,ell):
    left,mid,right = coeff.reshape(-1,3).T
    n = len(left)
    a,b = 2*n*(mid-left),2*n*(right-mid)
    jump = right[:-1]-left[1:]
    return 6/ell*(np.mean((left+mid+right)/3+ell**2*(a*a+a*b+b*b)/3)
                  +ell**2*np.sum(90*n*jump**2-(b[:-1]+a[1:])*jump))


class Slab:
    def __init__(self,n,ell,order=8):
        self.n,self.ell,self.order = n,ell,order
        assert (ell*n).is_integer()
        self.Kf = 6/ell
        self.K = surface(n,ell)
        self.mass = np.full(3*n,1/(3*n))
        self.nodes = np.linspace(-.5,.5,n+1)
        xi,w = leggauss(order)
        x = (1+xi)/2
        self.x = np.tile(x,n)
        self.z = (self.nodes[:-1,None]+x/n).ravel()
        self.w = np.tile(w/(2*n),n)
        self.P = interpolation(np.column_stack(((1-x)**2,2*x*(1-x),x*x)),n)
        self.A = interpolation(np.column_stack((np.ones(order),xi)),n)
        self.dt = .5
        self.initial()

    def initial(self):
        z = np.linspace(-.5,.5,2*self.n+1)
        values = phase(density(z/self.ell)/self.ell,self.ell)
        left,mid,right = values[:-1:2],values[1::2],values[2::2]
        coeff = np.column_stack((left,2*mid-(left+right)/2,right)).ravel()
        self.parent(coeff,np.full_like(self.z,200.),np.zeros_like(self.z))

    def parent(self,d,t,a):
        assert min(d)>=0 and max(d)<1
        assert np.all(a[self.P@d==0]==0.)
        self.old,self.tn,self.an = [v.copy() for v in (d,t,a)]
        for v in (self.old,self.tn,self.an):
            v.setflags(write=False)
        self.upper = (1+self.old)/2

    def loading(self,family):
        self.family = family
        if family=="concentrated":
            self.body = -600./self.ell*(abs(self.z)<self.ell)
            self.integral = (-600./self.ell)*np.clip(self.ell-self.z,0.,2*self.ell)
        else:
            self.body = np.full_like(self.z,-1600. if family=="fixed" else 0.)
            self.integral = self.body*(.5-self.z)

    def evaluate(self,mid,tangent=False,exact_seed=False):
        """Eliminate the two Q2 gradient moments per interval and the line constraint."""
        w,P,A = self.w,self.P,self.A
        n,m = self.n,24/self.ell
        h = self.dt/2
        B = 1/(1+h*G/eta)
        k = B*G*h
        d = phase(density(self.z/self.ell)/self.ell,self.ell) if exact_seed else P@mid
        H = compliance(d,self.ell)
        locked = 1/(1+H)
        mobile = H*locked
        # Eliminate upper traction by the mean stress identity, leaving
        # g = gradient0 - gradient1*V and the imposed wall integral.
        base = B*self.tn/k+self.an/h
        source = wall+w@(B*self.tn-self.integral)/k+self.integral/k-locked*base
        modes = A[:self.order,:2].toarray()
        blocks = np.einsum("ij,ja,jb->iab",(w*locked).reshape(n,-1),modes,modes)
        inverse = np.linalg.inv(blocks.astype(float))

        def project(vector):
            return np.einsum("nij,nj->ni",inverse,(A.T@(w*vector)).reshape(n,2)).ravel()

        g0,g1 = project(source),project(1+beta/k*mobile)
        V = (g0[::2].mean()-wall)/g1[::2].mean()
        gradient = g0-V*g1
        g = A@gradient
        f = beta*V
        force = k*(g+base)-f
        a = mobile*force/G
        q = (a/B-self.an)/h
        t = B*self.tn+k*(g-q)
        first = m*(1+3*d)/(1-d)**3
        Y = first*(t-f)**2/(2*G)
        r = self.mass+self.K@mid-P.T@(w*Y/self.Kf)
        values = dict(mid=mid,d=d,H=H,V=V,f=f,a=a,q=q,t=t,Y=Y,g=g,gradient=gradient,r=r)
        if tangent:
            slope = first*locked**2
            rate_source = diags(w*slope*force/k)@P
            loads = (A.T@rate_source).toarray().reshape(n,2,-1)
            dg0 = np.einsum("nij,njl->nil",inverse,loads).reshape(2*n,-1)
            dV = dg0[::2].mean(axis=0)/g1[::2].mean()
            dg = A@(dg0-np.outer(g1,dV))
            curvature = 6*m*(1+d)/(1-d)**4*locked**2-2*first**2*locked**3
            local = P.T@diags(w*curvature*force**2/(2*G*self.Kf))@P
            coupled = P.T@diags(w*slope*force/(G*self.Kf))@(k*dg-beta*dV)
            values["J"] = (self.K-local).toarray()-coupled
        return values

    def mechanics(self,a):
        """Independent velocity test loads, wall and body powers at this stage."""
        x,w,n = self.x,self.w,self.n
        t,q,H,V = (a[key] for key in ("t","q","H","V"))
        grad = a["gradient"].reshape(n,2)
        u = np.r_[0.,np.cumsum(grad[:,0]/n)]
        check(u[-1],wall,1.e-13,0.)
        cell = np.repeat(np.arange(n),self.order)
        velocity = u[cell]+(x*grad[cell,0]+x*(x-1)*grad[cell,1])/n
        tests = [(1-x)*(1-2*x),4*x*(1-x),x*(2*x-1)]
        derivatives = [4*x-3,4-8*x,4*x-1]
        row = np.zeros(2*n+1)
        for j in range(3):
            np.add.at(row,2*cell+j,w*(n*derivatives[j]*t-tests[j]*self.body))
        check(row[1:-1],0.)
        raw_balance = row[0]+row[-1]+w@self.body
        balance = row[0]+row[-1]+np.sum(w*self.body,dtype=np.longdouble)
        check(balance,0.)
        wall_work = self.dt*row[-1]*wall
        body_work = self.dt*(w@(self.body*velocity))
        check(wall_work+body_work,self.dt*(w@(t*a["g"])))
        check(V,w@q,1.e-13,0.)
        check(self.dt*(w@(a["f"]*q)),self.dt*beta*V**2)
        check(a["a"],H*(t-a["f"])/G,1.e-13,0.)
        return dict(raw_balance=raw_balance,balance=balance,top=row[-1],bottom=row[0],momentum=max(abs(row[1:-1])),
                    wall=wall_work,body=body_work,projection=V-w@q,
                    slip=self.dt*V,absolute_slip=self.dt*(w@abs(q)))

    def export(self,out,label,a):
        print(label,self.ell,self.dt/2,self.order,file=out)
        np.savetxt(out,np.r_[self.old,a["mid"],a["gradient"],self.tn,self.an],fmt="%.17g")
