"""Reconstruct the global physical equations from exported Q2/Q1 coefficients."""
from functools import lru_cache
from pathlib import Path
import csv
import sys

import numpy as np
from scipy.optimize import brentq

import reference as r


def peak(x):
    return np.max(np.abs(x))


def table(path, rows):
    with path.open("w") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: format(v,".12g") if isinstance(v,float) else v for k,v in row.items()})


def read(case, key, step=1):
    return np.vstack([np.loadtxt(p,ndmin=2) for p in sorted(case.glob(f"{key}-{step}-*.txt"))])


def cell_data(case, key, n, step=1):
    raw = read(case,key,step)
    loc = raw[:,:2]
    if key=="state":
        loc = np.floor(n*loc)
    indices = (loc[:,1]*n+loc[:,0]).astype(int)
    order = np.argsort(indices)
    np.testing.assert_array_equal(indices[order],np.arange(n*n//2))
    return raw[order,2:].reshape(n//2,n,-1)


def scatter(local,degree):
    # The leading indices run over cells. Add coincident continuous DoFs.
    m,n = local.shape[:2]
    result = np.zeros((m*degree+1,n*degree+1))
    for j in range(degree+1):
        for i in range(degree+1):
            result[j:j+degree*m:degree,i:i+degree*n:degree] += local[:,:,j,i]
    return result


def gradients(z,n,x,y):
    X, dX = r.basis(x)
    Y, dY = r.basis(y)
    def derivative(L,R):
        return n*np.einsum('abkij,iy,jx->kabxy',z,L,R,optimize=True)
    (xx,yx),(xy,yy) = derivative(Y,dX),derivative(dY,X)
    return xx,yy,xy+yx


def moments(x,edges):
    return np.maximum(0.,1.-np.abs((x[:,None]-.125)*edges/.75-np.arange(edges+1)))


@lru_cache(None)
def load(n,amplitude):
    r.amplitude = amplitude
    return r.weak_load(n,36,38).reshape(n//2,n,2,3,3)


class Trial:
    def __init__(self,case):
        self.case = case
        n,e,q,self.cut,_ = np.loadtxt(case/"case.txt",dtype=int)
        self.n,self.e,self.q = n,e,q
        self.amplitude = float((case/"amplitude").read_text()) if (case/"amplitude").exists() else 55.e6
        r.amplitude = self.amplitude
        self.step = .5*float((case/"band.prm").read_text().split("set Maximum time step = ")[1].split()[0])
        self.scale = self.step/r.h
        self.capacity = r.C/self.scale
        self.active = slice(n//8,7*n//8)
        self.band = slice(3*n//16,5*n//16)
        self.fields = cell_data(case,"fields",n)
        self.z = self.fields[:,:,:18].reshape(n//2,n,2,3,3)
        self.p = self.fields[:,:,18:22].reshape(n//2,n,2,2)
        self.columns = read(case,"columns")
        self.vertices = read(case,"vertices")
        self.stations = read(case,"stations")
        self.age = self.stations[:,2]
        self.returned = (case/"accepted.txt").exists()

    def sample(self,x):
        """Evaluate the free load, signed law and virgin shear at fresh points."""
        n = self.n
        y,w = r.gauss(4)
        indices = np.floor(n*x).astype(int)
        X,dX = r.basis(n*x-indices)
        Y,dY = r.basis(y)
        z = self.z[:,indices]
        shear = n*(np.einsum("axij,iy,jx->axy",z[:,:,0],dY,X)
                   +np.einsum("axij,iy,jx->axy",z[:,:,1],Y,dX))
        stress = r.G*shear
        free = self.capacity*np.mean(stress[self.band]@w,axis=0)
        age = np.interp(x,self.stations[:,0],self.age)
        if self.cut:
            v,f = r.signed(free,age,self.step,self.capacity)
        else:
            v,f = (moments(x,self.e)@self.vertices[:,:2]).T
        return free,v,f,stress[:n//16]

    def equilibrium(self):
        """Raw weak rows in ASPECT's scaled units and physical work in J/m."""
        n,q,e = self.n,self.q,self.e
        x,wx = r.gauss(q)
        y,wy = r.gauss(4)
        X,dX = r.basis(x)
        Y,dY = r.basis(y)
        xx,yy,gamma = gradients(self.z,n,x,y)
        div = xx+yy
        px,py = np.array([1-x,x]),np.array([1-y,y])
        pressure = np.einsum("abij,iy,jx->abxy",self.p,py,px)
        s,ds,age,b,C,v,f,end,slope = self.columns.T
        np.testing.assert_allclose(s,((np.arange(n)[self.active,None]+x)/n).ravel(),rtol=0,atol=3.e-15)
        np.testing.assert_allclose(ds,np.tile(wx/n,3*n//4),rtol=3.e-14)
        np.testing.assert_allclose(age,np.interp(s,self.stations[:,0],self.age),rtol=5.e-14)
        np.testing.assert_allclose(C,self.capacity,rtol=3.e-14)
        free = self.capacity*r.G*(gamma[self.band,self.active]@wy).mean(axis=0).ravel()
        force = np.zeros((n,q,1))
        force[self.active,:,0] = f.reshape(-1,q)
        fraction = np.zeros((n//2,n,1,1))
        fraction[self.band,self.active] = r.fraction
        stress = r.prestress/r.G+gamma
        shear = stress-fraction*(gamma-force/r.G)
        sxx = 2*(xx-div/3)-pressure
        syy = 2*(yy-div/3)-pressure

        def integrate(values,A,B):
            return np.einsum('abxy,iy,jx->abij',values,A*wy,B*wx,optimize=True)/n
        external = load(n,self.amplitude)*self.scale
        gx = integrate(sxx,Y,dX)+integrate(shear,dY,X)-external[:,:,0]
        gy = integrate(shear,Y,dX)+integrate(syy,dY,X)-external[:,:,1]
        free_rows = np.array([scatter(g,2)[1:-1,1:-1] for g in (gx,gy)])
        continuity = scatter(integrate(-div,py,px)/n,1)
        raw = (1-((r.G*stress-force)/r.strength)**2)[:n//16]
        action = np.einsum("abxy,x,y->ab",raw,wx*2*x*(1-x),wy*2*y*(1-y))/n**2
        phase = peak(action-self.fields[:n//16,:,22])*r.K
        power = np.sum(ds*f*v)
        slip = fraction*(gamma-force/r.G)
        work = 2*np.sum((slip*force)@wy@wx)/n**2
        sx,sw,parents,sb,sc,sv,sf = self.stations.T
        label_load,speed,reaction,_ = self.sample(sx)
        np.testing.assert_allclose(parents,r.incoming(sx),atol=2.e-14)
        np.testing.assert_allclose(sc,self.capacity,rtol=1.e-13)
        label_law = r.resistance(sv,parents,self.step)
        label_age = r.advance(sv,parents,2*self.step)
        age_error = np.nan
        if self.returned:
            age_error = peak(label_age-read(self.case,"ages").ravel())
        N = moments(s,e)
        M = .75/(6*e)*(np.diag([2]+[4]*(e-1)+[2])+np.diag(np.ones(e),1)+np.diag(np.ones(e),-1))
        vertex_v, vertex_f, vertex_slip = self.vertices.T
        inventory = 2*free-C*end
        if self.cut:
            checked_v,checked_f = r.signed(free,age,self.step,self.capacity)
            balance = peak(v+C*f-free)
            law = peak(f-r.resistance(v,age,self.step))
            end_moment = peak(inventory-2*v)
            representation = max(peak(M@vertex_v-N.T@(ds*v)),peak(M@vertex_f-N.T@(ds*f))/r.G)
        else:
            checked_v,checked_f = (N@self.vertices[:,:2]).T
            balance = peak(M@vertex_v+N.T@(ds*(C*f-free)))
            law = peak(M@vertex_f-moments(sx,e).T@(sw*label_law))
            end_moment = peak(N.T@(ds*inventory)-2*M@vertex_v)
            representation = peak(vertex_slip-2*self.step*vertex_v)
        # Endpoint M uses the doubled load on the first elastic step.
        end_field = np.zeros_like(force)
        end_field[self.active,:,0] = end.reshape(-1,q)
        end_shear = r.prestress/r.G+2*gamma-fraction*(2*gamma-end_field/r.G)
        end_momentum = np.array([scatter(g,2)[1:-1,1:-1] for g in
                                 (2*gx+integrate(end_shear-2*shear,dY,X),
                                  2*gy+integrate(end_shear-2*shear,Y,dX))])
        stress_error = strain_error = signed_error = total_error = np.nan
        if self.returned:
            native = cell_data(self.case,"state",n).reshape(n//2,n,q,4,4)
            stress_error = peak(native[...,0]-r.G*end_shear)
            strain_error = peak(native[...,1]-fraction*(2*gamma-end_field/r.G+r.prestress*(1+r.H)/r.G))
            signed_error = peak(native[...,2]-2*slip)
            total_error = peak(native[...,3]-2*np.abs(slip))
        return dict(case=self.case.name,accepted=int(self.returned),momentum=peak(free_rows),
                    continuity=peak(continuity),residual=np.hypot(np.linalg.norm(free_rows),np.linalg.norm(continuity)),
                    phase_J_m=phase,load_m_s=peak(free-b),balance=balance,law=law,
                    rate_m_s=peak(v-checked_v),reaction_Pa=peak(f-checked_f),vertex=representation,
                    end_inventory=end_moment,end_momentum=peak(end_momentum),
                    end_stress_Pa=stress_error,end_strain=strain_error,signed=signed_error,total=total_error,
                    label_b_m_s=peak(label_load-sb),label_rate_m_s=peak(speed-sv),
                    label_law_Pa=peak(sf-label_law),accepted_age_s=age_error,
                    area_J_m=work,quadrature_J_m=2*self.step*power,station_J_m=2*self.step*(sw@(sv*sf)),
                    external_J_m=2*r.G*np.sum(self.z*external))
