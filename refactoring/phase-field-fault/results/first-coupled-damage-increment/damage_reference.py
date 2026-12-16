"""Independent SI reference with explicit station multipliers and mixed rows."""
from dataclasses import dataclass
from pathlib import Path
import sys
import time

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent/"overnight-matched-sliding"))
from mixed import D, G, Strip, peak
from obstacle import Obstacle, density, ell, penalty
from reversal import write

duration = D/16
last_load = .9/64
wide = np.longdouble
modulus = wide(80.e9)/3
magnitude = 2*modulus*density/85.e6**2
direct_effect = {"locked":0.,"hold":.009,"hold_strength":.0137,"strength":.0137,"weak":.009}


def bernstein(z, width):
    """Value and physical derivative at abscissae on [-1,1]."""
    z = np.asarray(z)
    return (np.stack(((1-z)**2, 2*(1-z*z), (1+z)**2), axis=-1)/4,
            np.stack((z-1, -2*z, z+1), axis=-1)/width)


def surface(op):
    """Build the 2D volume and the two-cell face variations by local testing."""
    nx, ny = op.nx, op.ny
    cells = np.arange(nx*ny).reshape(ny,nx)
    shapes = lambda y,x: np.kron(y,x)
    x,y = op.x,op.y
    X,dX = bernstein(x.z,x.h)
    Y,dY = bernstein(y.z,y.h)
    volume = shapes(Y,X)
    area = np.outer(y.w[:4],x.w[:8]).ravel()
    K = sum(grad.T@(area[:,None]*grad) for grad in (shapes(dY,X),shapes(Y,dX)))
    matrix = sparse.kron(sparse.eye(nx*ny),K,format="csr")
    for axis,parallel,width,weights in [(0,X,y.h,x.w[:8]),(1,Y,x.h,y.w[:4])]:
        traces,gradients = bernstein([1.,-1.],width)
        def face(shape):
            return shapes(shape,parallel) if axis==0 else shapes(parallel,shape)
        jump = np.column_stack([face(traces[0]),-face(traces[1])])
        flux = np.column_stack([face(gradients[0]),face(gradients[1])])/2
        consistency = jump.T@(weights[:,None]*flux)
        block = penalty/width*jump.T@(weights[:,None]*jump)-consistency-consistency.T
        minus = np.take(cells,np.arange(cells.shape[axis]-1),axis=axis).ravel()
        plus = minus+(nx if axis==0 else 1)
        face_cells = np.column_stack([minus,plus])
        dofs = (9*face_cells[:,:,None]+np.arange(9)).reshape(-1,18)
        matrix += sparse.coo_matrix((np.tile(block.ravel(),len(dofs)),
                                     (np.repeat(dofs,18,axis=1).ravel(),np.tile(dofs,(1,18)).ravel())),
                                    shape=matrix.shape).tocsr()
    # Cell-local quadrature order to physical y, x order.
    order = np.arange(nx*ny*32).reshape(ny,nx,4,8).transpose(0,2,1,3).ravel()
    N = sparse.kron(sparse.eye(nx*ny),volume,format="csr")[order]
    return N,2*density*ell**2*matrix


def age(theta,rate,elapsed):
    x = abs(rate)*elapsed*1.e6
    return theta*np.exp(-x)+elapsed*np.divide(-np.expm1(-x),x,out=np.ones_like(x),where=x!=0)


def inverse(a,f,parent,elapsed):
    """Invert the aged asinh law on the low-speed branch of this experiment."""
    alpha = 70.e6*a
    eta = 4203173.4
    def scale(theta):
        return 2.e-6*np.exp(-(.75+.010*np.log(theta))/a)
    v = scale(parent+elapsed)*np.sinh(f/alpha)
    for _ in range(12):
        theta = age(parent,v,elapsed)
        z = elapsed*abs(v)*1.e6
        center = scale(theta)
        dlog = ((parent*(1-z)+elapsed)*np.exp(-z)-theta)/theta
        slope = eta+(alpha+70.e6*.010*dlog)/np.hypot(v,center)
        assert min(slope)>0 and min(theta)>0
        error = alpha*np.arcsinh(v/center)+eta*v-f
        if peak(error)<1.e-8:
            return v,slope
        v = v-error/slope
    raise ArithmeticError("Aged friction inversion failed")


@dataclass
class State:
    x: np.ndarray               # total u relative to transfer, p/G, f/G
    b: np.ndarray               # increment relative to wide donor
    age: np.ndarray
    slip: np.ndarray            # added only, m
    travel: np.ndarray
    absolute: np.ndarray        # added native variation
    load: float = 0.


class Problem:
    station_rate = staticmethod(inverse)

    def __init__(self,folder,nx,n):
        self.op = op = Strip(folder,nx,n)
        self.ns = len(op.ds)
        self.nu = 2*op.nv
        self.scale = density*op.x.h*op.y.h/9
        self.tol = 1.e-10*op.x.h/3
        self.N,self.L = surface(op)
        self.initial = np.broadcast_to(op.phase[:,None,:,None],(op.ny,nx,3,3)).copy().ravel()
        self.admissible = np.ones((op.ny,nx,3,3),bool)
        self.admissible[0,:,0,:] = self.admissible[-1,:,2,:] = False
        self.admissible = self.admissible.ravel()
        # The constant-in-x reference has no x gradient or face jump.
        # Apply the full SIPG matrix only to increments to avoid losing
        # the incoming wide face jumps in an assembled matrix product.
        self.obs = Obstacle(op)
        self.surface0 = np.broadcast_to(self.obs.surface[:,None,:,None],(op.ny,nx,3,3)).ravel()*op.x.h/3
        with np.load(folder/f"{n}.npz") as donor:
            self.t0,self.A0 = [np.repeat(donor[key].astype(wide),self.ns) for key in ("t","A")]
        self.z0 = self.t0/modulus+self.A0
        self.d0 = self.N@self.initial
        self.H0 = self.H(self.d0)
        assert peak(self.H0*self.t0/modulus-self.A0)<1.e-17
        self.K = sparse.bmat([[op.K0,op.C.T,None],[op.C,None,None],
                              [None,None,sparse.csr_matrix((self.ns,self.ns))]],format="csr")
        repeat = sparse.kron(np.ones((len(op.dr),1)),sparse.eye(self.ns))
        self.B = sparse.hstack([op.gamma,sparse.csr_matrix((len(op.w),op.C.shape[0])),-repeat],format="csr")
        self.initial_load = np.zeros(self.K.shape[0])
        self.initial_load[:self.nu] = op.gamma.T@(op.w*self.t0/modulus)
        self.load = np.r_[op.load,np.zeros(self.ns)]
        self.wall = self.K.shape[0]

    def parent(self):
        return State(np.zeros(self.wall),np.zeros(len(self.initial)),np.ones(self.ns),
                     np.zeros(self.ns),np.zeros(self.ns),np.zeros(len(self.d0),wide))

    @staticmethod
    def H(d):
        return magnitude*d*(1+d)/(1-d)**2

    def integrate(self,field):
        return self.op.dr@field.reshape(-1,self.ns)

    def local(self,x,b):
        d = self.d0+self.N@b
        if np.max(self.initial+b)>=1:
            raise ValueError("Singular damage")
        H = self.H(d)
        F = H/(1+H)
        y = self.z0+self.B@x
        A = F*y
        tau = modulus*y/(1+H)
        Hp = magnitude*(1+3*d)/(1-d)**3
        Hpp = 6*magnitude*(1+d)/(1-d)**4
        return H,F,y,A,tau,Hp,Hpp

    def rows(self,x,b,load,old,a,h,prescribed):
        H,F,y,A,tau,Hp,Hpp = self.local(x,b)
        f = G*x[-self.ns:]
        if h and a:
            speed,rho = self.station_rate(a,f,old.age,h)
            delta = old.slip+h*speed
            derivative = G*h/rho
        else:
            speed = derivative = np.zeros(self.ns)
            delta = prescribed
        w = self.op.w
        residual = self.K@x+self.initial_load-load*self.load-self.B.T@(w*(A-self.A0))
        residual[-self.ns:] -= self.op.ds*delta
        phase = self.surface0+self.L@b-self.N.T@(w*Hp*tau*tau/(2*modulus))
        assert min(self.integrate(F))>0
        if a and a<=.010:
            assert max(self.integrate(H))*7.e11/modulus<1
        return residual,phase,speed,(F,Hp/(1+H)**2*y,(Hpp-2*Hp**2/(1+H))*y*y/(2*(1+H)**2),derivative)

    def tangent(self,values,free):
        F,cross,drive,derivative = values
        def weighted(left,value,right):
            return left.T@sparse.diags(np.asarray(self.op.w*value,float))@right
        K = self.K-weighted(self.B,F,self.B)
        if derivative.any():
            K -= sparse.diags(np.r_[np.zeros(self.wall-self.ns),self.op.ds*derivative])
        if not free.any():
            return K.tocsc()
        N = self.N[:,free]
        coupling = -weighted(self.B,cross,N)
        hessian = self.L[free][:,free]/G-weighted(N,drive,N)
        return sparse.bmat([[K,coupling],[coupling.T,hessian]],format="csc")

    def ordering(self,free):
        # Sweep the short side of the strip, delaying the dense station border.
        nx,ny = self.op.nx,self.op.ny
        yu = np.repeat(np.arange(1,2*ny),2*nx-1)
        yp = np.repeat(2*np.arange(ny+1),nx+1)[1:]
        yd = np.repeat(2*np.arange(ny)+1,nx*9)[free]
        return np.argsort(np.r_[yu,yu,yp,np.full(self.ns,2*ny+1),yd],kind="stable")

    def correction(self,values,free,rhs):
        matrix = self.tangent(values,free)
        order = self.ordering(free)
        factor = splu(matrix[order][:,order],permc_spec="NATURAL",diag_pivot_thresh=.001)
        update = np.empty_like(rhs)
        update[order] = factor.solve(rhs[order])
        # A bottom-wall continuity row on the fine mesh is sensitive
        # to pivot ordering. Refine with the full unpermuted mixed defect.
        defect = np.asarray(rhs-matrix@update.astype(wide),float)
        update[order] += factor.solve(defect[order])
        assert peak(matrix@update-rhs)<1.e-16
        return update

    def solve(self,old,load,lower,a=0.,h=0.,prescribed=None,frozen=False,guess=None):
        x,b = (old.x.copy(),lower.copy()) if guess is None else guess
        if prescribed is None:
            prescribed = old.slip
        count = 0
        for iteration in range(30):
            rm,rd,speed,tangent = self.rows(x,b,load,old,a,h,prescribed)
            free = self.admissible & ((b>lower)|(rd < -self.tol))
            violations = np.where(b>lower,abs(rd),np.maximum(0,-rd))
            if peak(rm)<2.e-18 and (frozen or peak(violations[self.admissible])<self.tol):
                return x,b,speed,count
            # Solve with the obstacle as equality on the retained rows.
            # If a proposal crosses a lower bound, change the equality
            # set and solve again before evaluating any physical state.
            if frozen:
                free[:] = False
            while True:
                fixed = np.where(free,0.,lower-b)
                if np.any(fixed):
                    rm,rd,speed,tangent = self.rows(x,b+fixed,load,old,a,h,prescribed)
                rhs = np.asarray(-np.r_[rm,rd[free]/G],float)
                correction = self.correction(tangent,free,rhs)
                count += 1
                proposal = lower.copy()
                proposal[free] = b[free]+correction[self.wall:]
                crossing = proposal<lower
                if not np.any(crossing):
                    break
                free[crossing] = False
            b = proposal
            x += correction[:self.wall]
        raise ArithmeticError((load,peak(rm),peak(violations[self.admissible])))

    def fields(self,x,b):
        H,F,y,A,tau,Hp,_ = self.local(x,b)
        force = np.tile(G*x[-self.ns:],len(self.op.dr))
        t = tau+force
        gamma = self.op.gamma@x[:self.nu]
        w = self.op.w
        dA = A-self.A0
        bulk = G/2*x@(self.K@x)-G*x[self.nu:-self.ns]@(self.op.C@x[:self.nu])
        bulk += w@(self.t0*(gamma-dA)+.5*G*(dA*dA-2*gamma*dA))
        spring = w@(H*tau*tau-self.H0*self.t0**2)/(2*modulus)
        gamma_energy = b@(self.surface0+.5*(self.L@b))
        return dict(H=H,A=A,t=t,tau=tau,bulk=bulk,spring=spring,surface=gamma_energy,
                    energy=bulk+spring+gamma_energy)

    def frozen_check(self):
        old = self.parent()
        x,b,_,_=self.solve(old,last_load,old.b,frozen=True)
        f = x[-self.ns:]*G
        rd = self.rows(x,b,last_load,old,0.,0.,old.slip)[1]
        state = self.fields(x,b)
        _,area = self.obs.rows(state["t"].reshape(-1,self.ns),f)
        compare = rd.reshape(self.op.ny,self.op.nx,3,3).transpose(0,2,1,3).reshape(area.shape)
        assert peak(compare-area)<self.tol and peak(f-last_load*self.op.J)<1.e-4
        return x,state,rd

def filename(nx,mode,parts):
    return f"{nx}-{mode}-{parts}"


def path(problem,mode,parts,folder):
    """Write a physical snapshot after each private stage for external checks."""
    start = time.perf_counter()
    a = direct_effect[mode]
    old = problem.parent()
    dt = duration/parts
    snapshots = []
    corrections = 0
    s = problem
    def record(x,b,rate,theta,du,absolute,load,h):
        state = s.fields(x,b)
        rows = s.rows(x,b,load,old,a,h,old.slip+du)[1]
        snapshots.append(np.hstack([x[:-s.ns],b,rows,G*x[-s.ns:],rate,theta,
                                    old.slip+du,old.travel+abs(du),state["t"],state["A"],absolute]))
        return state["A"]

    previous_A = s.A0
    for k in range(1,parts+1):
        load = 0 if mode.startswith("hold") else last_load*k/parts
        if a:
            half = (load+old.load)/2
            xm,bm,v,count = s.solve(old,half,old.b,a,dt/2)
            corrections += count
            mid_A = s.local(xm,bm)[3]
            variation = old.absolute+abs(mid_A-previous_A)
            record(xm,bm,v,age(old.age,v,dt/2),v*dt/2,variation,half,dt/2)
        else:
            bm,mid_A,variation = old.b,previous_A,old.absolute
            v = np.zeros(s.ns)
        x,b,_,count = s.solve(old,load,bm,a,prescribed=old.slip+dt*v)
        corrections += count
        endpoint = s.local(x,b)[3]
        variation = variation+abs(endpoint-mid_A)
        theta = age(old.age,v,dt) if a else old.age
        diagnostic = inverse(a,G*x[-s.ns:],theta,0.)[0] if a else v
        record(x,b,diagnostic,theta,dt*v,variation,load,0.)
        old = State(x,b,theta,old.slip+dt*v,old.travel+dt*abs(v),variation,load)
        previous_A = endpoint
    np.asarray(snapshots,dtype=float).tofile(folder/(filename(s.op.nx,mode,parts)+".bin"))
    return dict(nx=s.op.nx,mode=mode,parts=parts,stages=len(snapshots),corrections=corrections,
                peak_b=max(old.b),peak_rate=peak(v),seconds=time.perf_counter()-start)


def main(root,nx,modes,parts):
    folder = root/"reference"
    folder.mkdir(exist_ok=True)
    problem = Problem(root/"input",nx,nx//2)
    x,fields,rd = problem.frozen_check()
    np.savez(folder/f"frozen{nx}",x=x,rows=rd,energy=fields["energy"])
    print("Original scaled rows",nx,min(rd[problem.admissible])/problem.scale,
          sum(rd[problem.admissible]<-1.e-6*problem.scale),flush=True)
    records = []
    for mode in modes:
        for count in ([1] if mode.startswith("hold") else parts):
            result = path(problem,mode,count,folder)
            print(result,flush=True)
            records.append(result)
            write(folder/f"cost{nx}-{modes[0]}.csv",records)


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("nx",type=int,choices=[8,16])
    parser.add_argument("--modes",nargs="+",choices=list(direct_effect),default=list(direct_effect))
    parser.add_argument("--parts",nargs="+",type=int,default=[1,2,4,8])
    settings = parser.parse_args()
    main(settings.root,settings.nx,settings.modes,settings.parts)
