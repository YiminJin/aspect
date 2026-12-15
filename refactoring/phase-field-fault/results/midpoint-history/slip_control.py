"""Elastic local model. Midpoint equilibrium and the constrained phase solve."""
from pathlib import Path
import sys
import numpy as np
from scipy import sparse
from numpy.polynomial.legendre import leggauss

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"cohesive-section"))
from equilibrium import Section, basis, G, compliance, slope, check, precision, save
from paths import read
from newton import step
from measure import energy

L = .5
mm = precision(.001)


def frozen(x):
    x.setflags(write=False)
    return x


class Slab:
    def __init__(self,folder,name,space):
        self.s,self.u,self.fields = read(folder,name)
        self.space = space
        self.name = name
        self.host = L-8*self.s.ell
        self.xi,w = leggauss(self.s.order)
        self.w = w/2
        self.N = basis((1+self.xi)/2)
        self.failures = []

    def guess(self,u):
        j = np.searchsorted(self.u,u)
        if self.u[j]==u:
            return self.fields[j].copy()
        f = (u-self.u[j-1])/(self.u[j]-self.u[j-1])
        return (1-f)*self.fields[j-1]+f*self.fields[j]

    def strain(self,H):
        """Unit effective traction. Return p=local stress and the affine strain factors."""
        if self.space=="uniform":
            return np.ones_like(H),None
        # Each Q2 derivative spans 1,xi. The cell stress moments must be 1,0.
        K = 1/(1+H.reshape(-1,self.s.order))
        a,b,c = (K@(self.w*self.xi**i) for i in range(3))
        det = a*c-b*b
        inverse = (c/det,-b/det,a/det)
        constant,linear,_ = inverse
        p = K*(constant[:,None]+linear[:,None]*self.xi)
        return p.ravel(),inverse

    def derivative(self,d,H,p,inverse):
        """Cell derivative of H' p² with respect to all three local coefficients."""
        scaling = slope(d,self.s.m)
        local = 6*self.s.m*(1+d)/(1-d)**4*p*p
        if self.space=="uniform":
            return self.s.N.T@sparse.diags(np.asarray(local*self.s.weights,float))@self.s.N
        # Differentiate the two equilibrium moments before the global slip constraint.
        a,b,c = inverse
        K = 1/(1+H)
        loss = (p*K*scaling)[:,None]*self.N[np.arange(len(d))%self.s.order]
        moments = loss.reshape(-1,self.s.order,3)
        m0,m1 = (np.sum(moments*w[None,:,None],axis=1) for w in (self.w,self.w*self.xi))
        dc = (a[:,None]*m0+b[:,None]*m1)[:,None,:]
        ds = (b[:,None]*m0+c[:,None]*m1)[:,None,:]
        change = K[:,None]*(dc+ds*self.xi[None,:,None]).reshape(-1,3)-loss
        coefficients = (local.reshape(-1,self.s.order,1)*self.N+
                        (2*scaling*p)[:,None].reshape(-1,self.s.order,1)*change.reshape(-1,self.s.order,3))
        blocks = self.N.T@(self.s.dz*self.w[None,:,None]*coefficients)
        n = self.s.cells
        return sparse.bsr_matrix((np.asarray(blocks,float),np.arange(n),np.arange(n+1)),
                                 shape=(3*n,3*n))

    def evaluate(self,D,target,mode="slip",tangent=False):
        s = self.s
        d = s.P@D
        H = compliance(d,s.m)
        p,inverse = self.strain(H)
        # Effective compliance equals the additional extension of the discrete slab.
        J = s.weights@(H*p)
        denominator = J+(L if mode=="wall" else 0.)
        reaction = G*target/denominator
        t = reaction*p
        a = H*t/G
        drive = slope(d,s.m)*t**2/(2*G)
        surface = s.Kf*(s.mass+s.stiffness@D[s.ids])
        R = surface-s.N.T@(s.weights*drive)
        result = dict(D=D,t=t,a=a,T=reaction,H=H,p=p,J=J,Y=drive,R=R,surface=surface)
        if tangent:
            # J' = integral H' p² N. The final rank-one term differentiates reaction.
            b = s.P.T@(s.weights*slope(d,s.m)*p*p)
            local = self.derivative(d,H,p,inverse)
            result["fixed"] = s.Kf*s.K-float(reaction**2/(2*G))*(s.fold.T@local@s.fold)
            result["coupling"] = np.asarray(b*reaction/np.sqrt(G*denominator),float)
        return result

    def solve(self,lower,target,mode,initial,label):
        s = self.s
        upper = np.ones_like(lower) if label=="initial" else (1+lower)/2
        D = np.clip(initial,lower,upper)
        D[0] = 0.
        trace = []
        for it in range(60):
            state = self.evaluate(D,target,mode)
            test = obstacle(s,state,lower,upper)
            trace.append(dict(label=label,target=target,iteration=it,**test))
            if test["kkt"]<5.e-10 and test["free"]<1.e-10 and test["wrong"]<1.e-10:
                assert (D<upper).all()
                return state,dict(iteration=it,**test)
            linear = self.evaluate(D,target,mode,True)
            residual = s.fold.T@state["R"]
            trial = D-residual*s.dz/(8*s.Kf*s.ell**2)
            free = (trial>lower)&(trial<upper)
            free[0] = False
            prescribed = np.where(free,0.,np.clip(trial,lower,upper)-D)
            prescribed[0] = 0.
            if not free.any():
                break
            correction = step(linear,residual,free,prescribed)
            D = np.clip(D+correction,lower,upper)
        self.failures.extend(trace)
        raise ArithmeticError(trace[-1])


def obstacle(s,state,lower,upper=None):
    D,R = state["D"][s.ids],state["R"]
    lo = lower[s.ids]
    hi = (1+lo)/2 if upper is None else upper[s.ids]
    assert np.all((lo<=D)&(D<=hi))
    free = (D>lo)&(D<hi)
    gradient = D-np.clip(D-R/(s.Kf*s.mass),lo,hi)
    gradient[[0,-1]] = 0.
    violation = np.where(D==hi,R,np.where(D==lo,-R,0.))
    violation[[0,-1]] = 0.
    i = np.argmax(abs(gradient))
    return dict(kkt=abs(gradient[i]),row=i,residual=R[i],free=np.max(abs(R[free]),initial=0.),
                wrong=np.max(violation),lowest=R[1:-1].min(),peak=state["D"].max(),
                obstacle=2*R@(D-lo))


def directions(slab):
    D = slab.guess(2.9)
    results = []
    for mode in ("slip","wall"):
        target = 2.9*mm
        st = slab.evaluate(D,target,mode,True)
        for wave in (1.,33.):
            v = D*(1-D)*(1+.3*np.cos(wave*slab.s.control_x))
            b = st["coupling"]
            fixed = st["fixed"]@v
            action = fixed+b*(b@v)
            for eps in (1.e-3,1.e-4,1.e-5,1.e-6):
                r1,r2 = [slab.evaluate(D+sign*eps*v,target,mode)["R"] for sign in (-1,1)]
                fd = slab.s.fold.T@(r2-r1)/(2*eps)
                results.append(dict(space=slab.space,mode=mode,wave=wave,eps=eps,
                                    error=max(abs(action-fd)),fixed_error=max(abs(fixed-fd)),
                                    scale=max(abs(action))))
    return results


if __name__=="__main__":
    rows = []
    for space in ("uniform","Q2"):
        rows.extend(directions(Slab(Path(sys.argv[1]),"base-128",space)))
    save(Path(sys.argv[2]),"actions",rows)
    for row in rows:
        if row["eps"]==1.e-5:
            assert row["error"]<1.e-10+1.e-9*row["scale"]<row["fixed_error"],row
