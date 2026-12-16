"""Independent Q2/Q1 spatial operator. All matrices use SI."""
import sys
from pathlib import Path
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy import sparse as sp
from scipy.sparse.linalg import splu
from scipy.linalg import cho_factor, cho_solve
from reversal import write

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/"stationary-cut-weakening"))
from history import Law, ref

G = 80.e9/3
m = 2*G*60000/85.e6**2
D = 1/1024
beta = lambda t: np.interp(t/D,[0,4,8,9,13],[0,.9,1,1,0])


def peak(x):
    return np.max(abs(x),initial=0.)


class Axis:
    def __init__(self,count,length,order):
        z,w = leggauss(order)
        h = length/count
        self.z, self.h = z,h
        self.w = np.tile(w*h/2,count)
        self.x = (np.arange(count)[:,None]*h+(z+1)*h/2).ravel()
        # Assemble disjoint element evaluation followed by node identification.
        def shared(values):
            cols = values.shape[1]
            index = (np.arange(count)[:,None]*(cols-1)+np.arange(cols)).ravel()
            gather = sp.csr_matrix((np.ones(len(index)),(np.arange(len(index)),index)))
            return sp.kron(sp.eye(count),values,format="csr")@gather
        self.u = shared(np.c_[.5*z*(z-1),1-z*z,.5*z*(z+1)])
        self.d = shared(np.c_[2*z-1,-4*z,2*z+1]/h)
        self.p = shared(np.c_[1-z,1+z]/2)
        self.phase = np.c_[(1-z)**2/4,(1-z*z)/2,(1+z)**2/4]
        self.gradient = np.c_[z-1,-2*z,1+z]/h


def gram(A,w,B):
    return A.T@sp.diags(w)@B


class Strip:
    def __init__(self,folder,nx,n):
        ny = 8*n
        self.nx,self.ny = nx,ny
        self.x,self.y = x,y = Axis(nx,1.,8),Axis(ny,.5,4)
        self.ds,self.dr = x.w,y.w
        self.w = np.kron(y.w,x.w)
        self.s,self.r = x.x-.5,y.x-.25
        with np.load(folder/f"{n}.npz") as data:
            self.T = float(data["T"])
            self.t,self.A,self.absolute = (np.asarray(data[key],float) for key in ("t","A","absolute"))
            self.travel = float(data["travel"])
            self.U = float(data["U"]) if "U" in data else self.dr@self.A
            self.phase,self.previous = [np.r_[d,d[::-1]].reshape(ny,3) for d in (data["D"],data["lower"])]
        phi = (self.phase@y.phase.T).astype(float).ravel()
        H = m*phi*(1+phi)/(1-phi)**2
        self.phi,self.F = phi,H/(1+H)
        self.c = self.dr@self.F/G
        upper = self.dr@H/G
        # Full box. Drop both displacement components on the entire wall.
        nodes = np.arange((2*ny+1)*(2*nx+1)).reshape(2*ny+1,-1)
        free = self.free = nodes[1:-1,1:-1].ravel()
        self.nv = len(free)
        def derivative(axis):
            dx = sp.kron(axis.u,x.d,format="csr")[:,free]
            dy = sp.kron(axis.d,x.u,format="csr")[:,free]
            return dx,dy,sp.hstack([dy,dx],format="csr")
        dx,dy,self.gamma = derivative(y)
        reference = self.w*np.repeat(self.t,len(self.s))/G
        normal = peak(dy.T@reference)
        strike = peak(dx.T@reference)
        assert max(normal,strike)<1.e-13

        # Check the full shear quadratic forms, including both cross blocks.
        y8 = Axis(ny,.5,8)
        dx8,dy8,g8 = derivative(y8)
        w8 = np.kron(y8.w,x.w)
        shear = gram(g8,w8,g8)
        error = peak((shear-gram(self.gamma,self.w,self.gamma)).data)/peak(shear.data)
        assert error<1.e-13 and min(self.w)>0
        # K0 = 2 eps:eps - 2/3 div^2. Absolute pressure is scaled by G.
        div = sp.hstack([dx8,dy8],format="csr")
        p = sp.kron(y8.p,x.p,format="csr")[:,1:]
        self.C = -gram(p,w8,div).tocsr()
        normal_stiffness = 2*sp.block_diag([gram(dx8,w8,dx8),gram(dy8,w8,dy8)])
        self.K0 = (normal_stiffness+shear-2/3*gram(div,w8,div)).tocsr()
        self.area_fraction = self.w*np.repeat(self.F,len(self.s))
        elastic = self.K0-gram(self.gamma,self.area_fraction,self.gamma)
        K = sp.bmat([[elastic,self.C.T],[self.C,None]],format="csc")
        values = sp.kron(y8.u,x.u,format="csr")[:,free]
        r = y8.x-.25
        body = 2.46e10*np.kron(r*np.exp(-.5*(r/.08)**2),np.exp(-.5*(self.s/.24)**2))
        self.load = np.zeros(K.shape[0])
        self.load[:len(free)] = values.T@(w8*body/G)

        self.B = sp.kron(sp.csr_matrix((self.dr*self.F)[None,:]),sp.eye(len(self.s)))@self.gamma
        P = self.B.T@sp.diags(self.ds/G)
        rhs = np.zeros((K.shape[0],1+len(self.s)))
        rhs[:,0] = self.load
        rhs[:2*len(free),1:] = P.toarray()
        factor = splu(K)
        responses = factor.solve(rhs)
        defect = peak(K@responses-rhs)
        self.unit,self.feedback = responses[:,0],responses[:,1:]
        self.S = self.c*np.eye(len(self.s))+self.B@self.feedback[:2*len(free)]
        self.root = np.sqrt(self.ds)
        symmetric = self.root[:,None]*self.S/self.root[None,:]
        largest = max(np.linalg.eigvalsh(symmetric))
        assert peak(symmetric-symmetric.T)<upper*1.e-10 and largest<=upper*(1+1.e-10)
        assert .7e12*upper<1
        self.factor = cho_factor(symmetric)
        self.J = self.solve(self.B@self.unit[:2*len(free)])
        self.report = dict(nx=nx,ny=ny,normal_m=normal,strike_m=strike,gram_relative=error,
                           c_m_Pa=self.c,upper_m_Pa=upper,bound=.7e12*upper,max_eigen_m_Pa=largest,
                           locked_MPa=peak(self.J)*1.e-6,solve_residual=defect,offset_m=self.U+.5*self.T/G)

    def solve(self,right):
        return cho_solve(self.factor,self.root*right)/self.root

    def steps(self,a,times,hold=False):
        # The signed law uses micrometres and MPa. Solve S(f-drive)+hV=0
        # in displacement units. No inverse of the local resistance slope.
        law = Law(a)
        age = np.ones_like(self.s)
        f,slip,travel,work = np.zeros((4,len(self.s)))
        S = self.S*1.e12
        for start,end in zip(times,times[1:]):
            h = (end-start)/2
            load = 0 if hold else beta(end)
            drive = f if hold else f+.5e-6*self.J*(load-beta(start))
            z = np.arcsinh(law.inverse(drive,age+h)/law.scale)
            for it in range(32):
                fm,v,df,dv = law.midpoint(z,age,h)
                error = S@(fm-drive)+h*v
                if peak(error)<2.e-12:
                    break
                z -= np.linalg.solve(S*df[None,:]+np.diag(h*dv),error)
            else:
                raise ArithmeticError((a,start,peak(error)))
            assert min(v*fm)>=0
            mid_age = ref.age(v,age,h)
            age = ref.age(v,age,2*h)
            f = 2*fm-f
            slip = slip+2*h*v
            travel = travel+2*h*abs(v)
            work = work+2*h*fm*v
            yield dict(fm=fm,v=v,f=f,age=age,mid_age=mid_age,slip=slip,travel=travel,work=work,
                       ve=law.inverse(f,age),load=load,defect=peak(error))


if __name__=="__main__":
    input_dir,out = map(Path,sys.argv[1:])
    operators = []
    table = []
    for nx,n in [(8,4),(16,8),(8,8),(16,4)]:
        op = Strip(input_dir,nx,n)
        print(op.report, flush=True)
        operators.append(op.report)
        write(out/"operators.csv",operators)
        for a in [.0137,.009]:
            for split in [4,8,16,32,64]:
                times = D*np.arange(13*split+1)/split
                steps = list(op.steps(a,times))
                last = steps[-1]
                table.append(dict(nx=nx,ny=n*8,a=a,split=split,work_J_m=op.ds@last["work"],
                    slip_um=peak(last["slip"]),travel_um=peak(last["travel"]),age_s=min(last["age"]),
                    peak_mid_um_s=max(peak(x["v"]) for x in steps),peak_end_um_s=max(peak(x["ve"]) for x in steps),
                    defect_um=max(x["defect"] for x in steps)))
            write(out/"reduced.csv",table)
