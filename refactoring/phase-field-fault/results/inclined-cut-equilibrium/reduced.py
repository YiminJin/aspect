"""Independent elimination in micrometres, MPa, seconds and J/m.

Only the old point geometry and scalar friction functions are imported.
There is no dependency on the optional author's script or any FE export.
"""
import csv
from dataclasses import dataclass
from pathlib import Path
import sys
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu
from scipy.linalg import cho_factor, cho_solve

results = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(results/"inclined-cut-operator"),str(results/"normal-cut-label-history/time")]
from geometry import Band, events, panels, normal, gamma, indices, gradients, nodes, gauss, basis
from section import age, midpoint, inverse, r, scale

D = .5/512
knots = D*np.array([0,4,8,9,13])
band = Band(16,30)
F = r.fraction
k = 1.e12/r.G
c = k*F*.125
nv = 2*len(nodes(band))
size = nv+17**2


def beta(time):
    return 24600*np.interp(time,knots,[0,.9,1,1,0])


def peak(values):
    return np.max(np.abs(values))


def table(file,rows):
    with file.open("w") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key:format(v,".14g") if isinstance(v,float) else v for key,v in row.items()})


def mesh():
    cells = np.arange(256)
    x,y = nodes(band).T
    free = np.r_[((x>0)&(x<1)&(y>0)&(y<1)).repeat(2), np.arange(289)>0]
    q2 = indices(band,cells)
    q1 = nv+(cells%16+(cells//16)*17)[:,None]+[0,1,17,18]
    return np.c_[2*q2,2*q2+1,q1],free


def intact(ids):
    # Complete affine cells. Q3 integrates the polynomial stiffness exactly.
    x,w = gauss(3)
    grid = np.stack(np.meshgrid(x,x),axis=-1).reshape(-1,2)
    dx,dy = gradients(band,np.zeros(len(grid),int),grid/16)
    a,b = grid.T
    p = np.column_stack([(1-a)*(1-b),a*(1-b),(1-a)*b,a*b])
    zero = np.zeros_like(dx)
    xx,yy,shear = np.c_[dx,zero],np.c_[zero,dy],np.c_[dy,dx]
    div = xx+yy
    area = np.outer(w,w).ravel()/256
    def gram(left,right):
        return left.T@(area[:,None]*right)
    K = 2*(gram(xx,xx)+gram(yy,yy)-gram(div,div)/3)+gram(shear,shear)
    Q = -gram(p,div)
    local = np.block([[K,Q.T],[Q,np.zeros((4,4))]])
    rows = np.repeat(ids,22,axis=1).ravel()
    cols = np.tile(ids,22).ravel()
    return coo_matrix((np.tile(local.ravel(),256),(rows,cols)),shape=(size,size)).tocsc()


def forcing(ids,q=8):
    x,w = gauss(q)
    X,Y = np.meshgrid(x,x)
    a,b = basis(X.ravel())[0],basis(Y.ravel())[0]
    value = (b[:,:,None]*a[:,None,:]).reshape(q*q,9)
    offsets = np.c_[X.ravel(),Y.ravel()]
    cells = np.arange(256)
    xy = (np.c_[cells%16,cells//16][:,None,:]+offsets)/16
    s,normal_distance = np.moveaxis((xy-band.origin)@band.frame.T,-1,0)
    density = normal_distance*np.exp(-.5*((normal_distance/.08)**2+(s/.24)**2))
    weights = np.outer(w,w).ravel()/256
    tested = k*((density*weights)@value)
    local = np.hstack([t*tested for t in band.frame[0]])
    return np.bincount(ids[:,:18].ravel(),weights=local.ravel(),minlength=size)


@dataclass
class State:
    t: float
    traction: np.ndarray
    theta: np.ndarray
    slip: np.ndarray
    travel: np.ndarray
    work: float
    offset: np.ndarray


@dataclass
class Return:
    end: State
    v: np.ndarray
    f: np.ndarray
    residual: float


class System:
    def __init__(self,order):
        self.ids,self.free = mesh()
        free = self.free
        self.s,self.ds = panels(events(band),order)
        self.ray,self.cell,self.xy,self.dr = normal(band,self.s)
        xy,cell,ray = self.xy,self.cell,self.ray
        columns = self.ids[cell,:18]
        rows = np.repeat(np.arange(len(ray)),18)
        self.strain = coo_matrix((gamma(band,cell,xy).ravel(),(rows,columns.ravel())),
                                 shape=(len(ray),size)).tocsr()[:,free]
        self.integral = coo_matrix((self.dr,(ray,np.arange(len(ray)))),
                                   shape=(len(self.s),len(ray))).tocsr()
        self.B = F*(self.integral@self.strain)
        self.shear = self.strain.T@diags(F*self.dr*self.ds[ray])@self.strain
        self.K0 = intact(self.ids)[free][:,free]
        self.K = (self.K0-self.shear).tocsc()
        self.l = forcing(self.ids)[free]
        self.column = k*self.B.T@diags(self.ds)
        self.factor = splu(self.K)
        self.unit = self.factor.solve(self.l)
        self.response = self.factor.solve(self.column.toarray())
        self.L = self.B@self.unit
        self.S = self.B@self.response+c*np.eye(len(self.s))
        weighted = self.ds[:,None]*self.S
        self.asymmetry = peak(weighted-weighted.T)
        assert self.asymmetry<1.e-14
        self.cholesky = cho_factor(weighted)

    def initial(self):
        zero = np.zeros_like(self.s)
        return State(0.,zero,r.incoming(self.s+.5),zero,zero,0.,np.zeros_like(self.unit))

    def fields(self,p):
        return beta(p.t)*self.unit-self.response@p.traction+p.offset

    def correction(self,x,f):
        return self.column@f-self.shear@x

    def trial(self,p,end,mid_offset=None):
        """Optionally include measured free-row residuals as K inverse times
        a known perturbation of the applied load, with no state fitting.
        """
        h = (end-p.t)/2
        assert h>0 and end<=knots[knots>p.t][0]+1.e-16
        mid_offset = np.zeros_like(p.offset) if mid_offset is None else mid_offset
        rhs = self.L*(beta(p.t+h)-beta(p.t))+self.B@(mid_offset-p.offset)
        guess = p.traction+cho_solve(self.cholesky,self.ds*rhs)
        x = np.arcsinh(inverse(guess,p.theta+h)[0]/scale)

        def evaluate(argument):
            f,v,df,dv = midpoint(argument,p.theta,h)
            error = self.S@(f-p.traction)+h*v-rhs
            return f,v,error,df,dv

        for _ in range(70):
            f,v,error,df,dv = evaluate(x)
            if peak(error)<1.e-11:
                break
            tangent = self.S*df+np.diag(h*dv)
            direction = np.linalg.solve(tangent,error)
            for j in range(30):
                test = x-direction*2.**(-j)
                if peak(test)<100 and np.linalg.norm(evaluate(test)[2])<np.linalg.norm(error):
                    x = test
                    break
            else:
                raise ArithmeticError("Reduced descent failed")
        else:
            raise ArithmeticError("Reduced correction limit")
        delta = 2*h*v
        state = State(end,2*f-p.traction,age(v,p.theta,2*h),p.slip+delta,
                      p.travel+abs(delta),p.work+self.ds@(f*delta),2*mid_offset-p.offset)
        return Return(state,v,f,peak(error))


def adaptive(m,cap=.25,limit=D):
    p = m.initial()
    dt = limit
    result = []
    while p.t<knots[-1]:
        end = min(p.t+dt,knots[knots>p.t][0])
        trial = m.trial(p,end)
        ratio = (end-p.t)*peak(trial.v)
        dt = min(limit,(end-p.t)*np.clip(.85*cap/ratio if ratio else 1.35,.1,1.35))
        result.append(dict(start=p.t,dt=end-p.t,end=end,peak=ratio,take=int(ratio<=cap),
                           work=trial.end.work,slip=peak(trial.end.slip),residual=trial.residual))
        if ratio<=cap:
            p = trial.end
        assert len(result)<4096
    return result


def fixed(m,times,split):
    p = m.initial()
    saved = []
    residual,ratio = 0.,0.
    for t in times:
        for end in np.linspace(p.t,t,split+1)[1:]:
            trial = m.trial(p,end)
            residual = max(residual,trial.residual)
            ratio = max(ratio,peak(trial.v)*(end-p.t))
            p = trial.end
        saved.append(p)
    return saved,np.array([m.fields(a) for a in saved]),ratio,residual


def refinement(root):
    out = root/"measure"
    log = np.loadtxt(root/"serial/decisions.txt")
    times = log[log[:,-1]==0,3]
    m = System(8)
    free = adaptive(m)
    # The clock is independently predicted. Compare decisions here and
    # use the actual times below to avoid mixing in a clock difference.
    assert len(free)==len(log)
    for a,row in zip(free,log):
        assert a["take"]==1-row[-1]
        assert abs(a["peak"]-row[6])<1.e-7 and abs(a["end"]-row[3])<1.e-10
    table(out/"clock.csv",free)
    samples = []
    for cap,divisor in [(.25,1),(.10,1),(.25,4),(.25,8)]:
        trials = free if (cap,divisor)==(.25,1) else adaptive(m,cap,D/divisor)
        taken = [a for a in trials if a["take"]]
        samples.append(dict(cap=cap,ceiling=D/divisor,accepted=len(taken),rejected=len(trials)-len(taken),
                            max_ratio=max(a["peak"] for a in taken),work=taken[-1]["work"],slip=taken[-1]["slip"]))
    table(out/"adaptive.csv",samples)
    rows = []
    base = None
    for order in (8,4,16):
        system = m if order==8 else System(order)
        for count in ([1] if order==4 else [1,2,4,8,16,32]):
            states,x,ratio,error = fixed(system,times,count)
            if base is None:
                base = x
            motion = x[:,:1922]
            diff = motion-base[:,:1922]
            row = dict(order=order,split=count,steps=len(times)*count,max_ratio=ratio,
                       work=states[-1].work,slip=peak(states[-1].slip),travel=peak(states[-1].travel),
                       min_age=states[-1].theta.min(),rel_motion=np.linalg.norm(diff)/np.linalg.norm(base[:,:1922]),
                       max_motion=peak(diff),max_dp=peak(x[:,1922:]-base[:,1922:])/k,residual=error)
            rows.append(row)
            print(order,count,row["work"],row["rel_motion"],flush=True)
    table(out/"refinement.csv",rows)
    supplied = root/"supplied.txt"
    if supplied.exists():
        check_supplied(supplied,free,samples,rows)


def check_supplied(file,clock,adaptive,fixed):
    """Compare printed digits only. The supplied fixed grids use their
    own adaptive clock. Neither calculation consumes the other's fields.
    """
    lines = file.read_text().splitlines()
    for a,line in zip(clock,lines[1:1+len(clock)],strict=True):
        start,dt,load,peak,work,take = line.split()
        assert (take=="take")==a["take"]
        assert abs(float(start)-1.e3*a["start"])<1.e-7
        assert abs(float(dt)-1.e3*a["dt"])<1.e-8
        assert abs(float(load)-beta(a["end"]))<1.e-4
        assert abs(float(peak)-a["peak"])<1.e-8
        assert abs(float(work)-a["work"])<1.e-9
    first = next(i for i,line in enumerate(lines) if line.startswith("Sensitivity"))+1
    for a,line in zip(adaptive,lines[first:first+len(adaptive)],strict=True):
        cap,dt,accepted,peak,work = map(float,line.split())
        assert cap==a["cap"] and accepted==a["accepted"]
        assert abs(dt-1.e3*a["ceiling"])<1.e-8 and abs(peak-a["max_ratio"])<1.e-7
        assert abs(work-a["work"])<1.e-8
    first = next(i for i,line in enumerate(lines) if line.startswith("Q "))+1
    indexed = {(a["order"],a["split"]):a for a in fixed}
    for line in lines[first:]:
        order,split,peak,work,slip,motion,change = map(float,line.split())
        a = indexed[order,split]
        assert abs(peak-a["max_ratio"])<1.e-7
        assert abs(work-a["work"])<1.e-8 and abs(slip-a["slip"])<1.e-9
        assert abs(motion-a["rel_motion"])<1.e-9


if __name__=="__main__":
    refinement(Path(sys.argv[1]))
