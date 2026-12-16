"""Station multipliers and both irreversible equilibria in SI, separate from ASPECT."""
import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
import time

import numpy as np
from scipy.sparse.linalg import splu

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"first-coupled-damage-increment"))
from damage_reference import D, G, Problem, State, age, direct_effect, peak, wide
from mixed import beta

fork = 3.5
travel_target = 1.e-8
speed_target = 1.e-6
ticks = 65536
branches = ("coupled","frozen","locked")


def approach(refine):
    """Subdivide the prehistory without changing any interval after the fork."""
    coarse = [1/16,.25,.5,1.,1.5,2.,2.5,2.75,3.,*np.arange(3.+1/16,fork+.01,1/16)]
    return [q for left,right in zip(coarse,coarse[1:]) for q in np.linspace(left,right,refine+1)[1:]]


def label(q):
    return str(round(q*ticks))


def inverse(a,f,parent,elapsed):
    """Invert in speed magnitude with a certified increasing bracket."""
    target = np.abs(np.asarray(f,wide))
    parent = np.asarray(parent,wide)
    h,alpha,eta = wide(elapsed),70.e6*wide(a),wide(4203173.4)

    def scale(theta):
        return 2.e-6*np.exp(-(.75+.010*np.log(theta))/a)

    low = np.zeros_like(target)
    high = target/eta
    if h:
        high = np.minimum(high,.5*a/.010*1.e-6/h)
        limit = alpha*np.arcsinh(high/scale(age(parent,high,h)))+eta*high
        if np.any(limit<target):
            raise ArithmeticError(("Outside certified inverse",np.argmax(target-limit)))
    v = np.minimum(high,scale(parent+h)*np.sinh(target/alpha))
    for _ in range(64):
        theta = age(parent,v,h)
        z = h*v*1.e6
        center = scale(theta)
        dlog = ((parent*(1-z)+h)*np.exp(-z)-theta)/theta
        slope = eta+(alpha+70.e6*.010*dlog)/np.hypot(v,center)
        error = alpha*np.arcsinh(v/center)+eta*v-target
        done = abs(error)<=np.minimum(1.e-8,1.e-15*target)
        assert min(slope)>0 and min(theta)>0
        if np.all(done):
            return np.asarray(np.sign(f)*v,float),np.asarray(slope,float)
        low = np.where(error<0,v,low)
        high = np.where(error>0,v,high)
        step = v-error/slope
        v = np.where(done,v,np.where((step>low)&(step<high),step,(low+high)/2))
    raise ArithmeticError(("Aged inverse did not converge",np.argmax(abs(error))))


class Continuation(Problem):
    """Reuse a mixed factor on nearby loads until the free set or slope changes.

    This is a modified Newton iteration in the reference only. The unmodified
    nonlinear equations and stopping tests decide every stage. Refresh after
    three corrections in one solve and on any change of free rows.
    """
    station_rate = staticmethod(inverse)

    def __init__(self,folder,n,law,exact=False):
        super().__init__(folder,n,n//2)
        self.a = direct_effect[law]
        self.factor = None
        self.exact = exact
        self.solves = self.factors = self.evaluations = 0
        self.max_z = self.max_bound = 0.

    def correction(self,values,free,rhs):
        if self.exact or self.factor is None or self.refresh or not np.array_equal(self.free,free):
            self.factors += 1
            self.free = free.copy()
            self.order = self.ordering(free)
            self.matrix = self.tangent(values,free)
            order = self.order
            self.factor = splu(self.matrix[order][:,order],permc_spec="NATURAL",diag_pivot_thresh=.001)
        self.solves += 1
        self.iteration += 1
        self.refresh = self.iteration>=3
        delta = np.empty_like(rhs)
        delta[self.order] = self.factor.solve(rhs[self.order])
        defect = np.asarray(rhs-self.matrix@delta.astype(wide),float)
        delta[self.order] += self.factor.solve(defect[self.order])
        assert peak(self.matrix@delta-rhs)<1.e-16
        return delta

    def rows(self,x,b,load,old,a,h,prescribed):
        H = self.H(self.d0+self.N@b)
        bounds = self.integrate(H)*7.e11/G
        self.max_bound = max(self.max_bound,peak(bounds))
        # A rejected candidate belongs in the audit, never in a retry's guard.
        if self.a<=.01 and peak(bounds)>=1:
            raise ArithmeticError(("Weakening guard",load,np.argmax(bounds),peak(bounds)))
        try:
            results = super().rows(x,b,load,old,a,h,prescribed)
        except (AssertionError,ArithmeticError) as exc:
            raise ArithmeticError(("Mixed trial",load,h,peak(x[-self.ns:])*G)) from exc
        self.evaluations += 1
        if h and a:
            z = h*abs(results[2])/1.e-6
            self.max_z = max(self.max_z,peak(z))
            if .01*peak(z)>=a:
                raise ArithmeticError(("Uncertified inverse",load,np.argmax(z),peak(z)))
        return results

    def equilibrium(self,parent,previous,load,h,mode,slip):
        frozen = mode=="frozen"
        self.iteration = 0
        self.refresh = False
        guess = None
        # Use an admissible continuation guess, with all lower rows still
        # tested. Start the eight transfer steps with the original cold solve.
        if load>beta(D/16) and previous.load>0:
            ratio = load/previous.load
            guess = previous.x*ratio, previous.b.copy() if frozen else previous.b*max(1.,ratio)
        x,b,v,_ = self.solve(parent,load,previous.b,self.a if mode!="locked" else 0.,
                             h,slip,frozen,guess)
        assert min(b-previous.b)>=0 and peak(b[~self.admissible])==0
        return x,b,v


@dataclass
class Snapshot:
    q: float
    state: State
    rate: np.ndarray

    def save(self,path):
        np.savez(path,q=self.q,rate=self.rate,**vars(self.state))

    @classmethod
    def read(cls,path):
        with np.load(path) as data:
            return cls(float(data["q"]),State(**{k:data[k] for k in State.__annotations__}),data["rate"])


def advance(s,start,q,mode,hold=False):
    """A rejected midpoint or endpoint cannot seed a retry."""
    try:
        return solve_pair(s,start,q,mode,hold)
    except (ArithmeticError,AssertionError,ValueError,RuntimeError):
        s.factor = None
        s.iteration = 0
        s.refresh = True
        raise


def solve_pair(s,start,q,mode,hold):
    """Midpoint and endpoint share the original parent. No state mutation."""
    assert start.q<q and (hold or (q<=13 and not any(start.q<k<q for k in (4,8,9))))
    old = start.state
    h = D*(q-start.q)/2
    center = (q+start.q)/2
    load = old.load if hold else beta(D*center)
    xm,bm,v = s.equilibrium(old,old,load,h,mode,old.slip)
    A0 = s.local(old.x,old.b)[3]
    Am = s.local(xm,bm)[3]
    delta = h*v
    mid = State(xm,bm,age(old.age,v,h),old.slip+delta,old.travel+abs(delta),
                old.absolute+abs(Am-A0),load)
    load = old.load if hold else beta(D*q)
    x,b,_ = s.equilibrium(old,mid,load,0.,mode,old.slip+2*delta)
    A = s.local(x,b)[3]
    end = State(x,b,age(old.age,v,2*h),old.slip+2*delta,old.travel+2*abs(delta),
                mid.absolute+abs(A-Am),load)
    assert peak(s.integrate(Am-A0)-delta)<1.e-15 and peak(s.integrate(A-A0)-2*delta)<1.e-15
    assert min(v*xm[-s.ns:])>=0
    rate = inverse(s.a,G*x[-s.ns:],end.age,0.)[0] if mode!="locked" else np.zeros(s.ns)
    return Snapshot(center,mid,v),Snapshot(q,end,rate)


def measure(p,event):
    return abs(p.rate) if event=="speed" else p.state.travel


def bracket(s,left,right,event):
    """Every event trial starts at the accepted left, including after bisection."""
    target = speed_target if event=="speed" else travel_target
    lo,hi = left,right
    while hi.q-lo.q>1/ticks:
        mid,trial = advance(s,left,(lo.q+hi.q)/2,"coupled")
        if peak(measure(trial,event))>=target:
            hi = trial
        else:
            lo = trial
    k = int(np.argmax(measure(hi,event)))
    assert peak(measure(lo,event))<target<=measure(hi,event)[k]
    return lo,hi


def interval(s,root,start,right,mode,events):
    root.mkdir(exist_ok=True,parents=True)
    mid,end = advance(s,start,right,mode)
    # Publish the pair only after both equilibria and compatibility pass.
    key = label(right)
    mid.save(root/(key+"m.npz"))
    end.save(root/(key+"e.npz"))
    for name,target in (("speed",speed_target),("travel",travel_target)):
        if mode=="coupled" and name not in events and peak(measure(end,name))>=target:
            assert peak(measure(start,name))<target
            lo,hi = bracket(s,start,end,name)
            events.add(name)
            for tag,point in zip(["left","right","lo","hi"],[start,end,lo,hi]):
                point.save(root/(name+"-"+tag+".npz"))
    return end


def run(root,n,law,approaches,parts,extra,exact=False):
    base = root/f"{n}-{law}"
    base.mkdir(exist_ok=False,parents=True)
    start = time.perf_counter()
    s = Continuation(root/"input",n,law,exact)
    def progress(tag,p):
        print(tag,p.q,peak(p.state.travel),peak(p.rate),s.solves,s.factors,
              f"{time.perf_counter()-start:.3f}",flush=True)
        with (base/"progress").open("a") as stream:
            print(tag,p.q,peak(p.state.travel),peak(p.rate),s.solves,s.factors,s.evaluations,
                  s.max_z,s.max_bound,time.perf_counter()-start,file=stream)
    incoming = Snapshot(0.,s.parent(),np.zeros(s.ns))
    for i in range(1,9):
        incoming = interval(s,base/"transfer",incoming,i/128,"coupled",set())
        progress("transfer",incoming)
    for pre in approaches:
        p = incoming
        prefix = base/f"pre{pre}"
        events = set()
        for q in approach(pre):
            p = interval(s,prefix,p,q,"coupled",events)
            progress(prefix.name,p)
        assert not events, "Check the pre-fork event before continuing"
        for count in (parts if pre==1 else [extra]):
            run = prefix/f"n{count}"
            events = set()
            current = p
            for i in range(1,int((8-fork)*count)+1):
                q = fork+i/count
                current = interval(s,run/"coupled",current,q,"coupled",events)
                progress(f"{pre}-{count}-coupled",current)
                if "travel" in events:
                    break
            stop = current.q
            # Neither control needs an endpoint beyond the event.
            for mode in ("frozen","locked"):
                current = p
                for i in range(1,round((stop-fork)*count)):
                    q = fork+i/count
                    current = interval(s,run/mode,current,q,mode,events)
                    progress(f"{pre}-{count}-{mode}",current)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("n",type=int)
    cli.add_argument("law",choices=["strength","weak"])
    cli.add_argument("--pre",type=int,nargs="+",default=[1,2])
    cli.add_argument("--parts",type=int,nargs="+",default=[32,64,128])
    cli.add_argument("--extra",type=int,default=64)
    cli.add_argument("--exact",action="store_true")
    args = cli.parse_args()
    run(args.root,args.n,args.law,args.pre,args.parts,args.extra,args.exact)
