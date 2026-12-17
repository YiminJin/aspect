"""Station histories and independent energetic and spatial comparisons."""
from pathlib import Path
import sys

import numpy as np

from resolve import Continuation, D, G, Snapshot, branches, pair, schedule, start
from mixed_path import peak, wide
from measure import balance, fastest, force, phase
from damage_reference import write


def logarithms(s,first,last,k):
    """Exact positive-branch identity, with a separate damping correction."""
    def log_sinh(x):
        assert x>0
        return x+np.log(-np.expm1(-2*x))-np.log(2.)

    def terms(p):
        v = p.rate[k]
        f = force(s,p)[k]
        alpha = 70.e6*s.a
        loading = log_sinh(f/alpha)
        damping = log_sinh((f-4203173.4*v)/alpha)-loading
        return np.array([loading,damping,-.01/s.a*np.log(p.state.age[k])])

    change = terms(last)-terms(first)
    actual = np.log(last.rate[k]/first.rate[k])
    gap = actual-sum(change)
    assert abs(gap)<1.e-12
    return dict(logV=actual,traction=change[0],damping=change[1],aging=change[2],remainder=gap)


class Location:
    """A fixed physical probe in the first positive column and normal cell."""

    def __init__(self,s):
        self.x = (1+np.polynomial.legendre.leggauss(8)[0][1])/16
        self.r = (1+np.polynomial.legendre.leggauss(4)[0][0])/128
        o = s.op
        self.column = slice(s.ns//2,s.ns//2+8)
        self.nodes = o.s[self.column]
        def weights(nodes,x):
            return np.array([np.prod((x-np.delete(nodes,i))/(v-np.delete(nodes,i)))
                             for i,v in enumerate(nodes)])
        self.along = weights(self.nodes,self.x)
        self.normal = weights(o.r[len(o.r)//2:len(o.r)//2+4],self.r)
        def basis(t):
            return np.array([(1-t)**2,2*t*(1-t),t*t])
        self.bernstein = np.outer(basis(self.r/o.y.h),basis(self.x/o.x.h))
        self.shape = o.ny,o.nx,3,3

    def damage(self,b):
        cell = b.reshape(self.shape)[self.shape[0]//2,self.shape[1]//2]
        return np.sum(self.bernstein*cell)

    def observe(self,values):
        return self.along@values[self.column]

    def linear(self,values):
        return np.interp(self.x,self.nodes,values[self.column])

    def stress(self,values):
        j = len(values)//2
        return self.normal@values[j:j+4,self.column]@self.along


class History:
    """Prefix work since the 3.5D or hold fork. A trial never edits its prefix."""

    def __init__(self,s,p):
        self.p = p
        self.friction = np.zeros(s.ns,wide)
        self.applied = 0.
        self.distance = np.zeros(s.ns,wide)

    def update(self,s,mid,end):
        before,after = self.p.state,end.state
        dt = (end.q-self.p.q)*D
        assert mid.q==(self.p.q+end.q)/2 and dt>0
        new = History(s,end)
        du = mid.rate.astype(wide)*dt
        new.friction = self.friction+force(s,mid)*du
        new.distance = self.distance+du
        new.applied = self.applied+.5*G*(before.load+after.load)*(s.load@(after.x-before.x))
        return new


def surface(s,b,c):
    return (b-c)@(s.surface0+.5*(s.L@(b+c)))


def sample(s,loc,k,origin,first,h):
    p = h.p
    o,y = origin.state,p.state
    j = len(s.op.r)//2
    f = force(s,p)
    rate = p.rate
    field = s.fields(y.x,y.b)
    tau = field["tau"].reshape(-1,s.ns)
    gamma = surface(s,y.b,o.b)
    db = y.b-o.b
    d = phase(s,db)
    variation = s.integrate(y.absolute)
    slip = y.slip[k]-o.slip[k]
    assert peak(h.distance-(y.slip-o.slip))<1.e-18
    i = fastest(abs(rate)) if peak(rate)>0 else k
    result = dict(q=p.q,beta=y.load,k=k,x=s.op.x.x[k],r=s.op.r[j],V=rate[k],speed=abs(rate[k]),
                  Vpeak=peak(rate),peak_k=i,peak_x=s.op.x.x[i],first_k=int(np.argmax(y.travel)),
                  Upeak=peak(y.travel),U=y.travel[k],net=y.slip[k],delta_slip=slip,variation=variation[k],
                  theta=y.age[k],f=f[k],cohesive=tau[j,k],t=tau[j,k]+f[k],
                  d=d[j,k],max_d=peak(d),max_b=peak(db),surface=gamma,body=h.applied,
                  bulk=field["bulk"]-first["bulk"],spring=field["spring"]-first["spring"],
                  friction=s.op.ds@h.friction,local_friction=h.friction[k],mid_integral=h.distance[k],
                  fixed_x=.5+loc.x,fixed_r=loc.r,fixed_d=loc.damage(db),fixed_tau=loc.stress(tau),
                  fixed_V=loc.observe(rate),linear_V=loc.linear(rate),fixed_U=loc.observe(y.travel),
                  fixed_f=loc.observe(f),fixed_theta=loc.observe(y.age),fixed_mid=loc.observe(h.distance))
    result["defect"] = result["body"]-sum(result[z] for z in ("bulk","spring","surface","friction"))
    return result


def compare(s,loc,k,origin,states):
    c,b = [states[m].p for m in ("coupled","frozen")]
    assert np.array_equal(b.state.b,origin.state.b)
    assert all(h.p.q==c.q and h.p.state.load==c.state.load for h in states.values())
    terms = balance(s,origin.state,c.state,b.state)
    scale = terms["compliance_m_Pa"]
    result = dict(q=c.q,k=k,df=force(s,c)[k]-force(s,b)[k],du=c.state.travel[k]-b.state.travel[k],
                  dv=c.rate[k]-b.rate[k],dc=scale[k],max_gap=peak(terms["residual"]))
    for label in ("elastic","change","sliding","residual"):
        result[label] = terms[label][k]/scale[k]
    assert abs(sum(result[t] for t in ["elastic","change","sliding","residual"])-result["df"])<1.e-7
    if "locked" in states:
        l = states["locked"].p
        assert np.array_equal(l.state.slip,origin.state.slip)
        assert peak(l.state.age-origin.state.age-(c.q-origin.q)*D)<1.e-14
        terms = balance(s,origin.state,c.state,l.state)
        reverse = c.state.b-l.state.b
        result.update(dGamma=surface(s,c.state.b,l.state.b),
                      locked_cost=surface(s,l.state.b,origin.state.b),
                      locked_df=force(s,c)[k]-force(s,l)[k],max_reverse=peak(phase(s,reverse)),
                      fixed_reverse=loc.damage(reverse),locked_gap=peak(terms["residual"]))
        for label in ("elastic","change","sliding","residual"):
            result["locked_"+label] = terms[label][k]/terms["compliance_m_Pa"][k]
    return result


def ramp(root,n,law,refine):
    s = Continuation(root/"input",n,law)
    loc = Location(s)
    job = root/f"r{refine}"/f"{n}-{law}"
    pre = root/"baseline"/job.name/"pre1"
    origin = Snapshot.read(pre/"229376e.npz")
    first = s.fields(origin.state.x,origin.state.b)
    before = {}
    for mode in branches:
        h = History(s,origin)
        for i in range(1,8*refine+1):
            path = pre/f"n{32*refine}"/mode
            name = str(229376+2048*i//refine)
            h = h.update(s,*[Snapshot.read(path/(name+t+".npz")) for t in "me"])
        assert h.p.q==start
        before[mode] = h
    k = fastest(abs(before["coupled"].p.rate))
    events = np.loadtxt(job/"events.csv",delimiter=",",skiprows=1)
    curve,compared,logs = [],[],[]
    initial = {mode:h.p for mode,h in before.items()}

    def record(tag,states):
        for mode,h in states.items():
            curve.append(dict(tag=tag,mode=mode,**sample(s,loc,k,origin,first,h)))
            if mode!="locked" and h.p.q>start:
                logs.append(dict(tag=tag,mode=mode,q1=start,q2=h.p.q,k=k,
                                 **logarithms(s,initial[mode],h.p,k)))
        compared.append(dict(tag=tag,**compare(s,loc,k,origin,states)))

    record("start",before)
    for i,q in enumerate(schedule(law,refine),1):
        for j,event in enumerate(events,1):
            if i==event[0]:
                states = {m:h.update(s,*pair(job,f"event{j}-{m}")) for m,h in before.items()}
                record(f"event{j}",states)
        if i==events[-1,0]:
            break
        before = {m:h.update(s,*pair(job,f"{m}{i}")) for m,h in before.items()}
        assert before["coupled"].p.q==q
        # The full prefix above supplies work and integrated rates. Sample
        # spatial profiles on the common clock, plus every event.
        if i%refine==0:
            record("ramp",before)
    for name,rows in [("stations",curve),("mechanism",compared),("log",logs)]:
        write(job/(name+".csv"),rows)


if __name__=="__main__":
    ramp(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],int(sys.argv[4]))
