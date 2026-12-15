"""Independent mixed Newton in the cut force correction, with carried d/c.

Use the prior spatial operator and signed constitutive functions in MPa,
micrometres and seconds (Dc = 1 µm). No dependence on the supplied script.
"""
from pathlib import Path
import sys
import numpy as np

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/"normal-cut-label-history/time"))
from section import (Model, Parent, Trial, age, alpha, beta, c, inverse, midpoint,
                     multiplier, scale, maximum)
from steps import Ledger, energy
from integrate import solve, table


def aging_derivative(rate,theta,h):
    """Signed derivative at fixed incoming age, with its symmetric rest value."""
    z=h*abs(rate)
    exp=np.exp(-z)
    mean=np.divide(-np.expm1(-z),z,out=np.ones_like(z),where=z!=0)
    derivative=np.divide(exp-mean,z,out=np.zeros_like(z),where=z!=0)
    small=z<1.e-4
    x=z[small]
    derivative[small]=-.5+x*(1/3+x*(-1/8+x/30))
    return h*np.sign(rate)*(h*derivative-theta*exp)


class Coupled:
    def __init__(self,m,new):
        assert m.own
        self.model=m
        self.new=new
        self.increment=m.J@(c*np.eye(m.size)-m.S)
        self.nonzero=np.nonzero(m.P)
        self.load=m.inverse@m.L

    def trial(self,old,dt):
        m=self.model
        h=dt/2
        change=multiplier(old.t+h)-multiplier(old.t)
        old_cut=m.P@old.theta
        # Solve elastic loading first. At high loads start from the prior
        # control proposal to avoid an exponential initial speed.
        if maximum(self.load*change)>1:
            guess=m.trial(old,dt)
            x=np.arcsinh(guess.v/scale)
            y=np.arcsinh(guess.station_v/scale)
        else:
            x=np.arcsinh(inverse(old.f+self.load*change,old_cut+h)[0]/scale)
            y=np.arcsinh(inverse(old.station+(m.J@self.load)*change,old.theta+h)[0]/scale)
        for k in range(40):
            g,w,gy,wy=midpoint(y,old.theta,h)
            mid=age(w,old.theta,h)
            sampled=m.P@mid
            f,v,fx,vx=midpoint(x,sampled,0.) if self.new else midpoint(x,old_cut,h)
            p=m.S@(f-old.f)+h*v-m.L*change
            q=c*(g-old.station)+h*w-m.J@(c*(f-old.f)+h*v)
            if max(maximum(p),maximum(q))<3.e-12:
                end=Parent(old.t+dt,2*f-old.f,age(w,old.theta,dt),2*g-old.station)
                return Trial(end,v,w,f,g,maximum(p),maximum(q),k)

            # Eliminate the diagonal log-speed blocks. For the true force
            # correction df, D dy = M df - (q+Jp), A dx = df - B dy.
            # This avoids inversion of a nearly zero physical speed.
            D=c*gy+h*wy
            H=h*vx/fx
            rhs=q+m.J@p
            K=m.S+np.diag(H)
            if self.new:
                rt=beta*v/np.hypot(v,scale*sampled**(-beta/alpha))/sampled
                ay=aging_derivative(w,old.theta,h)*wy
                i,j=self.nonzero
                B=rt[i]*m.P[i,j]*ay[j]
                gain=H[i]*B/D[j]
                np.add.at(K,i,-gain[:,None]*self.increment[j])
                np.add.at(p,i,gain*rhs[j])
            df=np.linalg.solve(K,-p)
            dy=(self.increment@df-rhs)/D
            if self.new:
                np.add.at(df,i,-B*dy[j])
            dx=df/fx
            # Dampen Newton increments only. Speeds remain unrestricted.
            fraction=1/max(1.,maximum(dx)/3,maximum(dy)/3)
            x+=fraction*dx
            y+=fraction*dy
        raise ArithmeticError((old.t,dt,maximum(p),maximum(q)))


def trajectory(m,new,count,cap=0.,grid=None):
    solver=Coupled(m,new)
    old=m.initial()
    book=Ledger(m)
    dt=ceiling=.5/count
    proposals=[]
    stages=[]
    while old.t<.5:
        assert len(proposals)<4096 or count>4096
        if grid is not None:
            dt=grid[len(stages)]
        else:
            dt=min(dt,(.25 if old.t<.25 else .5)-old.t)
        assert dt>0.
        trial=solver.trial(old,dt)
        r=dt*max(maximum(trial.v),maximum(trial.station_v))
        accepted=not cap or r<=cap
        proposals.append([old.t,dt,r,int(accepted),trial.solves])
        if cap:
            dt_next=min(ceiling,dt*(1.35 if r==0 else min(1.35,max(.1,.85*cap/r))))
            if not accepted:
                dt=dt_next
                continue
        book.accept(old,trial,dt)
        stages.append(trial)
        old=trial.end
        if grid is not None and len(stages)==len(grid):
            break
        if cap:
            dt=dt_next
    result=book.arrays()
    for field in ("v","station_v","station_mid","fmid"):
        result[field]=np.array([getattr(a,field) for a in stages]).T
    result["station"]=np.array([a.end.station for a in stages]).T
    result["proposals"]=np.array(proposals)
    result["residual"]=max(max(a.cut_residual,a.label_residual) for a in stages)
    return result
