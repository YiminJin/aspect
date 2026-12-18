"""The two prescribed traces and the signed full-domain stage equations, SI."""
from dataclasses import dataclass
from pathlib import Path
import sys
import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/"curved-centroid-audit"))
import archive
from chart import (grid, Axis, H, L, G, peak, wide, age, eta, a, b, magnitude,
                   balance, State, columns)
from propagate import Experiment
from mechanics import Mechanics

base = "de4621cb7246e5e34aa7ad315d6ca429327bc3c6"
previous = archive.repo/"build-19b2-6d0726bff"
version = "19C-exact-quartic-1"


@dataclass(frozen=True)
class Branch(Experiment):
    dose_MPa: int = 0
    source_sha256: str = ""
    rule: str = version

    def amplitude(self,t):
        # A bracket clock can be long double. Keep the zero mode from
        # promoting the original binary64 sum of the two shear terms.
        if not self.dose_MPa:
            return 0.
        return self.dose_MPa*1.e6*min(1.,max(0.,(t-28.e-6)/4.e-6))


def displacement(x,y):
    """Unit P/G displacement in m, at arbitrary physical points."""
    X,Y = x/H,y/H
    return (H*(-3*X**2/4+17*X**2*Y**2/16+7*X**4/32+3*Y**2/4-55*Y**4/96),
            H*(3*X*Y/2-17*X*Y**3/24-7*X**3*Y/8))


def strain(m):
    X,Y = m.x/H,m.y/H
    return X*(7*X**2+17*Y**2-12)/8,Y*(3-3*Y**2-X**2/2)


def projection(m):
    e,shear = strain(m)
    return shear*m.cos2-2*e*m.sin2


class Lifts:
    """Known load action and independent virtual displacements on both rules."""
    def __init__(self,o,order):
        y = Axis(o.ny,H,max(8,order))
        self.mixed = m = grid(o.chart,o.x.x,y.x)
        self.e,self.b = strain(m)
        w = o.mixed_weights
        normal,shear = 2*w*self.e,w*self.b
        # Both traces have zero divergence. The integrated constant shear
        # load vanishes on every homogeneous Q2 test.
        assert peak(o.shear.T@w)<1.e-13
        self.action = np.r_[o.exx.T@normal+o.eyy.T@shear,
                            o.exx.T@shear-o.eyy.T@normal,np.zeros(o.K.shape[0]-o.nu)]
        self.projected = projection(o.metric)
        xi = np.linspace(-L,L,2*o.nx+1)[None,1:-1]
        rho = np.linspace(-H,H,2*o.ny+1)[1:-1,None]
        points = o.chart.at(xi,rho)
        # These are interior DOFs only. Keep the exact wall trace.
        alt = H*np.cos(1.5*np.pi*xi/L)*np.sin(np.pi*rho/H)
        tests = []
        for i,(xx,xy,z,u,v) in enumerate((
                (0.,1.,o.metric.cos2,points.y,np.zeros_like(points.y)),
                (self.e,self.b,self.projected,*displacement(points.x,points.y)))):
            tests.append([(xx,-xx,xy,z)])
            for x,y in ((u,v),(alt,(-1)**i*alt/2)):
                x,y = x.ravel(),y.ravel()
                tests[-1].append((xx-o.exx@x,-xx-o.eyy@y,xy-o.eyy@x-o.exx@y,
                                  z-o.B[:,:o.nu]@np.r_[x,y]))
        self.tests = tests


class Steering(Mechanics):
    """Keep the 19B active-set search, bordered Hessian and signed balance."""
    def __init__(self,o,spec):
        super().__init__(o,spec.pressure_MPa*1.e6,spec.birth_age)
        self.spec = spec
        self.modes = Lifts(o,spec.order)
        self.stop_cycles = True

    def evaluate(self,parent,u,d,loads,h,target):
        S,P = loads
        o = self.o
        phi = o.N@d
        H = magnitude*phi*(1+phi)/(1-phi)**2
        Hp = magnitude*(1+3*phi)/(1-phi)**3
        F = H/(1+H)
        Z = S/G*o.metric.cos2+P/G*self.modes.projected+o.B@u
        c = o.integral(F*o.R)/G
        live = c > 0
        drive = o.integral(F*Z)
        f = np.zeros_like(c)
        denominator = G*c
        V = None
        if h:
            V = np.zeros_like(c)
            theta = np.where(parent.theta > 0,parent.theta,self.birth_age)
            if live.any():
                V[live],f[live],slope = balance(self.N,theta[live],h,c[live],
                                                drive[live]-parent.slip[live])
                assert min(slope)>0
                denominator[live] += G*h/slope
            slope0 = eta+self.N*a*np.exp((.75+b*np.log(self.birth_age+h))/a)/2.e-6
            denominator[~live] = G*h/slope0
        else:
            assert not target[~live].any()
            f[live] = (drive[live]-target[live])/c[live]
        tau = (G*Z-f[o.station]*o.R)/(1+H)
        plastic = H*tau/G
        rm = o.K@u+P/G*self.modes.action-o.B.T@(o.w*plastic)
        rd = o.variation(d)-o.N.T@(o.w*Hp*tau**2/(2*G))
        return rm,rd,f,V,(phi,F,tau,Hp,denominator,plastic)

    def trial(self,parent,time,S,release=None):
        o = self.o
        P = self.spec.amplitude
        h = .5*(time-parent.time)
        assert not self.spec.dose_MPa or self.lift is None
        assert not any(parent.time+1.e-17 < t < time-1.e-17 for t in (self.spec.T,28.e-6,32.e-6))
        permit = columns(parent.d,o)
        if release is not None:
            permit |= release
        Sm = .5*(parent.shear+S)
        assert abs(Sm-self.spec.shear(parent.time+h))<1.e-6
        assert abs(P(parent.time+h)-.5*(P(time)+P(parent.time)))<1.e-6
        u,d,f,V,rm,Am = self.stage(parent,parent,(Sm,P(parent.time+h)),h,None,permit)
        live = columns(d,o)[o.x.cell]
        birth = np.where(live & (parent.theta==0),parent.time,parent.birth)
        theta = np.where(parent.theta>0,parent.theta,self.birth_age)
        phi = o.N@parent.d
        H = magnitude*phi*(1+phi)/(1-phi)**2
        Z = parent.shear/G*o.metric.cos2+P(parent.time)/G*self.modes.projected+o.B@parent.u
        An = H/(1+H)*(Z-o.R*parent.f[o.station]/G)

        def state(t,load,u,d,f,speed,local):
            return State(parent.time+t,load,u,d,f,speed,np.where(live,age(theta,V,t),0.),
                         parent.slip+t*V,parent.travel+t*abs(V),local,birth)

        mid = state(h,Sm,u,d,f,V,parent.local+abs(Am-An))
        u,d,f,_,re,Ae = self.stage(parent,mid,(S,P(time)),0.,parent.slip+2*h*V,columns(d,o))
        speed = np.zeros_like(V)
        if live.any():
            speed[live] = balance(self.N,age(theta,V,2*h)[live],0.,np.ones(live.sum()),f[live])[0]
        end = state(2*h,S,u,d,f,speed,mid.local+abs(Ae-Am))
        return mid,end,rm,re
