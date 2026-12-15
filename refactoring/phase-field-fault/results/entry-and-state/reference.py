"""Continuous reference in peak damage. No fit, implicit step or M rate solver."""
from math import exp, sinh, sqrt
from pathlib import Path
import sys

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from experiments import cases, K, radiation, delay
from front import save


def section(order):
    roots, weights = leggauss(order)
    p = np.cos(np.pi*(1+roots)/4)**2
    w = weights*3*(10000/85)*np.pi/4

    def value(D):
        d = D*p
        q = 3-D-(1+D)*d
        H = d*(1+d)/(1-d)
        J = (1-D)*H/np.sqrt(q)
        derivative = ((1-D)*p*(2/(1-d)**2-1)-H)/np.sqrt(q)+J*(1+p+2*d)/(2*q)
        return w@J,w@derivative,(1-D)/sqrt(1+D)

    return value


def velocity(law,margin,r,age):
    floor = 42*r if law=="B" else 0.
    if margin<=0:
        return 0.
    demand = margin+floor
    star = 2*exp(-(.75+.0156*np.log(age))/.0137)
    # Root of the smooth asinh branch in the radiation stress, limited by the floor.
    def balance(stress):
        return stress-radiation*star*sinh((demand-stress)/.959)
    limit = margin
    if balance(limit)<=0:
        return limit/radiation
    return brentq(balance,0.,limit,xtol=1.e-70)/radiation


def integrate(case,tol,order):
    value = section(order)
    aging = case.clock!="delay"
    # D, age, cohesive work, friction, radiation, integral U dS, absolute travel
    state = np.array([0.,case.initial,0.,0.,0.,0.,0.])
    elapsed = case.formed_at()
    out = dict(**case.metadata(),tol=tol,order=order,formation=case.formation,start=elapsed,
               initial=state[1],clock_start=elapsed if aging else -1.,
               hold_U=0.,hold_age=0.,hold_V=0.,hold_end_V=0.,hold_travel=0.,hold_end_age=0.)
    steps = 0
    peak = 0.
    done = False
    for start,slope,length in case.segments():
        def rate(x,y,U,r):
            # Rationalize 1-r to resolve the initial B floor without subtracting
            # nearly equal stresses. x is local time on the current segment.
            D = y[0]
            loss = D*(3-D)/(1+D+(1-D)*sqrt(1+D))
            margin = start-case.formation+slope*x-K*U+case.formation*loss
            return velocity(case.law,margin,r,y[1])

        def physical(x,y):
            U,_,r = value(y[0])
            S = start+slope*x
            t = S-K*U
            return S,U,t,rate(x,y,U,r)

        def derivatives(x,y):
            U,dU,r = value(y[0])
            t = start+slope*x-K*U
            V = rate(x,y,U,r)
            return [V/dU,1-V*y[1] if aging else 0.,85*r*V,
                    (t-85*r-radiation*V)*V,radiation*V*V,slope*U,abs(V)]

        def target(x,y):
            return y[-1]-(1. if aging else delay)
        target.terminal = True

        def first_rate(x,y):
            return physical(x,y)[3]-.001

        def first_travel(x,y):
            return value(y[0])[0]-.01

        def maximum(x,y):
            return physical(x,y)[3]*K-slope
        maximum.direction = 1

        if slope==0:
            _,out["hold_U"],_,out["hold_V"] = physical(0.,state)
            out["hold_age"] = state[1]
            entry = state[-1]
        x = 0.
        if not steps and case.law=="B":
            # On the floor, v=(t-127r)/eta. Isolate the first crossing in
            # dimensionless time to avoid an absolute event tolerance in seconds.
            scale = radiation*2*exp(-(.75+.0156*np.log(state[1]))/.0137)*sinh(42/.959)/slope
            def switch(z,y):
                U,_,r = value(y[0])
                loss = y[0]*(3-y[0])/(1+y[0]+(1-y[0])*sqrt(1+y[0]))
                margin = slope*scale*z-K*U+127*loss
                return margin/radiation-2*exp(-(.75+.0156*np.log(y[1]))/.0137)*sinh(42*r/.959)
            switch.terminal = True
            entry = solve_ivp(lambda z,y:scale*np.array(derivatives(scale*z,y)),(0.,2.),state,
                              events=switch,method="DOP853",rtol=tol,atol=tol*1.e-24,max_step=.1)
            assert entry.status==1
            x = entry.t[-1]*scale
            state = entry.y[:,-1]
            steps += len(entry.t)-1
            out["floor_step"] = x
        elif not steps:
            out["floor_step"] = 0.
        while x<length:
            sol = solve_ivp(derivatives,(x,length),state,method="DOP853",rtol=tol,
                            atol=tol*np.array([1.e-10,1.e-3,1.e-8,1.e-8,1.e-13,1.e-8,1.e-10]),
                            events=(target,first_rate,first_travel,maximum),
                            max_step=(1./slope if slope else length/10))
            assert sol.success
            steps += len(sol.t)-1
            for name,xs,ys in zip(("stop","rate","travel","peak"),sol.t_events,sol.y_events):
                for time,y in zip(xs,ys):
                    S,U,t,V = physical(time,y)
                    if name in ("rate","travel") and name not in out:
                        out.update({name:t,name+"_time":elapsed+time,name+"_U":U,name+"_S":S})
                    if name=="peak" and t>peak:
                        peak = t
                        out.update(peak=t,peak_time=elapsed+time,peak_U=U,peak_S=S,peak_age=y[1])
            x,state = sol.t[-1],sol.y[:,-1]
            S,U,t,V = physical(x,state)
            if t>peak:
                peak = t
                out.update(peak=t,peak_time=elapsed+x,peak_U=U,peak_S=S,peak_age=state[1])
            if sol.status==1:
                if aging:
                    done = True
                    break
                aging = True
                out["clock_start"] = elapsed+x
        if slope==0:
            out.update(hold_end_age=state[1],hold_travel=state[-1]-entry,hold_end_V=V)
        elapsed += x
        if done:
            break
    assert done and abs(U-1.)<1.e-9 and "travel" in out and "rate" in out
    external = S*S/(2*K)-state[5]
    return dict(**out,steps=steps,stop=elapsed,end_S=S,end_t=t,end_V=V,end_age=state[1],
                distance=state[-1],cohesive=state[2],friction=state[3],damping=state[4],
                external=external,ledger=external-t*t/(2*K)-sum(state[2:5]))


if __name__=="__main__":
    rows = []
    for tol,order in ((2.e-9,16),(2.e-12,48)):
        for case in cases():
            row = integrate(case,tol,order)
            if not case.pause:
                control = row["peak"]
            row["shift"] = row["peak"]-control
            print(case, row["peak"],row["shift"],row["hold_travel"],row["ledger"])
            rows.append(row)
    save(Path(sys.argv[1]),"reference",rows)
