"""Independent SI checks of the diagnostic and assembled load multipliers."""
from pathlib import Path
import sys
from math import asinh, exp, expm1, log, sinh

import numpy as np

prior = Path(__file__).resolve().parent.parent/"first-coupled-damage-increment"
sys.path.insert(0,str(prior))
from damage_reference import D, G, Strip, inverse, peak, write
from mixed import beta


def by_speed(a,force,theta,h):
    """Bisect in physical speed, using the integral of the ageing law."""
    if force==0:
        return 0.
    alpha = 70.e6*a
    low = 0.
    high = abs(force)/4203173.4
    if h:
        high = min(high,.5*a/.01*1.e-6/h)
    def resistance(v):
        z = h*v*1.e6
        current = theta*exp(-z)+(h if z==0. else -h*expm1(-z)/z)
        return alpha*asinh(v*5.e5*exp((.75+.01*log(current))/a))+4203173.4*v
    if resistance(high)<abs(force):
        raise ArithmeticError("Outside certified low-speed interval")
    for _ in range(240):
        v = (low+high)/2
        if resistance(v)>abs(force):
            high = v
        else:
            low = v
    return np.copysign(v,force)


def check(root):
    rates,loads = [],[]
    for n in [8,16]:
        op = Strip(root/"input",n,n//2)
        for law,a in [("strength",.0137),("weak",.009)]:
            path = root/"inputs"/f"{n}-{law}"
            rows = np.loadtxt(path/"inversion.csv",delimiter=",",skiprows=1)
            assert len(rows)==28
            for f,age,v,residual,failed in rows:
                reference = by_speed(a,f,age,0.)
                relative = abs(v/reference-1) if f else 0.
                assert np.sign(v)==np.sign(f) and relative<1.e-12
                assert abs(residual)<=2.e-13*abs(f)
                if abs(f)==40.e6 and age==1:
                    assert failed
                if n==8:
                    rates.append(dict(law=law,force=f,age=age,v_m_s=v,relative=relative,
                                      residual_Pa=residual,old_failed=int(failed)))
            measured = np.loadtxt(path/"load.csv",delimiter=",")
            left = 0.
            for pair,right in zip(measured.reshape(4,2,-1),[1./16,3.5,4.,8.],strict=True):
                for line,q in zip(pair,[(left+right)/2,right],strict=True):
                    assert line[0]==q and line[1]==D*(right-left)/2
                    force = op.load*beta(q*D)
                    error = peak(line[2:]-force)
                    assert error<5.e-13*peak(force)
                    if law=="strength":
                        loads.append(dict(nx=n,time_D=q,h_s=line[1],beta=beta(q*D),
                                          peak_N_m=G*peak(force),error_N_m=G*error,relative=error/peak(force)))
                left = right
    aged = []
    for a in (.0137,.009):
        for h in (D/64,D/256):
            for f in [0.,1.e-9,20.e6,40.e6,52.5e6,56.e6]:
                expected = by_speed(a,f,1.,h)
                values,slope = inverse(a,np.array([-f,f]),np.ones(2),h)
                error = peak(values/expected-[-1.,1.]) if f else peak(values)
                assert error<1.e-12 and min(slope)>0
                aged.append(dict(a=a,half_s=h,force_Pa=f,velocity=values[1],relative=error,
                                 scaled_slope=slope[1]*abs(values[1])/(70.e6*a)))
    write(root/"data/inverse.csv",rates)
    write(root/"data/force.csv",loads)
    write(root/"data/aged.csv",aged)
    for group in rates,loads,aged:
        print(len(group),max(r["relative"] for r in group))


if __name__=="__main__":
    check(Path(sys.argv[1]))
