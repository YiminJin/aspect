"""Measure the integration and cancellation errors at fixed physical data."""
from pathlib import Path
import sys

import mpmath as mp
import numpy as np

from audit import Trial, peak, table
import reference as r


def loads():
    for amplitude in (55.e6,110.e6):
        r.amplitude = amplitude
        for n in (16,32,48,64):
            check = r.weak_load(n,36,38)
            yield dict(n=n,MPa=amplitude/1.e6,pilot32_m=peak(r.weak_load(n,32,1)-check),
                       pilot48_m=peak(r.weak_load(n,48,1)-check),split24_m=peak(r.weak_load(n,24)-check))


@mp.workdps(70)
def root(b,capacity,parent,h):
    """Treat each recorded mechanical free load as data. Keep the entire
    residual in decimal arithmetic through signed inversion and work.
    """
    C,age = mp.mpf(float(capacity)),mp.mpf(float(parent))
    speed = abs(mp.mpf(float(b)))
    lo,hi = mp.mpf(0),speed
    for _ in range(288):
        v = (lo+hi)/2
        z = v*h*10**6
        theta = age*mp.exp(-z)-h*mp.expm1(-z)/z if z else age+h
        a = mp.mpf(".0137")
        arg = v*500000*mp.exp((mp.mpf(".75")+mp.mpf(".01")*mp.log(theta))/a)
        f = 959000*mp.asinh(arg)+mp.mpf("4203173.4")*v
        if v+C*f>speed:
            hi = v
        else:
            lo = v
    return mp.sign(b)*v,mp.sign(b)*f


def cancellation(case):
    trial = Trial(case)
    _,h,area,line,gate = np.loadtxt(case/"work.txt",ndmin=2)[-1]
    _,ds,age,b,C,v,f,_,_ = trial.columns.T
    exact = np.array([root(*row,h) for row in zip(b,C,age)],dtype=float)
    work = 2*h*np.sum(ds*exact[:,0]*exact[:,1])
    # Integrate the stored double data again to show the cancellation floor.
    residual = b-C*f-v
    predictor = 2*h*np.sum(ds*f*(b-C*f))
    return dict(case=case.name,area_J_m=area,line_J_m=line,precise_J_m=work,
                recomputed_J_m=predictor,gate_J_m=gate,roundoff_ratio=abs(area-line)/gate,
                equation_m_s=peak(residual),signal_m_s=peak(v),load_m_s=peak(b),
                rate_m_s=peak(v-exact[:,0]),force_Pa=peak(f-exact[:,1]),
                relative_rate=peak(v-exact[:,0])/peak(v))


def discrete(case):
    t = Trial(case)
    if not t.cut:
        return
    _,_,ages,b,C,v,f,_,_ = t.columns.T
    v0,f0 = r.signed(b,ages,t.step,C)
    for name,x,reference in [("traction_Pa",f,f0),("rate_m_s",v,v0)]:
        normalized = abs(x-reference)/(1.e-10+1.e-9*abs(reference))
        yield dict(case=case.name,quantity=name,matched_error=peak(x-reference),
                   max_ratio=peak(normalized),outside=int(np.sum(normalized>1)))


if __name__=="__main__":
    folder = Path(sys.argv[1])
    table(folder/"measure/load.csv",list(loads()))
    table(folder/"measure/cancellation.csv",[cancellation(folder/c) for c in ("slow","clean","cut-p4")])
    table(folder/"measure/matched.csv",[row for p in sorted(folder.glob("*/fields-1-0.txt"))
                                       if p.parent.name not in ("retry","slow-retry","two")
                                       for row in discrete(p.parent)])
