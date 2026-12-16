"""Frozen-wall accuracy audit in micrometres, MPa and seconds."""
from dataclasses import dataclass
from math import asinh, exp, expm1, log, sinh
from pathlib import Path
import csv
import sys
import time

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

S = .81283033003225637427
slope = 80/3/.5*.001
eta = 4203173.4e-12
a, b = .009, .010
paths = {"reversal":(1930.,-5790.), "small":(500.,), "below":(990.,), "above":(1000.,), "rest":(0.,)}
duration = .25


def write(path, rows):
    with path.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def scale(theta):
    return 2*exp(-(.75+b*log(theta))/a)


def resistance(speed, theta):
    return 70*a*asinh(speed/scale(theta))+eta*speed


def instantaneous(f, theta):
    # Change variables to the frictional part of resistance divided by
    # a sigma. Damping is monotone, so |f|/(a sigma) bounds the root.
    if not f:
        return 0.
    c = scale(theta)
    def residual(x):
        return 70*a*x+eta*c*sinh(x)-abs(f)
    root = brentq(residual,0,abs(f)/(70*a)+1.e-12,xtol=1.e-14)
    return np.copysign(c*sinh(root),f)


@dataclass(frozen=True)
class State:
    force: float = 0.
    age: float = 2.
    slip: float = 48.44761593
    travel: float = 0.
    work: float = 0.


def clock(theta, speed, dt):
    x = abs(speed)*dt
    return theta*exp(-x)+dt*(-expm1(-x)/x if x else 1.)


def trial(old, dt, wall_rate):
    h = dt/2
    drive = old.force+slope*h*wall_rate
    c = scale(old.age+h)
    def residual(x):
        v = c*sinh(x)
        return resistance(v,clock(old.age,v,h))+h*v/S-abs(drive)
    z = brentq(residual,0,asinh(abs(drive)*S/(h*c))+1,xtol=1.e-14)
    rate = np.copysign(c*sinh(z),drive)
    force = resistance(rate,clock(old.age,rate,h))
    du = dt*rate
    end = State(2*force-old.force,clock(old.age,rate,dt),old.slip+du,
                old.travel+abs(du),old.work+du*force)
    assert abs(end.force-old.force-slope*dt*wall_rate+du/S)<1.e-9
    assert end.age>0 and end.travel>=old.travel and end.work>=old.work
    return end, rate


def integrate(walls, policy, count=1):
    start = time.perf_counter()
    parent = State()
    dt = duration/count
    peak = max_end = 0.
    rejected = warnings = accepted = calls = 0
    trace = []
    for leg, wall in enumerate(walls):
        left = duration
        while left>1.e-15:
            dt = min(dt,left)
            assert dt>1.e-14 and calls<100000
            end,v = trial(parent,dt,wall/duration)
            calls += 1
            veto = abs(dt*v)>.25 or abs(log(end.age/parent.age))>.2
            warning = abs(end.force)>resistance(.25/dt,end.age)
            ve = instantaneous(end.force,end.age)
            assert warning==(abs(ve*dt)>.25)
            if policy=="endpoint":
                veto |= warning
            if policy=="doubling":
                half,_ = trial(parent,dt/2,wall/duration)
                pair,_ = trial(half,dt/2,wall/duration)
                calls += 2
                # Test the full trial and discard both halves. Limit
                # displacement, travel and log age discrepancies to .01.
                error = max(abs(pair.slip-end.slip),abs(pair.travel-end.travel),
                            abs(log(end.age/pair.age)),abs(pair.work-end.work)/70.)
                veto |= error>.01
            if veto and policy!="fixed":
                rejected += 1
                dt *= .5
                continue
            parent = end
            accepted += 1
            warnings += int(warning)
            peak = max(peak,abs(v)*dt)
            max_end = max(max_end,abs(ve)*dt)
            left -= dt
            trace.append((duration*(leg+1)-left,parent.slip,parent.travel,parent.work,parent.age,parent.force,v,ve,dt))
            if policy!="fixed":
                dt = min(1.35*dt,.225/abs(v) if v else duration,duration)
        if leg==0:
            turn = parent.slip
        assert abs(parent.force-(slope*sum(walls[:leg+1])-(parent.slip-State().slip)/S))<1.e-7
    return dict(policy=policy,steps_ramp=count if policy=="fixed" else 0,accepted=accepted,rejected=rejected,
                calls=calls,warnings=warnings,peak_mid=peak,peak_end=max_end,turn_um=turn,
                **vars(parent),seconds=time.perf_counter()-start),np.array(trace)


def continuum(walls, tolerance):
    """Solve for physical age and displacement. Eliminate f by wall balance."""
    solution = []
    total = 0.
    y = [2.,0.,0.,0.]
    for leg, motion in enumerate(walls):
        def rhs(t,y):
            theta, du = y[:2]
            f = slope*(total+motion*t/duration)-du/S
            v = instantaneous(f,theta)
            return [1-abs(v)*theta,v,abs(v),f*v]
        result = solve_ivp(rhs,[0,duration],y,method="Radau",rtol=tolerance,
                           atol=tolerance*np.array([1.e-5,1.e-4,1.e-4,.01]),max_step=duration/120)
        assert result.success and min(result.y[0])>0
        theta, du, travel, work = result.y
        solution.extend(zip(result.t+duration*leg,du+State().slip,travel,work,theta))
        y = result.y[:,-1]
        total += motion
    return np.array(solution)

def main(root):
    data = root/"data"
    linked = np.loadtxt(root/"time/return.csv",skiprows=1,delimiter=",")
    regression = Path(__file__).resolve().parent.parent/"matched-stationary-transfer/data/history.csv"
    with regression.open() as stream:
        old = [x for x in csv.DictReader(stream) if x["case"]=="matched64" and x["step"] in ("5","6")]
    rows, checks, exact, traces = [], [], [], []
    for name,walls in paths.items():
        for tol in (1.e-8,1.e-10):
            start = time.perf_counter()
            ref = continuum(walls,tol)
            _,u,d,w,age = ref[-1]
            exact.append(dict(name=name,tol=tol,seconds=time.perf_counter()-start,steps=len(ref)-len(walls),
                              slip_um=u,travel_um=d,work_J_m2=w,age_s=age,turn_um=ref[ref[:,0]==.25,1][0]))
        if name=="reversal":
            assert abs(w-10848.4397628)<1.e-5 and abs(d-207.971386996)<1.e-7
            for point in ref[::max(len(ref)//200,1)].tolist()+[ref[-1]]:
                traces.append(dict(policy="continuous",t_s=point[0],slip_um=point[1],
                                   travel_um=point[2],work_J_m2=point[3],age_s=point[4]))
        tests = [("midpoint",1),("endpoint",1),("doubling",1)]
        if name=="reversal":
            tests.extend(("fixed",n) for n in (1,2,4,16,128,512,1024,2048,4096,8192))
        for policy,n in tests:
            record,steps = integrate(walls,policy,n)
            rows.append(dict(name=name,**record,slip_error_um=record["slip"]-u,travel_error_um=record["travel"]-d,
                             work_error_J_m2=record["work"]-w,age_error_s=record["age"]-age))
            if name!="reversal":
                continue
            if policy!="fixed":
                for point in steps[::max(len(steps)//150,1)].tolist()+[steps[-1]]:
                    traces.append(dict(policy=policy,t_s=point[0],slip_um=point[1],
                                       travel_um=point[2],work_J_m2=point[3],age_s=point[4]))
            if policy=="midpoint":
                assert record["accepted"]==record["warnings"]==2
                for row,point in zip(old,steps,strict=True):
                    values = [float(row[k]) for k in ("slip_m","travel_m","work_J_m2","age_s","rate_m_s")]
                    np.testing.assert_allclose(point[[1,2,3,4,6]]+[0,State().slip,0,0,0],
                                               values*np.array([1.e6,1.e6,1,1,1.e6]),rtol=2.e-12)
                np.savetxt(data/"alias.csv",steps,delimiter=",",comments="",
                           header="time_s,slip_um,travel_um,work_J_m2,age_s,force_MPa,mid_um_s,end_um_s,dt_s")
            if policy=="endpoint":
                assert (record["accepted"],record["rejected"])==(975,46)
                assert abs(record["work"]-10847.4975)<.0001
            if policy=="fixed" and n in (1,2048,8192):
                actual = linked[linked[:,0]==n,2:]
                errors = np.max(abs(steps[:,1:7]-actual),axis=0)
                print(n,record["work"],errors)
                assert np.all(errors<[1.e-8,1.e-8,1.e-6,1.e-9,1.e-7,1.e-5])
                checks.append(dict(n=n,steps=len(actual),slip_um=errors[0],travel_um=errors[1],
                                   work_J_m2=errors[2],age_s=errors[3],force_MPa=errors[4],rate_um_s=errors[5]))
    for file,records in [("continuous",exact),("scalar",rows),("linked",checks),("wall",traces)]:
        write(data/(file+".csv"),records)


if __name__=="__main__":
    main(Path(sys.argv[1]))
