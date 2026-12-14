"""Independent local elimination, history integration and checks on the C++ probe."""
from pathlib import Path
from math import sqrt, log, exp, fsum
import csv
import sys

import numpy as np

G = eta = 1.e6
Kf = 3.
critical = sqrt(2*G*Kf/12)
rate = (sqrt(8.e5)-160.)/2.e5
parent = (0.,0.,200.)  # endpoint phase, engineering cohesive shear and stress
close = np.testing.assert_allclose


def save(output, name, rows):
    with (output/(name+".csv")).open("w") as stream:
        writer = csv.DictWriter(stream,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def H(d):
    return 12*d*(1+d)/(1-d)**2


def F(d):
    return H(d)/(1+H(d))


def slope(d):
    return 12*(1+3*d)/(1-d)**3/(1+H(d))**2


def energy(d,a):
    if d == 0:
        assert a == 0
        return 0.
    return .5*G*a*a/H(d)


def equilibrium(lo,hi,force):
    # Solve the stationarity inequality by monotonicity of the eliminated drive.
    def unstable(d):
        return slope(d)*force**2 > 2*G*Kf
    if not unstable(lo):
        return lo
    assert not unstable(hi)
    for _ in range(64):
        mid = .5*(lo+hi)
        if unstable(mid):
            lo = mid
        else:
            hi = mid
    return hi


def advance(old,dt,g):
    d,a,t = old
    h = dt/2
    B = eta/(eta+G*h)
    force = (t+G*a+h*G*g)*B
    initial_excess = slope(d)*force**2/(2*G)-Kf
    m = equilibrium(d,.5*(1+d),force)
    am = F(m)*force/G
    q = (am/B-a)/h
    tm = B*(t+h*G*(g-q))
    y = slope(m)*force**2/(2*G)
    dp,ap,tp = 2*m-d,2*am-a,2*tm-t
    stored = energy(dp,ap)
    change = stored-energy(d,a)
    remainder = tm*(ap-a)-change-y*(dp-d)
    obstacle = (dp-d)*(Kf-y)
    work = dt*g*tm
    bulk_loss = dt*tm**2/eta
    spring_loss = dt*G*tm*am/eta
    increment = (tp**2-t*t)/(2*G)+change+Kf*(dp-d)
    defect = work-increment-bulk_loss-spring_loss
    assert d<=m<=.5*(1+d) and d<=dp<1. and abs(obstacle)<1.e-12
    assert abs(defect-remainder+obstacle)<1.e-12
    return dict(dm=m,tm_Pa=tm,am=am,q_per_s=q,Y_Pa=y,dp=dp,tp_Pa=tp,ap=ap,stored=stored,
                excess_Pa=initial_excess,work=work,bulk_loss=bulk_loss,spring_loss=spring_loss,
                remainder=remainder,obstacle=obstacle,physical_defect=defect)


def compare(row,values):
    dt,g,it,m,tm,am,q,y,kkt,residual,dp,tp,ap,stored = values
    expected = [row[key] for key in ("dm","tm_Pa","am","q_per_s","Y_Pa","dp","tp_Pa","ap","stored")]
    close([m,tm,am,q,y,dp,tp,ap,stored],expected,rtol=1.e-9,atol=1.e-10)
    close(residual,1-y/Kf,atol=1.e-10,rtol=1.e-9)
    assert kkt<1.e-8 and it<32
    return kkt


def point_tests(lines,dest):
    results, checks, invalid, actions = [], [], [], {}
    for line in lines:
        kind,*fields = line.split()
        if kind=="invalid":
            invalid.append(dict(input_a=fields[0],rejected=int(fields[1])))
        if kind=="point":
            T,d,Z,a,q,t,y,stored,da,dq,dy = map(float,fields)
            load = T-125.
            close(Z,load,atol=1.e-10,rtol=1.e-9)
            exact = F(d)*load/G
            close([a,q,t,y,stored],[exact,exact/.2,T-G*exact,slope(d)*load**2/(2*G),
                                    energy(d,exact)],rtol=1.e-9,atol=1.e-10)
            if d>0 and load:
                close([a,q,stored,a/H(d)],[exact,exact/.2,energy(d,exact),(t-125.)/G],
                      rtol=1.e-9,atol=0.)
            if not d:
                assert a==q==stored==0.
                close(t,T,rtol=0.,atol=1.e-10)
            if not load:
                assert abs(a)+abs(q)+abs(y)<1.e-12
            # Analytic mixed action. The predictor varies by 200 Pa, resistance by 70 Pa.
            curvature = slope(d)*(3/(1+3*d)+3/(1-d)-2*12*(1+3*d)/(1-d)**3/(1+H(d)))
            ds = (.17*slope(d)*load+130*F(d))/G
            close([da,dq,dy],[ds,ds/.2,(.17*curvature*load**2+260*slope(d)*load)/(2*G)],
                  rtol=1.e-9,atol=1.e-10)
            actions[T,d] = np.array([da,dq,dy])
            results.append(dict(T_Pa=T,f_Pa=125,d=d,am=a,q_per_s=q,tm_Pa=t,Y_Pa=y,energy_Pa=stored,
                                a_over_H=a/H(d) if d else "",da=da,dq=dq,dY=dy))
        if kind=="tangent":
            T,d,eps,*fd = map(float,fields)
            exact = actions[T,d]
            error = abs(fd-exact)
            checks.append(dict(T_Pa=T,d=d,epsilon=eps,slip_error=error[0],q_error=error[1],Y_error=error[2],
                               scaled=max(error/(1.e-10+1.e-9*abs(exact)))))
    assert len(results)==24 and len(checks)==24 and len(invalid)==2 and invalid[0]["rejected"]
    for row in checks:
        if row["epsilon"]==2.e-6:
            assert row["scaled"]<=1.,row
    differences = []
    for T in (900.,-900.,125.,0.):
        for delta in (1.e-3,1.e-6,1.e-9,1.e-12):
            minimizer = F(delta)*(T-125)/G
            minimum = .5*G*minimizer**2+energy(delta,minimizer)-(T-125)*minimizer
            fd = -minimum/delta
            target = 12*(T-125)**2/(2*G)
            differences.append(dict(T_Pa=T,delta=delta,right_Pa=fd,target_Pa=target,error_Pa=abs(fd-target)))
            if delta==1.e-12:
                close(fd,target,rtol=1.e-9,atol=1.e-10)
    save(dest,"points",results)
    save(dest,"tangents",checks)
    save(dest,"invalid",invalid)
    save(dest,"right",differences)
    print("Intact parent checks",invalid)


def uniform_tests(data,dest):
    controls, convergence = [], []
    for i,ratio in enumerate([0.,.8,.999999,1.,1.000001,1.6]):
        g = (sqrt(5.e5*ratio)-160.)/2.e5
        row = advance(parent,.5,g)
        kkt = compare(row,data[f"ratio{i}"])
        if ratio!=1:
            assert (row["dp"]>0.) == (ratio>1)
        controls.append(dict(ratio=ratio,g_per_s=g,cpp_kkt=kkt,**row))
    reverse = advance((0.,0.,-200.),.5,-rate)
    compare(reverse,data["reverse"])
    for k in ("dm","dp","Y_Pa","stored","work","remainder"):
        close(reverse[k],controls[-1][k],atol=1.e-12)
    for k in ("q_per_s","tm_Pa","am","tp_Pa","ap"):
        assert reverse[k] == -controls[-1][k]
    controls.append(dict(ratio=1.6,g_per_s=-rate,cpp_kkt=data["reverse"][8],**reverse))
    for key,clean in [("veto","1_0"),("retry","2_0"),("finish","2_1")]:
        np.testing.assert_array_equal(data[key],data[clean])
    steady = eta*rate
    onset = eta/G*log((steady-parent[2])/(steady-critical))
    force = steady+(parent[2]-steady)*exp(-G*.5/eta)
    target = equilibrium(0.,.5,force)
    ta = F(target)*force/G
    tt = force-G*ta
    print("Continuous",onset,target,tt,ta,energy(target,ta))
    for j in range(11):
        n = 2**j
        dt = .5/n
        history = parent
        path = []
        errors = []
        for i in range(n):
            row = advance(history,dt,rate)
            if n<=64:
                errors.append(compare(row,data[f"{n}_{i}"]))
            path.append(row)
            history = row["dp"],row["ap"],row["tp_Pa"]
        first = next(i for i,r in enumerate(path) if r["excess_Pa"]>0.)
        assert first==next(i for i,r in enumerate(path) if r["dp"]>0.)
        totals = {k:fsum(r[k] for r in path) for k in
                  ("work","bulk_loss","spring_loss","remainder","obstacle","physical_defect")}
        close(totals["physical_defect"],totals["remainder"]-totals["obstacle"],atol=1.e-11)
        d,a,t = history
        convergence.append(dict(steps=n,dt_s=dt,first_trial_s=dt*(first+.5),
                                excess_Pa=path[first]["excess_Pa"],first_endpoint_s=dt*(first+1),
                                d=d,d_error=d-target,t_Pa=t,t_error_Pa=t-tt,a=a,a_error=a-ta,
                                stored=energy(d,a),bulk=t*t/(2*G),fracture=Kf*d,
                                cpp_kkt=max(errors) if errors else "",**totals))
    save(dest,"onset",controls)
    assert abs(convergence[-1]["d_error"]) < 1.e-4
    save(dest,"time",convergence)


if __name__=="__main__":
    root,dest = map(Path,sys.argv[1:])
    def read(ranks,rank):
        return (root/f"assemble-8-{ranks}/output/stage7-{rank}.txt").read_text().splitlines()
    point_tests(read(1,0),dest)
    def history(lines):
        return {r[1]:list(map(float,r[2:])) for r in map(str.split,lines) if r[0]=="uniform"}
    data = history(read(1,0))
    uniform_tests(data,dest)
    cols = "dt_s g iterations dm tm_Pa am q_per_s Y_Pa kkt row_per_mass dp tp_Pa ap stored".split()
    save(dest,"uniform_cpp",[dict(case=key,**dict(zip(cols,a))) for key,a in data.items()])
    for rank in range(2):
        other = history(read(2,rank))
        for key in data:
            close(data[key],other[key],rtol=1.e-9,atol=1.e-10)
    print("Uniform scalar and actual FE checks passed")
