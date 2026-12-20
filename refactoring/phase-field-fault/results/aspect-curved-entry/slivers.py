"""Separate coordinate generation, FE basis cancellation and normal integration on two grazing rays."""
import csv
from entry_limits import native as runs
import numpy as np
from check_entry import root, Plane, table, read, recover, G, peak
from plane import wide, magnitude, ell


def integrate_corner(foot, edge, d, upper, order):
    """Independent ray ending at a right corner. Work in ell units.

    The entry basis uses (1-u)^2. Compute 1-u as a distance from the
    right face. The transverse factor is (1-v)^2 above and v^2 below.
    """
    t = (wide(foot)-wide("1.5"))/wide("2.5")
    p = 16*wide(".08")*t*t*(1-t)**2
    dd = 32*wide(".08")*t*(1-t)*(1-2*t)/wide("2.5")
    height = 40*wide(".08")*t**3*(wide(1)/3-t/2+t*t/5)
    left = height+(wide(foot)-edge)/p
    right = wide(1)/3 if upper else 0
    assert left<right and (left>0 if upper else left>-wide(1)/3)
    q,w = np.polynomial.legendre.leggauss(order)
    y = left+(right-left)*(q.astype(wide)+1)/2
    g = np.sqrt(1+p*p)
    J = 1-dd*(y-height)/(g*g)
    phase = d*(3*p*(y-left))**2*((1-3*y) if upper else (1+3*y))**2
    H = magnitude*phase*(1+phase)/(1-phase)**2
    return g*ell*(right-left)/2/G*(w@(H/(1+H)/J**3))


def all_stages(o):
    """Count every strict comparison, including repeated stages, at independently clipped points."""
    stages, failures = [], []
    for name,last in runs.items():
        with (root/f"{name}-{last}.csv").open() as stream:
            stages.extend(csv.DictReader(stream))
    results = []
    for record in stages:
        name,step,k = record["run"],int(record["step"]),int(record["stage"])
        pair = read(root/name/"stage"/f"step{step:04}.bin",o)
        side = (pair.mid,pair.end)[k]
        s,keys = side.s,side.keys
        d = o.N@s.d
        H = magnitude*d*(1+d)/(1-d)**2
        F = H/(1+H)
        Z = o.B@s.u+o.metric.cos2*s.shear/G
        C = o.integral(F*o.R)/G
        drive = o.integral(F*Z)[keys]
        force = (s.f*C)[keys]
        slip = s.slip[keys]
        relative = abs(side.C[keys]/C[keys]-1)
        residual = abs(drive-force-slip)/(abs(drive)+abs(force)+abs(slip))
        assert np.isfinite(residual).all() and min(C[keys])>0
        for j in np.flatnonzero((relative>=1.e-11)|(residual>=1.e-11)):
            key = keys[j]
            failures.append(dict(run=name,step=step,stage=k,key=key,capacity=relative[j],
                                 equation=residual[j],C=side.C[key],absolute=abs(side.C[key]-C[key])))
        results.append(dict(run=name,step=step,stage=k,count=len(keys),
                            capacity=max(relative),capacity_key=keys[np.argmax(relative)],
                            equation=max(residual),equation_key=keys[np.argmax(residual)],
                            failed_capacity=sum(relative>=1.e-11),failed_equation=sum(residual>=1.e-11)))
    table(root/"clipping.csv",results)
    table(root/"failed-rays.csv",failures)


def examine():
    free = Plane()
    all_stages(free)
    native = Plane(samples=root/"rising/stage/geometry0.txt")
    results = []
    for name,step in (("rising",103),("two",104),("offset",105),("shorter",103)):
        mid = read(root/name/"stage"/f"step{step:04}.bin",native).mid
        s = mid.s
        def moments(plane):
            f = recover(plane,s)
            C = plane.integral(f["F"]*plane.R)/G
            Z = plane.integral(f["F"]*f["Z"])
            weights = (plane.rays.line*plane.R/G)
            return C, Z, f["F"], weights
        C,Z,F,w = moments(free)
        c,z,f,W = moments(native)
        key = mid.keys[np.argmax(abs(C[mid.keys]/mid.C[mid.keys]-1))]
        cell = np.unique(native.cell[(native.station==key)&(f>0)])
        assert len(cell)==1 and key in (1303,1315)
        i = 4086 if key==1315 else 3768
        assert cell[0]==i//9 and np.count_nonzero(s.d[i//9*9:i//9*9+9])==1
        view = (native.station==key)&(f>0)
        def equation(rhs,cap):
            v = rhs[key]
            r = cap[key]*s.f[key]
            return abs(v-r-s.slip[key])/(abs(v)+abs(r)+abs(s.slip[key]))
        def value(foot,order=32):
            return integrate_corner(foot,wide(5)/3,s.d[i],key==1315,order)
        foot = native.rays.foot[key]
        fresh = free.rays.foot[key]
        accurate = value(foot)
        actual = mid.C[key]
        result = dict(run=name,step=step,row=i,key=key,C=actual,foot=foot,delta_foot=foot-fresh,
                      phase=s.d[i],force=s.f[key],absolute=abs(actual-C[key]),count=view.sum(),
                      independent=abs(actual/C[key]-1),matched=abs(actual/c[key]-1),
                      free_equation=equation(Z,C),matched_equation=equation(z,c),
                      points_only=abs(actual/(W[view]@F[view])-1),
                      weights_only=abs(actual/(w[view]@f[view])-1),
                      ideal_mesh=abs(actual/accurate-1),shift=abs(value(fresh)/accurate-1),
                      normal=abs(value(foot,6)/accurate-1))
        print(name,*(f"{k}={float(v):.5g}" for k,v in result.items() if k!="run"),flush=True)
        assert result["count"]==6 and result["independent"]>1.e-11 and result["matched"]<1.e-11
        assert result["matched_equation"]<1.e-11 and result["normal"]<1.e-13
        results.append(result)
    table(root/"slivers.csv",results)


if __name__=="__main__":
    examine()
