"""Independent sparse Q2 equations and MPFR signed midpoint response."""
import sys
from pathlib import Path
import gmpy2 as mp
import numpy as np
from fixtures import G, Profile, m, precision, target
from phase import compliance
from cut import Cut

h = precision(".125")
wall_motion = precision(".000965")
loads = [0]*4+[wall_motion, -3*wall_motion]
factors = [precision(".9"), precision(1), precision("1.000001")]


def signed(theta, S, drive):
    """Bisect in physical velocity using the fixed-wall Schur complement."""
    a, b, damping = map(mp.mpfr, (.009, .010, 4203173.4))
    dc = mp.mpfr(1.e-6)
    time, parent, stiffness, rhs = map(lambda x: mp.mpfr(str(x)), (h, theta, S, abs(drive)))

    def age(speed, duration):
        x = duration*speed/dc
        return parent*mp.exp(-x)-duration*mp.expm1(-x)/x if x else parent+duration

    def traction(speed):
        argument = speed*mp.exp((mp.mpfr(.75)+b*mp.log(age(speed, time)))/a)/(2*dc)
        return 70_000_000*a*mp.asinh(argument)+damping*speed

    lo, hi = 0, rhs/time
    for _ in range(300):
        v = (hi+lo)/2
        if time*v+stiffness*traction(v) < rhs:
            lo = v
        else:
            hi = v
    sign = 1 if drive >= 0 else -1
    return [precision(str(x)) for x in (sign*v, sign*traction(v), age(v,time), age(v,2*time))]


def operator(data):
    s = Profile(int(data["n"]), "Q2", int(data["order"]))
    return Cut(s, compliance(s.P@data["D"], m))


def propagate(data):
    """Eliminate free global Q2 nodes, retaining one specified top displacement."""
    cut = operator(data)
    t, A = data["t"], data["A"]
    absolute, slip, travel = data["absolute"], target, data["travel"]
    theta, work = precision(1), precision(0)
    for displacement in loads:
        local = cut.inventory(t, A)
        rhs = -(cut.D.T@(cut.w*(t/G-local)))[:-1]
        free = cut.refine(cut.fixed, rhs)+cut.unit*displacement/cut.unit[-1]
        drive = cut.w@local+cut.B@free
        v, force, middle, theta = signed(theta, cut.S, drive)
        strain = cut.D@(free-cut.response*force)
        hq = local+cut.F*(strain-force/G)
        t = t+2*G*(strain-hq)
        A = A+2*hq
        slip += 2*h*v
        travel += abs(2*h*v)
        absolute = absolute+2*abs(hq)
        work += 2*h*v*force
        residual, T = cut.stress_rows(t)
        assert np.max(abs(residual)) < 2.e-12 and abs(cut.w@A-slip) < 1.e-16
        yield dict(t=t, A=A, absolute=absolute, slip=slip, travel=travel, work=work, T=T,
                   age=theta, midpoint_age=middle, rate=v, force=force, energy=cut.storage(t,A))

    t, A, slip = data["t"], data["A"], target
    for factor in factors:
        t, A, _ = cut.elastic(t, A, factor*target-slip)
        slip = factor*target
        yield dict(t=t, A=A, T=cut.stress_rows(t)[1], slip=slip, energy=cut.storage(t,A))


if __name__ == "__main__":
    for path in sorted(Path(sys.argv[1]).glob("matched*.npz")):
        with np.load(path) as data:
            print(path.stem)
            for i, step in enumerate(propagate(data)):
                print(i+1, *(float(step[key]) for key in ("slip","T","energy")), float(step.get("rate",0)))
