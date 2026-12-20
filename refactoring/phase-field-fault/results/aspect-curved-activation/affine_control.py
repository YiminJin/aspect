"""Nonlinear fixed-profile control with an affine drive and exact steady particular solution."""
from mpmath import mp
from section_time import T, V0, eta, capacity, law, speed, update_age, implicit, write

mp.dps = 105


def response(n,offset,tolerance):
    # V0=1 micrometre/s, theta=Dc/V0=1 s. Only the initial
    # inventory changes between zero and nonzero offsets (in Pa).
    steady = law(V0,mp.one)
    c = capacity
    dt = T/n
    def drive(t):
        return c*steady+V0*t
    u = -c*offset
    theta = mp.one
    f = steady+offset
    for j in range(n):
        t = dt*j
        vm,fm,_ = implicit(c,drive(t+dt/2),u,theta,dt/2,True,tolerance)
        u += dt*vm
        theta = update_age(theta,vm,dt)
        force = (drive(t+dt)-u)/c
        rate = speed(force,theta)
        residual = force-2*fm+f
        defect = fm*(drive(t+dt)-drive(t))-c*(force**2-f**2)/2-fm*dt*vm
        assert abs(law(rate,theta)-force)<mp.mpf("1e-51")
        yield dict(n=n,step=j+1,offset=offset,mid=fm-steady,end=force-steady,
                   midpoint_rate=vm-V0,endpoint_rate=rate-V0,age=theta-1,
                   identity=residual,defect=defect,heat=dt*(fm-eta*vm)*vm)
        f = force


if __name__=="__main__":
    for name,tolerance in (("steady-before","1e-73"),("steady","1e-106")):
        records = [item for offset in (0,1000) for item in response(16,offset,mp.mpf(tolerance))]
        write(name,records)
        worst = max(abs(r["identity"]) for r in records)
        if name=="steady":
            assert worst<mp.mpf("1e-60")
        else:
            assert worst>mp.mpf("1e-60")
