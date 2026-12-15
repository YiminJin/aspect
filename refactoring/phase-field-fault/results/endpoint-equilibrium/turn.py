"""Independent slip reversal. Integrate the inverted law until V=0, then verify retention."""
from pathlib import Path
import sys
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from math import exp, sinh

from coupled import tiny_growth
from endpoint import Slab, loading, save, check, advance
from evolution import aging, strength, State
from line import section_data, reference

duration = 1/1024


def event(slab, loaded, n, tol):
    age = aging(10.,.0006,1.)
    wall = float(loaded["wall"]+.5e-6*strength("signed",.0006,age))
    # Build the increasing branch in slip space. At a different temporal
    # resolution this reference still has the same physical phase row tests.
    U = np.linspace(.003,.00300065,n+1)
    reactions = [loaded["T"]]
    field = loaded
    for value in U[1:]:
        field,_ = tiny_growth(slab,field,value)
        reactions.append(field["T"])
    reaction = CubicSpline(U,reactions)

    def force(t,y):
        return 2.e6*(wall*(1-t/2)-y[0])-reaction(y[0])
    force.terminal = True
    force.direction = -1
    def ode(t,y):
        u,theta = y[:2]
        f = force(t,y)
        v = .0002*sinh(f/3)*exp(-4)/(.1*theta)**(2/3)
        return [v,1-abs(v)*theta/.001,f*v,-1.e6*wall*(wall*(1-t/2)-u)]
    sol = solve_ivp(ode,(0.,.01),[.003,age,0.,0.],method="DOP853",events=force,dense_output=True,
                    rtol=tol,atol=tol*np.array([1.e-7,.1,1.e-6,1.e-5]),max_step=.0002)
    assert sol.success and sol.status==1
    turn = sol.t[-1]
    u,theta,fric,work = sol.sol(duration)
    peak,age_at_peak = sol.y[:2,-1]
    assert turn>duration and U[0]<peak<U[-1]
    retained,row = tiny_growth(slab,loaded,peak)
    discrepancy = float(abs(retained["T"]-reaction(peak)))
    assert discrepancy<1.e-7
    model,signs = section_data(slab,retained,"signed")
    # The rest of this unloading segment is monotone. Reparameterize the
    # interval by physical seconds and keep J at the new obstacle solution.
    def returning(t,y):
        f = 2.e6*(wall*(1-t/2)-y[0])-1.e6*y[0]/model.J
        v = .0002*sinh(f/3)*exp(-4)/(.1*y[1])**(2/3)
        return v,1-abs(v)*y[1]/.001
    ret = solve_ivp(returning,(turn,1.),[peak,age_at_peak],rtol=tol,atol=[1.e-8*tol,.01*tol],method="Radau")
    assert ret.success and np.all(np.diff(ret.y[0])<=1.e-14)
    entry = State(*ret.y[:,-1],wall/2)
    after,hold = reference(model,entry,wall/2,tol)
    for value in (entry.U,after.U):
        test,r = advance(slab,retained,value)
        assert r["failed"]==-1
    return dict(cells=slab.s.cells,samples=n,tol=tol,travel=u-.003,age=theta,fric=fric,work=work,
                turn=turn,peak=peak,J=model.J,traction_error=discrepancy,kkt=row["kkt"],
                growth=max(retained["D"]-loaded["D"]),hold_travel=hold["travel"],
                hold_fric=hold["fric"],final_age=after.age)


if __name__=="__main__":
    base,out = map(Path,sys.argv[1:3])
    rows = []
    for mesh in ("base-1024","fine-2048"):
        slab = Slab(base,mesh,"Q2")
        loaded = list(loading(slab,6))[-1][1]
        for n,tol in ((8,1.e-9),(16,1.e-11)):
            rows.append(event(slab,loaded,n,tol))
            save(out,"turn",rows)
