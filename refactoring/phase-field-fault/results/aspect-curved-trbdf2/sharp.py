"""Repeat the Stage 9D signed sharp hold, with independent ODE integration."""
import csv
import os
from math import sinh
from pathlib import Path
import sys
import numpy as np
from scipy.integrate import solve_ivp

base = Path(__file__).resolve().parent.parent/"endpoint-equilibrium"
sys.path.insert(0,str(base))
from evolution import Section, State, step

J = 128.92169886552686
old = State(.0015125013121106894,1.9253445841168995,.00301989515566147/2)
section = Section("signed",J,1.,1.)
duration = 1.


def reference(tol):
    def rhs(t,state):
        U,theta = state[:2]
        f = 2.e6*(old.wall-U)-1.e6*U/J
        V = .0002*sinh(f/3)*np.exp(-4)/(.1*theta)**(2/3)
        return V,1-1000*abs(V)*theta,abs(V),f*V
    sol = solve_ivp(rhs,(0,duration),[old.U,old.age,0.,0.],method="Radau",rtol=tol,
                    atol=tol*np.array([1.e-5,.01,1.e-7,1.e-7]),dense_output=True)
    assert sol.success
    return sol.sol


def control(method,n,ref):
    state = old
    loss = positive = negative = internal = end = defect = 0.
    for j in range(n):
        record = step(section,method,state,old.wall,duration/n)
        g = record.stages[0 if method=="M" else 1]
        at = .5 if method=="M" else 2-np.sqrt(2)
        for obs,t in ((g,(j+at)/n),(record.end,(j+1)/n)):
            U = ref(t)[0]
            error = abs(obs.friction-2.e6*(old.wall-U)+1.e6*U/J)
            if obs is g:
                internal = max(internal,error)
            else:
                end = max(end,error)
        positive += record.positive
        negative += record.negative
        loss += record.friction
        defect += record.defect
        state = record.end.state
    return dict(method=method,n=n,U=state.U,age=state.age,positive=positive,negative=negative,
                travel=positive+negative,work=loss,defect=defect,internal=internal,endpoint=end)


if __name__=="__main__":
    coarse,ref = reference(1.e-9),reference(1.e-11)
    assert max(abs(ref(1)-coarse(1)))<1.e-8
    data = [control(method,n,ref) for method in ("M","TR") for n in (4,16,64,256,1024,4096,8192)]
    for label,sol in (("ref9",coarse),("ref11",ref)):
        U,age,travel,work = sol(1)
        data.append(dict(method=label,n=0,U=U,age=age,travel=travel,work=work))
    with (Path(os.environ["t"])/"controls/sharp.csv").open("w") as stream:
        writer = csv.DictWriter(stream,list(data[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
