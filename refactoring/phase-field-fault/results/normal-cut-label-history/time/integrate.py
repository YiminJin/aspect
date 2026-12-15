"""Verify discrete replay, then build independent adaptive trajectories."""
from pathlib import Path
import csv
import gzip
import pickle
import resource
import sys
from time import process_time, monotonic
import numpy as np
from scipy.integrate import solve_ivp
from section import results, Model, ODE, maximum, multiplier


def table(out, rows):
    with open(out, "w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k:format(x,".13g") if isinstance(x,float) else x for k,x in row.items()})


def validate(out):
    model = Model(55, False)
    with gzip.open(results/"normal-cut-signed-work"/"profiles.csv.gz", "rt") as f:
        archived = np.array(sorted([float(row[k]) for k in ("time","x","rate","traction","age")]
                                   for row in csv.DictReader(f) if row["case"]=="t55-32")).reshape(32, -1, 5)
    parent = model.initial()
    slip = np.zeros_like(model.x)
    rows=[]
    for i, data in enumerate(archived):
        trial = model.trial(parent, .5/32)
        parent = trial.end
        np.testing.assert_allclose(parent.t, data[:, 0])
        np.testing.assert_allclose(model.x, data[:, 1], rtol=0., atol=1.e-13)
        slip += data[:, 2]*1.e6/64
        u = model.L*multiplier(parent.t)-model.S@parent.f
        rows.append(dict(step=i+1, time_s=parent.t, velocity_m_s=maximum(data[:,2]-trial.v*1.e-6),
                         force_Pa=maximum(data[:,3]-1.e6*parent.f), age_s=maximum(data[:,4]-model.P@parent.theta),
                         slip_um=maximum(u-slip)))
    table(out/"replay.csv",rows)
    for key,tol in [("velocity_m_s",1.e-10), ("force_Pa",.1), ("age_s",1.e-8), ("slip_um",1.e-5)]:
        error = max(r[key] for r in rows)
        print(key,error,flush=True)
        assert error < tol


def solve(model, method, tol):
    ode = ODE(model)
    # Exercise the log age tangent at a nontrivial state independent of a
    # trajectory. All speeds are strictly positive in the derivative test.
    state = ode.initial.copy()
    state[:ode.n] = 55.
    if model.own:
        state[ode.n+ode.l:] = 54.
    d = np.random.default_rng(48).normal(size=len(state))
    eps = 1.e-5
    action = ode.jacobian(0,state)@d
    fd = (ode.evaluate(0,state+eps*d)-ode.evaluate(0,state-eps*d))/(2*eps)
    error = np.linalg.norm(fd-action)/np.linalg.norm(action)
    assert error<1.e-7
    init = ode.initial
    parts = []
    cpu, wall = process_time(), monotonic()
    for start,end,slope in [(0.,.25,8.), (.25,.5,-8.)]:
        ode.slope = slope
        sol = solve_ivp(ode.evaluate, (start,end), init, method=method, jac=ode.jacobian,
                        rtol=tol, atol=.02*tol, dense_output=True, max_step=.002)
        assert sol.success, (sol.message, sol.t[-1])
        init = sol.y[:,-1]
        parts.append(sol)
    return parts, dict(amplitude_MPa=model.amplitude, rule=model.rule, method=method, rtol=tol,
                       accepted=sum(len(sol.t)-1 for sol in parts), evaluations=sum(sol.nfev for sol in parts),
                       factor=sum(sol.nlu for sol in parts), cpu_s=process_time()-cpu, elapsed_s=monotonic()-wall,
                       rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024, jac_error=error)


def prefix(model):
    return f"{model.amplitude}-{model.rule}"


plans = {"fine": ("BDF",2.e-9), "coarse": ("BDF",1.e-7), "cross": ("Radau",1.e-8)}


if __name__=="__main__":
    out=Path(sys.argv[1])
    validate(out)
    costs=[]
    for test,(method,tol) in plans.items():
        for amplitude in (55,110):
            for own in (False,True):
                model=Model(amplitude,own)
                print(test,prefix(model),flush=True)
                solution, cost=solve(model,method,tol)
                print(cost,flush=True)
                with open(out/f"{prefix(model)}-{test}.pickle", "wb") as f:
                    pickle.dump(solution,f,protocol=5)
                costs.append(cost)
                table(out/"adaptive_cost.csv",costs)
