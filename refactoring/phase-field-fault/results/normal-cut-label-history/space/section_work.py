"""Couple the in-tree section ODE to its passive cut work integral (J/m)."""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import bmat, csc_matrix

from section import ODE, inverse


def continuous(model, tolerance):
    """The last state component integrates fᵀ D V and never feeds back."""
    ode = ODE(model)

    def rhs(t, state):
        y = state[:-1]
        f, theta, _ = ode.unpack(y)
        v = inverse(f, model.P @ theta)[0]
        return np.r_[ode.evaluate(t, y), model.ds @ (f*v)]

    def jacobian(t, state):
        y = state[:-1]
        f, theta, _ = ode.unpack(y)
        v, df, da = inverse(f, model.P @ theta)
        # Age coordinates are logarithmic at stations and linear in P.
        work = np.zeros_like(y)
        work[:ode.n] = model.ds * (v + f*df)
        work[ode.n:ode.n+ode.l] = ((model.ds*f*da) @ model.P) * theta
        return bmat([[ode.jacobian(t, y), None],
                     [csc_matrix(work), csc_matrix((1, 1))]], format="csc")

    initial = np.r_[ode.initial, 0.]
    segments = []
    for start, stop, slope in [(0., .25, 8.), (.25, .5, -8.)]:
        ode.slope = slope
        part = solve_ivp(rhs, (start, stop), initial, method="BDF", jac=jacobian,
                         rtol=tolerance, atol=.03*tolerance, dense_output=True, max_step=.002)
        if not part.success:
            raise RuntimeError(part.message)
        segments.append(part)
        initial = part.y[:, -1]
    return segments
