"""Independent peak-phase ODE in imposed stress, and a tiny-slip quadrature."""
from math import exp, log, sinh, sqrt
from pathlib import Path
import sys

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq

from obstacle import branch, cohesion, unit
from experiments import K, a, b, radiation
from front import save
from reference import section  # Stage 10B first integral U(D), dU/dD, rho(D)

ramp = 500.
marker = .01  # micrometres
clocks = {6: (89.5, 90.), 70: (90., 135., 139.25)}


def speed(N, f, age):
    """Invert in radiation stress, without log-rate iteration or a velocity floor."""
    star = 2*exp(-(.75+b*log(age))/a)
    def residual(damping):
        return damping-radiation*star*sinh((f-damping)/(N*a))
    return brentq(residual, 0., f, xtol=1.e-80)/radiation


def integrate(N, order, tolerance, ceiling):
    equilibrium = section(order)

    def values(x, state):
        peak, age = state[:2]
        U, slope, rho = equilibrium(peak)
        root = sqrt(1+peak)
        loss = peak*(1+1/(1+root))/root
        f = x-K*U+cohesion*loss
        return U, slope, rho, loss, f, speed(N, f, age)

    def derivative(x, state):
        U, slope, rho, _, f, V = values(x, state)
        return np.array([V/slope, 1-V*state[1], cohesion*rho*V,
                         (f-radiation*V)*V, radiation*V**2, ramp*U])/ramp

    def ten_nm(x, state):
        return equilibrium(state[0])[0]-marker

    # x=S-c0 in MPa. Resolve even the early radiation integral, O(1e-52).
    times = np.array(clocks[N])-cohesion
    absolute = tolerance*np.array([1.e-30, .01, 1.e-26, 1.e-27, 1.e-56, 1.e-27])
    result = solve_ivp(derivative, (0., times[-1]), [0., 1., 0., 0., 0., 0.],
                       events=ten_nm, method="DOP853", atol=absolute, rtol=tolerance,
                       first_step=1.e-4, max_step=ceiling, dense_output=True)
    assert result.success and len(result.t_events[0]) == 1
    for label, x in [("clock", x) for x in times]+[("10nm", result.t_events[0][0])]:
        state = result.sol(x)
        U, _, rho, loss, f, V = values(x, state)
        S = cohesion+x
        T = S-K*U
        stored, friction, radiation_work, integral = state[2:]
        slip_work = S*U-.5*K*U**2-integral
        ledger = slip_work-stored-friction-radiation_work
        assert abs(ledger) < 5.e-10*slip_work
        if label == "10nm":
            assert abs(U-marker) < 1.e-14
        yield dict(N=N, order=order, rtol=tolerance, ceiling=ceiling, steps=len(result.t)-1,
                   label=label, time=(S-70)/ramp, S=S, T=T, U=U, V=V, age=state[1], f=f,
                   peak=state[0], p=loss*unit/U, p_fit=branch.reduction(U)*unit/U,
                   spring=.5*cohesion*rho*U, surface=stored-.5*cohesion*rho*U,
                   friction=friction, radiation=radiation_work, slip_work=slip_work,
                   balance=ledger)


def check(out):
    rows = [row for order, tol, ceiling in ((16, 2.e-9, .25), (48, 2.e-12, .0625))
            for N in clocks for row in integrate(N, order, tol, ceiling)]
    save(out, "continuous", rows)
    count = len(rows)//2
    for coarse, fine in zip(rows[:count], rows[count:]):
        for key in ("time", "S", "U", "V", "age", "p", "friction", "radiation", "surface"):
            assert abs(coarse[key]/fine[key]-1) < 5.e-8, (key, coarse, fine)
        assert abs(fine["p_fit"]-fine["p"]) < 1.e-9
        if fine["label"] == "10nm":
            assert abs(fine["T"]-{6: 89.82703, 70: 139.17743}[fine["N"]]) < 5.e-6
        if fine["N"] == 70 and fine["S"] == 90:
            def approximate(t):
                return 2*exp(-.75/a)*(1+t)**(-b/a)*sinh(ramp*t/(70*a))
            slip, error = quad(approximate, 0., .01, epsabs=1.e-40, epsrel=2.e-13)
            velocity = approximate(.01)
            save(out, "tiny", [dict(U=slip, V=velocity, quadrature=error,
                                    U_relative=slip/fine["U"]-1, V_relative=velocity/fine["V"]-1)])
            assert max(abs(slip/fine["U"]-1), abs(velocity/fine["V"]-1)) < 2.e-11
    return rows[count:]


if __name__ == "__main__":
    check(Path(sys.argv[1]))
