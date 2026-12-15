"""Velocity-controlled, elastic transverse stack. All external quantities in SI."""
from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from profiles import G

a, b = .010, .015
pressure = 50.e6
Dc, speed, reference_speed = .008, 1.e-9, 1.e-6
mu0 = .6
radiation = 2670 * 3464 / 2
year = 365.25 * 86400
direct = a * pressure


def friction(rate, age):
    coefficient = mu0 + b*np.log(age*reference_speed/Dc)
    argument = rate/(2*reference_speed) * np.exp(coefficient/a)
    return direct*np.arcsinh(argument) + radiation*rate


@dataclass
class History:
    seconds: np.ndarray
    rate: np.ndarray
    age: np.ndarray
    slip: np.ndarray
    shear: np.ndarray
    work: np.ndarray
    dissipation: np.ndarray
    evaluations: int


def balance(age_change, elastic, fractions, nominal):
    """Invert all asinh laws with one scalar shear, imposing the weighted speed.

    Inputs are theta/(Dc/nominal)-1 and elastic shear/(ap).
    Return V/nominal-1 and the dimensionless total shear. Subtract a
    common elastic offset before forming small transverse differences.
    """
    log_scale = np.log(nominal/reference_speed) + (mu0+b*np.log(reference_speed/nominal))/a
    damping = radiation*nominal/direct
    cost = (b/a)*np.log1p(age_change) + elastic
    deviation = np.zeros_like(cost)
    shear = log_scale
    # Fixed-point corrections for radiation and the negative exponential
    # of sinh. Their smallness is checked throughout the accepted solution.
    for iteration in range(6):
        loss = damping*(1+deviation)
        argument = shear - elastic - loss
        if np.min(argument) < 10:
            raise ArithmeticError("outside the high-compression inverse iteration")
        score = -cost - loss + np.log1p(-np.exp(-2*argument))
        shift = np.max(score, axis=-1, keepdims=True)
        excess = np.expm1(score-shift)
        mean = excess @ fractions
        shear = log_scale - shift - np.log1p(mean[..., None])
        updated = (excess-mean[..., None])/(1+mean[..., None])
        if np.max(abs(updated-deviation)) < 5.e-14:
            return updated, shear.squeeze(-1)
        deviation = updated
    raise ArithmeticError("local rate iteration did not converge")


def integrate(column, times, seed, ceiling=.5, tolerance=1.e-10, method="DOP853"):
    """Integrate departures from uniform slip in local slip-distance units."""
    weights = column.weights
    nominal = speed / weights.sum()
    fractions = weights / weights.sum()
    stiffness = column.stiffness * Dc/direct
    center = np.argmin(abs(column.position))
    n = len(weights)
    initial = np.zeros(2*n+2)
    initial[:n] = seed*np.sign(column.position)
    units = Dc/nominal
    duration = times/units

    def rates(time, state):
        age = state[..., :n]
        departure = state[..., n:2*n]
        elastic = stiffness*departure + (stiffness-stiffness[center])*time[..., None]
        change, shear = balance(age, elastic, fractions, nominal)
        return change, shear + stiffness[center]*time

    def derivative(time, state):
        change, shear = rates(np.asarray(time), state)
        y = state[:n]
        age_rate = -y - change*(1+y)
        resistance = friction(nominal*(1+change), units*(1+y))
        loss = fractions @ ((1+change)*resistance) / direct
        return np.r_[age_rate, change, shear, loss]

    result = solve_ivp(derivative, (0., duration[-1]), initial, method=method,
                       t_eval=duration, rtol=tolerance, atol=tolerance*1.e-6, max_step=ceiling)
    assert result.success
    change, shear = rates(duration, result.y.T)
    age = units*(1 + result.y[:n].T)
    rate = nominal*(1 + change)
    slip = Dc*(duration[:, None] + result.y[n:2*n].T)
    assert np.min(age) > 0 and np.min(rate) > 0
    work, loss = result.y[-2:] * direct*speed*units
    return History(times, rate, age, slip, direct*shear, work, loss, result.nfev)


def audit(column, solution):
    """Independent direct traction, wall kinematics and integrated energies."""
    length = 16000.
    rate, slip = solution.rate, solution.slip
    traction = solution.shear[:, None]
    resistance = friction(rate, solution.age)
    stress_defect = np.max(abs(resistance + column.stiffness*slip - traction))
    alpha = column.weights
    extension = speed*solution.seconds
    stored = .5 * slip**2 @ (alpha*column.stiffness)
    balance_error = solution.work - solution.dissipation - stored
    assert np.min(np.diff(solution.dissipation)) > 0

    # Add the elastic exterior. For Fei recover matrix shear from the
    # interface and local slip, then use the matrix strain for the wall.
    change = solution.shear - solution.shear[0]
    if column.gamma is not None:
        matrix = resistance + G*column.gamma*slip
        mixture = column.g*matrix + (1-column.g)*resistance
        assert np.max(abs(mixture - traction)) < 1.e-4
        strain = (matrix - matrix[0])/G
    else:
        strain = change[:, None]/G + column.density*slip
    wall = strain @ column.width + (length-column.width.sum())*change/G
    recovered = wall - length*change/G
    wall_work = solution.work + length*(solution.shear**2-solution.shear[0]**2)/(2*G)
    wall_sum = np.sum(np.diff(wall) * (solution.shear[1:]+solution.shear[:-1])/2)
    errors = dict(stress_Pa=stress_defect, speed_rel=np.max(abs(rate@alpha/speed-1)),
                  slip_error_m=np.max(abs(slip@alpha-extension)), wall_error_m=np.max(abs(recovered-extension)),
                  energy_Jm2=np.max(abs(balance_error)), wall_trap_rel=abs(wall_sum/wall_work[-1]-1))
    assert stress_defect < 1.e-4 and errors["speed_rel"] < 1.e-11, errors
    assert max(errors["slip_error_m"], errors["wall_error_m"]) < 1.e-10, errors
    assert errors["energy_Jm2"] < 1.e-4 and errors["wall_trap_rel"] < 1.e-6, errors
    return errors, wall, wall_work, stored
