"""One smooth displacement cycle. Angles refer to the physical radius R."""
from math import asinh, copysign, cos, exp, expm1, log, pi, sin, sinh

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from sections import distance, storage


compression = 70.e6
damping = 4203173.4
evolution = .010
reference_speed = 1.e-6
laws = {"strength": .0137, "weak": .009}
duration = .002
amplitude = 100.e-6
samples = 64


def motion(s):
    """R times the wall rotation difference, s = time / duration."""
    return 0. if s in (0., .5, 1.) else amplitude*sin(2*pi*s)


def age_after(theta, speed, dt):
    z = dt*abs(speed)/distance
    return theta*exp(-z) + dt*(-expm1(-z)/z if z else 1.)


def velocity_scale(theta, direct):
    return 2*reference_speed*exp(-(.75 + evolution*log(theta*reference_speed/distance))/direct)


def midpoint(direct, theta, h, compliance, target):
    """Solve the aged displacement equation in a scaled velocity coordinate."""
    if target == 0:
        return 0., 0.
    scale = velocity_scale(theta, direct)

    def force(speed):
        age = age_after(theta, speed, h)
        return compression*direct*asinh(speed/velocity_scale(age, direct)) + damping*speed

    def residual(x):
        speed = scale*sinh(x)
        return h*speed + compliance*force(speed) - abs(target)

    upper = asinh(abs(target)/(h*scale))
    x = brentq(residual, 0., upper, xtol=1.e-15, rtol=1.e-15)
    v = copysign(scale*sinh(x), target)
    return v, force(v)


def instantaneous(f, theta, direct):
    """Fixed-age inverse for the continuous ODE and endpoint diagnostics."""
    if not f:
        return 0.
    v0 = velocity_scale(theta, direct)
    upper = abs(f)/(compression*direct)
    # Solve for the fraction of the target supported by friction before
    # radiation. This keeps relative accuracy for small signed tractions.
    root = brentq(lambda z: (z-1)*abs(f) + damping*v0*sinh(z*upper),
                  0., 1., xtol=1.e-15, rtol=1.e-15)
    return copysign(v0*sinh(root*upper), f)


def sample(radius, s, stress, f, v, slip, travel, age, wall, friction, bulk, spring):
    return dict(t_s=duration*s, motion_m=motion(s), T_Pa=stress, f_Pa=f, V_m_s=v,
                slip_m=slip, travel_m=travel, age_s=age, torque_N=2*pi*radius**2*stress,
                wall_J_m=wall, friction_J_m=friction, bulk_J_m=bulk, spring_J_m=spring)


def continuous(radius, response, direct, tolerance, intervals=samples):
    """Independent integration with instantaneous signed A and differential aging."""
    circumference = 2*pi*radius

    # Invert the full analytical pair here. The FE calculation instead
    # uses its measured scalar wall-controlled compliance.
    A, X, K = response.wall, response.wall_from_f, response.slip_from_f
    determinant = A*K-X**2
    assert determinant > 0

    def fields(s, y):
        Y, U = motion(s), y[0]*distance
        stress = (K*Y-X*U)/determinant
        f = (X*Y-A*U)/determinant
        return stress, f, instantaneous(f, exp(y[2]), direct)

    def derivative(s, y):
        stress, f, speed = fields(s, y)
        du = duration*speed/distance
        # Scaled signed slip, absolute travel, log(age / 1 s), and two works.
        return (du, abs(du), duration*exp(-y[2])-abs(du),
                circumference*stress*amplitude*2*pi*cos(2*pi*s)/1000,
                circumference*duration*f*speed/100)

    def crossing(s, y):
        return response.coupling*motion(s)-distance*y[0]

    def return_crossing(s, y):
        return crossing(s, y)

    crossing.direction = -1
    return_crossing.direction = 1
    result = solve_ivp(derivative, (0., 1.), np.zeros(5), method="DOP853",
                       t_eval=np.linspace(0., 1., intervals+1), events=(crossing, return_crossing),
                       rtol=tolerance, atol=.01*tolerance, max_step=1/64)
    assert result.success and len(result.t_events[0]) == 1
    history = []
    for s, y in zip(result.t, result.y.T):
        stress, f, v = fields(s, y)
        bulk, spring = storage(radius, response, stress, f)
        history.append(sample(radius, s, stress, f, v, y[0]*distance, y[1]*distance, exp(y[2]),
                              y[3]*1000, y[4]*100, bulk, spring))
    upward = [duration*t for t in result.t_events[1] if t > 0]
    return history, duration*result.t_events[0][0], (upward[0] if upward else "")


def integrate(mesh, direct, steps):
    """FE midpoint with endpoint equilibrium. The accepted variables start at zero."""
    section = mesh.response
    radius = mesh.radius
    circumference = 2*pi*radius
    h = duration/(2*steps)
    weakening = compression*evolution*section.compliance/distance
    assert h*(1-weakening) + section.compliance*damping > 0
    assert steps % samples == 0
    y = slip = travel = wall = friction = 0.
    theta = 1.
    loads = np.zeros(2)
    history = [sample(radius, 0., 0., 0., 0., 0., 0., theta, 0., 0., 0., 0.)]
    reversal = None
    max_equilibrium = max_transfer = max_balance = max_strain = max_step = 0.
    max_local_slip = max_step_balance = previous_defect = 0.
    negative_local_work = 0.
    for i in range(1, steps+1):
        s = i/steps
        end = motion(s)
        center = .5*(y+end)
        target = section.coupling*center-slip
        v, f = midpoint(direct, theta, h, section.compliance, target)
        mid_stress = (center+section.wall_from_f*f)/section.wall
        increment = 2*h*v
        next_loads = np.array(section.tractions(end, slip+increment))
        max_equilibrium = max(max_equilibrium, abs(h*v+section.compliance*f-target))
        midpoint_error = .5*(loads+next_loads) - [mid_stress, f]
        assert max(abs(midpoint_error)) < 1.e-5 and f*v >= 0

        # Use the FE wall reaction and actual change of local spring shear.
        # Discrete work uses midpoints. Recompute storage at the endpoint.
        stress, reaction = next_loads
        wall += circumference*(mesh.reactions[-1] @ [mid_stress, f])*(end-y)
        friction += circumference*f*increment
        local_slip = mesh.shear @ (next_loads-loads)
        slip_defect = abs((mesh.dr*mesh.k) @ local_slip-increment)
        max_local_slip = max(max_local_slip, slip_defect)
        contributions = circumference*mesh.area*(mesh.k/mesh.J)*f*local_slip
        negative_local_work += np.minimum(contributions, 0).sum()
        max_transfer = max(max_transfer, abs(contributions.sum()-circumference*f*increment))
        bulk = next_loads @ mesh.bulk @ next_loads
        spring = next_loads @ mesh.spring @ next_loads
        defect = wall-bulk-spring-friction
        max_step_balance = max(max_step_balance, abs(defect-previous_defect))
        previous_defect = defect
        max_balance = max(max_balance, abs(defect))
        max_strain = max(max_strain, np.max(abs(mesh.strain @ next_loads)))
        max_step = max(max_step, abs(increment)/distance)
        if loads[1] > 0 >= reaction:
            assert reversal is None
            reversal = 2*h*(i-1+loads[1]/(loads[1]-reaction))

        theta = age_after(theta, v, 2*h)
        slip += increment
        travel += abs(increment)
        y, loads = end, next_loads
        if i % (steps//samples) == 0:
            rate = instantaneous(reaction, theta, direct)
            history.append(sample(radius, s, stress, reaction, rate, slip, travel, theta,
                                  wall, friction, bulk, spring))
    assert reversal is not None
    return history, reversal, dict(guard=weakening, max_strain=max_strain, max_step_Dc=max_step,
                                   residual_m=max_equilibrium, transfer_J_m=max_transfer,
                                   local_slip_m=max_local_slip, step_defect_J_m=max_step_balance,
                                   balance_J_m=max_balance, negative_local_J_m=negative_local_work)
