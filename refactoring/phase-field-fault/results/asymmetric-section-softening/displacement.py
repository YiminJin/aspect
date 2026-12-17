"""Cubic displacement FE in an integrated Legendre basis, at fixed material points."""
from dataclasses import dataclass

import numpy as np
from numpy.polynomial.legendre import leggauss, legvander

from problem import (balance, compression, damping, direct, distance, duration, evolution,
                     modulus, observation, profile, radius, samples, weights, width)
from sections import Response
from sliding import age_after, instantaneous, midpoint


class Mesh:
    """The derivative of a pinned continuous cubic is an arbitrary broken quadratic."""

    def __init__(self, cells_per_width, measure, order=9):
        xi, w = leggauss(order)
        self.basis = legvander(xi, 2)
        self.dr = w*width/(2*cells_per_width)
        cells = np.arange(4*cells_per_width)
        self.offset = width*((cells[:, None]+.5*(1+xi))/cells_per_width-2)
        self.power = weights[measure]


class Equilibrium:
    """Reassemble both unit loads for the current H, including the elastic flanks."""

    def __init__(self, mesh, path, s, moving=False):
        self.mesh = mesh
        zero = radius + (.37*width*s if moving else 0.)
        bounds = np.array([radius-2*width, radius+2*width])
        z_bounds = bounds-zero
        z = z_bounds[0]+(mesh.offset+2*width)
        r = z+zero
        assert z.min() > z_bounds[0] and z.max() < z_bounds[-1]
        assert np.max(abs((r-radius)-mesh.offset)) < 5.e-17
        self.x = (r-radius)/width
        self.J = r/radius
        self.area = self.J*mesh.dr
        self.k = self.J**mesh.power
        self.H, self.dH = profile(path, self.x, s)
        self.C = np.sum(mesh.dr*self.H/self.J**3)/modulus
        self.centroid = np.sum((r-radius)*mesh.dr*self.H)/np.sum(mesh.dr*self.H)
        fraction = self.H/(1+self.H)
        basis = mesh.basis
        stiffness = basis.T @ ((mesh.dr*self.J**3/(1+self.H))[..., None]*basis)
        loads = np.stack((np.ones_like(r), -self.J*self.k*fraction), axis=-1)
        rhs = basis.T @ (mesh.dr[:, None]*loads)
        gradient = (basis @ np.linalg.solve(stiffness, rhs))/modulus
        # Columns correspond to T_R = 1 Pa and f = 1 Pa. Measure the actual
        # wall displacement and the section slip of each solution.
        self.strain = self.J[..., None]*gradient
        self.spring = modulus*self.strain
        self.spring[..., 1] -= self.k/self.J
        self.spring /= (1+self.H)[..., None]
        self.spring[self.H == 0.] = 0.
        wall = np.sum(mesh.dr[:, None]*gradient, axis=(0, 1))
        shear = self.H[..., None]*self.spring/modulus
        slip = np.sum((mesh.dr*self.k)[..., None]*shear, axis=(0, 1))
        assert abs(slip[0]+wall[1]) < 1.e-12*slip[0]
        self.response = Response(wall[0], -wall[1], slip[0], -slip[1])


class Fields:
    """Recover the local state and check all free and outer reaction rows."""

    def __init__(self, section, wall, slip):
        self.section = section
        self.T, self.f = section.response.tractions(wall, slip)
        loads = np.array([self.T, self.f])
        self.strain = section.strain @ loads
        self.spring = section.spring @ loads
        self.shear = section.H*self.spring/modulus
        self.stress = modulus*(self.strain-self.shear)
        # Test the stress reconstructed from the displacement. Divide by
        # cell length so the residual of each Legendre test has units Pa.
        dr = section.mesh.dr
        rows = ((section.J**2*self.stress-self.T)*dr) @ section.mesh.basis
        self.residual = np.max(abs(rows))/sum(dr)
        assert abs(np.sum(dr*self.strain/section.J)-wall) < 1.e-17
        assert abs(np.sum(dr*section.k*self.shear)-slip) < 1.e-18
        self.bulk = np.sum(section.area*self.stress**2)/(2*modulus)
        self.cohesive = np.sum(section.area*self.shear*self.spring)/2

    def observation(self, s, slip, travel, age, friction, exchange):
        speed = instantaneous(self.f, age, direct)
        return observation(s, slip, travel, age, speed, self.T, self.f, self.bulk, self.cohesive,
                           friction, exchange, self.section.C, self.section.centroid)


@dataclass
class Hold:
    history: list
    fields: list
    rates: np.ndarray
    checks: dict


def solve(mesh, parent, path, steps, moving=False):
    """Solve at H_m, then rebuild the endpoint from the new slip at H_e."""
    assert steps % samples == 0
    dt = duration/steps
    h = dt/2
    wall, slip = parent["motion_m"], parent["slip_m"]
    travel, age = parent["travel_m"], parent["age_s"]
    old = Fields(Equilibrium(mesh, path, 0., moving), wall, slip)
    fields = [old]
    history = [old.observation(0., slip, travel, age, 0., 0.)]
    friction = exchange = negative_work = 0.
    minimum_slope = float("inf")
    guard = max_residual = max_transfer = max_exchange = max_ledger = 0.
    max_strain = max_reflection = max_step = max_signed = 0.
    max_row = old.residual
    for i in range(1, steps+1):
        stage = Equilibrium(mesh, path, (i-.5)/steps, moving)
        response = stage.response
        S = response.compliance
        # This lower bound applies to every trial speed at this prescribed H.
        weakening = S*compression*evolution/distance
        slope = S*damping+h*(1-weakening)
        assert S > 0 and slope > 0
        guard = max(guard, weakening)
        minimum_slope = min(minimum_slope, slope)
        target = response.coupling*wall-slip
        v, f = midpoint(direct, age, h, S, target)
        assert f*v >= 0
        max_residual = max(max_residual, abs(h*v+S*f-target))
        mid = Fields(stage, wall, slip+h*v)
        assert abs(mid.f-f) < 1.e-5

        increment = dt*v
        end = Equilibrium(mesh, path, i/steps, moving)
        new = Fields(end, wall, slip+increment)
        assert np.all(end.H >= old.section.H-2.e-14)
        max_row = max(max_row, mid.residual, new.residual)
        max_strain = max(max_strain, np.max(abs(mid.strain)), np.max(abs(new.strain)))
        max_reflection = max(max_reflection, abs(new.f-(2*mid.f-old.f)))
        max_step = max(max_step, abs(increment)/distance)

        # Material increments and powers use the same quadrature identities
        # even for the chart with moving origin. No remapping is performed.
        da = new.shear-old.shear
        max_signed = max(max_signed, abs(np.sum(mesh.dr*stage.k*da)-increment))
        local_work = stage.area*stage.k/stage.J*f*da
        max_transfer = max(max_transfer, abs(np.sum(local_work)-f*increment))
        negative_work += np.minimum(local_work, 0.).sum()
        friction += f*increment
        local_exchange = np.sum(stage.area*mid.spring**2*stage.dH)/(2*modulus)
        exchange += dt*local_exchange
        if mesh.power == -1:
            dC = np.sum(mesh.dr*stage.dH/stage.J**3)/modulus
            reduced = .5*((slip+h*v)/stage.C)**2*dC
            max_exchange = max(max_exchange, abs(local_exchange-reduced))

        # Independent two-endpoint identity. Do not use it to set either
        # physical work integral above.
        shape_work = np.sum(stage.area*old.spring*new.spring*(end.H-old.section.H))/(2*modulus)
        stored = (new.bulk-old.bulk)+(new.cohesive-old.cohesive)
        max_ledger = max(max_ledger, abs(stored+.5*(old.f+new.f)*increment+shape_work))
        if i == steps//2:
            before = old.shear
            previous_slip = slip
            previous_center = old.section.centroid
        if i == steps//2+1:
            rates = (new.shear-before)/(2*dt)
            # Deliberately vary only the plotting length, after the solve.
            scaled = ((radius+end.centroid)*(slip+increment)-(radius+previous_center)*previous_slip)
            apparent = scaled/(2*dt*radius)
            drift = (end.centroid-previous_center)*slip/(2*dt*radius)

        slip += increment
        travel += abs(increment)
        age = age_after(age, v, dt)
        old = new
        if i % (steps//samples) == 0:
            fields.append(new)
            history.append(new.observation(i/steps, slip, travel, age, friction, exchange))

    budget = balance(history)
    checks = dict(guard=guard, slope_s=minimum_slope, max_step_Dc=max_step, strain=max_strain,
                  weak_Pa=max_row, residual_m=max_residual, slip_error_m=max_signed,
                  transfer_J_m2=max_transfer, exchange_error_W_m2=max_exchange if mesh.power == -1 else "",
                  endpoint_J_m2=max_ledger, max_balance_J_m2=max(map(abs, budget)),
                  final_balance_J_m2=budget[-1], omitted_J_m2=budget[-1]-exchange,
                  reflection_Pa=max_reflection, negative_J_m2=negative_work,
                  apparent_m_s=apparent, drift_m_s=drift)
    return Hold(history, fields, rates, checks)
