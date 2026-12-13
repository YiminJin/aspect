"""Independent SI reference for stationary.prm. Only regeneration needs NumPy.

Solve the 2 x 2 Q2/Q1 Stokes equations by superposition, then solve three
nonlinear Q1 section equations. No sample from ASPECT enters the solution.
The CTest uses compare_snapshots.py and the tabulated values only.
"""
import argparse
from pathlib import Path

import numpy as np

from compare_snapshots import compare_step, read_snapshot
from midpoint_patch.transport_reference import basis, mass


def gauss(order):
    x, w = np.polynomial.legendre.leggauss(order)
    return (x+1)/2, w/2


def local_basis(x, y):
    # Physical derivatives on a half-metre square. x varies fastest.
    def derivative(z):
        return 2*np.column_stack((4*z-3, 4-8*z, 4*z-1))

    def tensor(a, b):
        return (b[:, :, None]*a[:, None, :]).reshape(len(x), 9)

    return tensor(basis(x), basis(y)), tensor(derivative(x), basis(y)), tensor(basis(x), derivative(y))


class Samples:
    """Cell-local DG and assembled continuous basis matrices at a product rule."""

    def __init__(self, order):
        z, weights = gauss(order)
        x, y = np.tile(z, order), np.repeat(z, order)
        self.shape, dx, dy = local_basis(x, y)
        self.w = .25*np.tile(np.kron(weights, weights), 4)
        self.project = np.linalg.solve(mass, self.shape.T*np.kron(weights, weights))
        self.ex, self.ey, self.shear, self.pressure = np.zeros((4, len(self.w), 59))
        self.section = np.zeros((len(self.w), 3))
        self.positions = np.empty((len(self.w), 2))
        for cell in range(4):
            i, j = cell % 2, cell // 2
            rows = slice(cell*len(x), (cell+1)*len(x))
            nodes = 2*i+10*j+np.array([0,1,2,5,6,7,10,11,12])
            self.ex[rows, nodes] = dx
            self.ey[rows, nodes+25] = dy
            self.shear[rows, nodes] = dy
            self.shear[rows, nodes+25] = dx
            self.pressure[rows, 50+i+3*j+np.array([0,1,3,4])] = np.column_stack(
                ((1-x)*(1-y), x*(1-y), (1-x)*y, x*y))
            self.section[rows, j:j+2] = np.column_stack((1-y, y))
            self.positions[rows] = .5*np.column_stack((i+x, j+y))

    def stress(self, state, rates, parent, beta, viscosity):
        xx, yy = self.ex @ state, self.ey @ state
        mean = (xx+yy)/3
        strain = np.column_stack((2*(xx-mean), 2*(yy-mean), self.shear @ state+self.section @ rates))
        return beta*(self.shape @ parent).reshape(-1, 3) + viscosity*strain

    def balance(self, state, rates, age, stress):
        compression = 5 + self.pressure @ state - stress[:, 0]
        speed = self.section @ rates
        scale = .002*np.exp(-(.6+.015*np.log(self.section @ age*.001/.008))/.025)
        resistance = .025*compression*np.arcsinh(speed/scale) + speed
        return self.section.T @ (self.w*(3.7106105802501554-stress[:, 2]-resistance))

    def rotate(self, parent, old, rates, duration):
        # Twice the angle of R T R^t. The signed slip gradient has yx = -V.
        spin = self.shear.copy()
        spin[:, :25] *= -1
        angle = duration*(spin @ old + self.section @ rates)
        xx, yy, xy = (self.shape @ parent).reshape(-1, 3).T
        mean, difference = .5*(xx+yy), .5*(xx-yy)
        change = difference*np.cos(angle)-xy*np.sin(angle)
        result = np.column_stack((mean+change, mean-change, difference*np.sin(angle)+xy*np.cos(angle)))
        return self.project @ result.reshape(4, -1, 3)


def velocity(state, cell):
    start = 2*(cell % 2)+10*(cell // 2)
    nodes = start + np.array([0,1,2,5,6,7,10,11,12])
    return np.column_stack((state[nodes], state[25+nodes]))


def transport(stress, old, duration):
    """Strong DG form with a zero exterior tensor on every incoming face."""
    z, w = gauss(8)
    shape, dx, dy = local_basis(np.tile(z, 8), np.repeat(z, 8))
    tests = shape.T*(.25*np.kron(w, w))
    inverse_mass = 4*np.linalg.inv(mass)
    faces = []
    for axis in (0, 1):
        for sign in (-1, 1):
            side = np.full_like(z, (1+sign)/2)
            here = local_basis(*((side, z) if axis == 0 else (z, side)))[0]
            there = local_basis(*((1-side, z) if axis == 0 else (z, 1-side)))[0]
            faces.append((axis, sign, here, there))

    field = stress
    for fraction in (1., .25, 2/3):
        trial = np.empty_like(field)
        for cell, local in enumerate(field):
            u = velocity(old, cell)
            ux, uy = (shape @ u).T
            rhs = -tests @ ((ux[:, None]*dx + uy[:, None]*dy) @ local)
            for axis, sign, here, there in faces:
                incoming = np.maximum(-sign*(here @ u[:, axis]), 0.)
                neighbor = cell + sign*(1 << axis)
                exterior = (cell >> axis) % 2 == (1+sign)//2
                upstream = 0. if exterior else there @ field[neighbor]
                rhs += (here.T*(.5*w*incoming)) @ (upstream-here @ local)
            trial[cell] = local + duration*inverse_mass @ rhs
        field = (1-fraction)*stress + fraction*trial
    return field


def bulk(time, parent, beta, viscosity):
    """Free rows for the load and three unit rates. Pressure remains in Pa."""
    q = Samples(3)
    div = q.ex+q.ey
    matrix = np.zeros((59, 59))
    for a, b, factor in ((q.ex,q.ex,2*viscosity), (q.ey,q.ey,2*viscosity),
                         (q.shear,q.shear,viscosity), (div,div,-2*viscosity/3),
                         (q.pressure,div,-1.), (div,q.pressure,-1.)):
        matrix += factor*(a.T*q.w) @ b

    rhs = np.zeros((59, 4))
    rhs[:, 1:] = -viscosity*(q.shear.T*q.w) @ q.section
    for component, test in enumerate((q.ex, q.ey, q.shear)):
        rhs[:, 0] -= beta*test.T @ (q.w*(q.shape @ parent[:, :, component].T).T.ravel())
    z, w = gauss(3)
    for j in range(2):
        right = 25+4+10*j+np.array([0, 5, 10])
        rhs[right, 0] += basis(z).T @ (.5*w*(.02+time+.12*(.5*(j+z)-.5)))

    # Only interior ux and non-left uy are free. Top and bottom anchor pressure.
    free = [i+5*j for j in range(1,4) for i in range(1,4)]
    free += [25+i+5*j for j in range(5) for i in range(1,5)] + list(range(50,59))
    fields = np.zeros_like(rhs)
    fields[free] = np.linalg.solve(matrix[np.ix_(free, free)], rhs[free])
    assert np.max(abs((matrix @ fields-rhs)[free])) < 1.e-13
    return fields


def advance(age, rates, time):
    exponent = -time*rates/.008
    return age*np.exp(exponent)-.008/rates*np.expm1(exponent)


def solve_section(residual):
    rates = np.full(3, .1)
    for _ in range(12):
        force = residual(rates)
        if np.linalg.norm(force, np.inf) < 1.e-14:
            return rates
        delta = 1.e-6
        tangent = np.column_stack([(residual(rates+d)-residual(rates-d))/(2*delta)
                                   for d in delta*np.eye(3)])
        rates -= np.linalg.solve(tangent, force)
        assert np.min(rates)>0
    raise ValueError('Independent section solve did not converge')


def write_snapshot(path, step, state, rates, age, slip, stress):
    q = Samples(3)
    labels = np.column_stack((np.full(3,.5), [0.,.5,1.], age, slip, rates))
    samples = np.column_stack((q.positions, np.vstack([q.shape @ velocity(state, c) for c in range(4)]),
                               q.pressure @ state, np.full(36,293.),
                               (q.shape @ stress).reshape(36,3), np.full(36,.35)))
    with (path/f'fault-{step}-0.txt').open('x') as out:
        def numbers(values):
            return ' '.join(f'{v:.17g}' for v in values)
        print(numbers([step*.0125, .0125 if step else 0., *labels.ravel()]), file=out)
        for i, values in enumerate(samples):
            print(f'0_1:{i//9}', i%9, numbers(values), file=out)


def generate(path, observations):
    path.mkdir()
    q, fine = Samples(8), Samples(12)
    stress = np.zeros((4, 9, 3))
    age = np.full(3, 11.682941969615793)
    slip = np.zeros(3)
    for step in range(3):
        half = .00625 if step else 0.
        if step:
            incoming = transport(stress, state, half)
            parent = q.rotate(incoming, state, rates, half)
        else:
            parent = stress
        interval = half if step else .05
        beta = 1/(1+interval)
        viscosity = 10*interval*beta
        response = bulk(step*.0125-half, parent, beta, viscosity)

        def balance(trial, samples=q):
            fields = response @ np.r_[1., trial]
            stage = samples.stress(fields, trial, parent, beta, viscosity)
            return samples.balance(fields, trial, advance(age, trial, half), stage)

        trial = solve_section(balance)
        assert np.max(abs(balance(trial, fine))) < 1.e-13
        print(step, 'rates (m/s)', trial, 'Q8 and Q12 forces (Pa m)', balance(trial), balance(trial, fine))
        for directory in observations:
            labels, _ = read_snapshot(sorted(directory.glob(f'fault-{step}-*.txt')), 36)
            force = balance(np.array(labels[6::5]))
            print(directory, 'signed returned forces (Pa m)', force)
            assert np.max(abs(force)) < 1.e-10

        solution = response @ np.r_[1., trial]
        if step:
            stage = q.stress(solution, trial, parent, beta, viscosity)
            endpoint = 2*(q.project @ stage.reshape(4,-1,3))-parent
            stress = transport(q.rotate(endpoint, state, rates, half), state, half)
            age = advance(age, trial, 2*half)
            slip += 2*half*trial
        state, rates = solution, trial
        write_snapshot(path, step, state, rates, age, slip, stress)
        for directory in observations:
            print(step, 'maximum sample difference', compare_step(path, directory, step, rel_tol=1.e-8, abs_tol=1.e-10))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    parser.add_argument('observations', nargs='*', type=Path)
    args = parser.parse_args()
    generate(args.destination, args.observations)
