"""Axisymmetric displacement FE solve and independent torque and energy checks."""
from math import pi
from pathlib import Path
import sys

import numpy as np
from numpy.polynomial import Polynomial
from numpy.polynomial.legendre import leggauss
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import splu

from sections import (Response, bulk_compliance, continuum, height, modulus, powers,
                      ratios, storage, width, write)


class Annulus:
    """Cubic y=R*u_theta/r, pinned inner wall, natural outer torque."""

    def __init__(self, radius, p, cells_per_width, order=8, refine=True):
        self.radius = radius
        self.p = p
        cells = 4*cells_per_width
        h = width/cells_per_width
        self.nodes = np.linspace(radius-2*width, radius+2*width, 3*cells+1)
        z, weights = leggauss(order)
        self.r = (self.nodes[:-1:3, None] + h*(1+z)/2).ravel()
        self.dr = np.tile(h*weights/2, cells)
        self.J = self.r/radius
        self.k = self.J**p
        self.area = self.dr*self.J
        self.H = height*np.maximum(1-((self.r-radius)/width)**2, 0.)**2
        fraction = self.H/(1+self.H)

        # Assemble gamma = J dy/dr at physical quadrature points.
        local = np.linspace(-1., 1., 4)
        gradients = []
        for i, node in enumerate(local):
            shape = Polynomial.fromroots(np.delete(local, i))
            gradients.append(2*shape.deriv()(z)/(h*shape(node)))
        values = self.J[:, None]*np.tile(np.array(gradients).T, (cells, 1))
        columns = 3*(np.arange(len(self.r))//order)[:, None]+np.arange(4)
        rows = np.repeat(np.arange(len(self.r)), 4)
        B = self.B = csr_matrix((values.ravel(), (rows, columns.ravel())))
        stiffness = B.T @ B.multiply((self.area*(1-fraction))[:, None])
        traction = B.T @ (self.area*fraction*(self.k/self.J))
        load = np.zeros((len(self.nodes), 2))
        load[-1, 0] = 1.
        load[:, 1] = -traction
        # Columns are solutions for unit T_R and unit f in Pa. The analytic
        # torque distribution never enters this solve.
        self.displacement = np.zeros_like(load)
        factorization = splu(stiffness[1:, 1:].tocsc())
        self.displacement[1:] = factorization.solve(load[1:])/modulus
        # The assembled nodal differences lose digits on fine meshes. Apply
        # the weak gradient and its transpose before rounding the residual.
        if refine:
            strain = B @ self.displacement.astype(np.longdouble)
            internal = B.T @ ((self.area*(1-fraction))[:, None]*strain)
            defect = load/modulus-internal
            self.displacement[1:] += factorization.solve(defect[1:].astype(float))
        precision = np.longdouble if refine else float
        self.strain = (B @ self.displacement.astype(precision)).astype(float)
        self.shear = fraction[:, None]*self.strain
        self.shear[:, 1] -= fraction*self.k/(modulus*self.J)
        self.stress = modulus*(self.strain-self.shear)
        self.reactions = B.T @ (self.area[:, None]*self.stress)
        measured = (self.dr*self.k) @ self.shear
        outer = self.displacement[-1]
        self.response = Response(outer[0], -outer[1], measured[0], -measured[1])
        # Integrate both quadratic forms once for inexpensive temporal tests.
        factor = pi*radius*self.area
        self.bulk = self.stress.T @ ((factor/modulus)[:, None]*self.stress)
        supported = self.H > 0
        a = self.shear[supported]
        self.spring = a.T @ ((modulus*factor[supported]/self.H[supported])[:, None]*a)
        expected = np.zeros_like(load)
        expected[0, 0], expected[-1, 0] = -1., 1.
        assert np.max(abs(self.reactions-expected)) < 2.e-10
        assert abs(outer[1]+measured[0]) < 1.e-10*measured[0]
        assert self.response.compliance > 0


def exact_displacement(nodes, radius, p, stress, f):
    """Integrate the analytical shear on each nodal subinterval independently."""
    points, weights = leggauss(12)
    dr = np.diff(nodes)[:, None]/2
    r = nodes[:-1, None] + dr*(1+points)
    J = r/radius
    H = height*np.maximum(1-((r-radius)/width)**2, 0.)**2
    strain = ((1+H)*stress/J**2-H*J**(p-1)*f)/modulus
    return np.r_[0., np.cumsum((strain/J*dr) @ weights)]


def check_fields(mesh, reference, locked):
    radius, p, result = mesh.radius, mesh.p, mesh.response
    stress = 58.e6
    f = stress*(result.slip_from_stress/result.slip_from_f if locked else .6)
    ref_f = stress*(reference.slip_from_stress/reference.slip_from_f if locked else .6)
    loads = np.array([stress, f])
    y = mesh.displacement @ loads
    T = mesh.stress @ loads
    a = mesh.shear @ loads
    U = (mesh.k*mesh.dr) @ a
    if locked:
        assert abs(U) < 1.e-16

    exact_y = exact_displacement(mesh.nodes, radius, p, stress, ref_f)
    exact_T = stress/mesh.J**2
    exact_a = mesh.H*(exact_T-ref_f*mesh.k/mesh.J)/modulus
    wall = reference.wall*stress-reference.wall_from_f*ref_f
    assert abs(exact_y[-1]-wall) < 5.e-18
    assert np.max(abs(a[mesh.H == 0])) == 0
    # Apply actual stresses to every test including both wall traces.
    rows = mesh.B.T @ (mesh.area*T)
    measured_torque = 2*pi*radius**2*rows[-1]
    torque = 2*pi*radius**2*stress
    assert abs(measured_torque-torque) < 2.e-10*torque
    assert abs(2*pi*radius**2*rows[0]+torque) < 2.e-10*torque
    assert np.max(abs(rows[1:-1])) < 2.e-10*stress
    bulk = loads @ mesh.bulk @ loads
    spring = loads @ mesh.spring @ loads
    ref_bulk, ref_spring = storage(radius, reference, stress, ref_f)
    # Proportional quasistatic loading from zero. For prescribed nonzero
    # resistance the reaction does work even without an RSF closure.
    work = .5*measured_torque*y[-1]/radius
    reaction_work = pi*radius*f*U
    defect = work-bulk-spring-reaction_work
    assert abs(defect) < 3.e-10*work
    # Test power in an independent direction (Pa/s). Hold the constraint
    # on the locked path. Change stress and resistance separately otherwise.
    rates = np.array([1.e10, 1.e10*f/stress if locked else -2.e10])
    q = mesh.shear @ rates
    wall_power = measured_torque*(mesh.displacement[-1] @ rates)/radius
    elastic = mesh.area @ (T*(mesh.stress @ rates)/modulus)
    active = mesh.H > 0
    spring_rate = mesh.area[active] @ (modulus*a[active]*q[active]/mesh.H[active])
    fault_power = f*((mesh.dr*mesh.k) @ q)
    power_error = wall_power-2*pi*radius*(elastic+spring_rate+fault_power)
    assert abs(power_error) < 3.e-10*abs(wall_power)
    return dict(f_Pa=f, motion_m=y[-1], slip_m=U, torque_N=measured_torque,
                bulk_J_m=bulk, spring_J_m=spring, wall_J_m=work, reaction_J_m=reaction_work,
                work_defect_J_m=defect, free_Pa=max(abs(rows[1:-1])),
                power_W_m=wall_power, power_defect_W_m=power_error,
                displacement_error_m=max(abs(y-exact_y)), stress_error_Pa=max(abs(T-exact_T)),
                shear_error=max(abs(a-exact_a)), bulk_error_J_m=abs(bulk-ref_bulk),
                spring_error_J_m=abs(spring-ref_spring))


def test(folder):
    sections, errors = [], []
    for epsilon in ratios:
        radius = width/epsilon
        for name, p in powers.items():
            reference = continuum(radius, p)
            bulk = bulk_compliance(radius)
            fault = reference.wall-bulk
            multiplier = reference.slip_from_stress/reference.slip_from_f
            fraction = (fault-reference.wall_from_f*multiplier)/fault
            # Positive square avoids cancellation in the rotation control.
            x, weights = leggauss(24)
            J = 1+epsilon*x
            density = weights*(1-x*x)**2/J**3
            square = density @ (1-multiplier*J**(p+1))**2/sum(density)
            assert abs(square-fraction) < 2.e-14
            if epsilon == .1:
                expected = {"plain": .00143679, "area": .00572522, "rotation": 0.}
                assert abs(square-expected[name]) < 5.e-9
            for n in (1, 2, 4, 8, 16, 32):
                mesh = Annulus(radius, p, n)
                result = mesh.response
                locked = check_fields(mesh, reference, True)
                prescribed = check_fields(mesh, reference, False)
                measured = (locked["motion_m"]/58.e6-bulk)/fault
                for control, observation in (("locked", locked), ("prescribed", prescribed)):
                    errors.append(dict(epsilon=epsilon, measure=name, cells_per_w=n,
                                       control=control, **observation))
                if n == 32:
                    assert abs(measured-square) < 2.e-9
                    for row in (locked, prescribed):
                        assert row["displacement_error_m"] < 1.e-12
                        assert row["stress_error_Pa"] < 1.e3 and row["shear_error"] < 5.e-9
                        assert max(row["bulk_error_J_m"], row["spring_error_J_m"]) < 1.e-6
                    sections.append(dict(epsilon=epsilon, measure=name, radius_m=radius, CB=bulk, Cj=fault,
                                         Cx=reference.wall_from_f, Ck=reference.slip_from_f,
                                         S=reference.compliance, multiplier_ratio=multiplier,
                                         fraction=fraction, square=square, FE_fraction=measured,
                                         FE_minus_square=measured-square))
    write(folder, "constraints", sections)
    write(folder, "radial", errors)


if __name__ == "__main__":
    test(Path(sys.argv[1]))
