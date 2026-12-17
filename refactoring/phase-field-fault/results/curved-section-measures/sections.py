"""Signed section measures and the continuum annulus in SI units."""
import csv
from dataclasses import dataclass
from math import fsum, pi
from pathlib import Path

from scipy.integrate import quad


width = .01  # half width in m, walls at R ± 2w
modulus = 80.e9 / 3
height = 1.5  # peak excess compliance H
distance = 1.e-6
ratios = (.2, .1, .05, .025)
powers = {"plain": 0, "area": 1, "rotation": -1}


def write(folder, name, rows):
    path = Path(folder) / (name + ".csv")
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", newline="") as stream:
        table = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        table.writeheader()
        table.writerows(rows)


@dataclass(frozen=True)
class Response:
    """Map total traction and minus resistance to wall motion and slip."""
    wall: float
    wall_from_f: float
    slip_from_stress: float
    slip_from_f: float

    @property
    def coupling(self):
        return self.slip_from_stress / self.wall

    @property
    def compliance(self):
        return self.slip_from_f - self.coupling * self.wall_from_f

    def tractions(self, motion, slip):
        f = (self.coupling * motion - slip) / self.compliance
        return (motion + self.wall_from_f * f) / self.wall, f


def bulk_compliance(radius):
    inner, outer = radius - 2*width, radius + 2*width
    return radius**3 * (inner**-2 - outer**-2) / (2*modulus)


def continuum(radius, p):
    """Independent quadrature in x. Integrate the bulk through both flanks."""
    def moment(power):
        value, error = quad(lambda x: (1-x*x)**2 * (1+width*x/radius)**power,
                            -1., 1., epsabs=2.e-14, epsrel=2.e-14)
        assert error < 5.e-14
        return height * width * value / modulus

    cross = moment(p-2)
    return Response(bulk_compliance(radius) + moment(-3), cross, cross, moment(2*p-1))


def storage(radius, response, stress, f):
    """Bulk and spring energy for the entire annulus, in J/m."""
    bulk = bulk_compliance(radius)
    spring = fsum(((response.wall-bulk)*stress**2, -2*response.wall_from_f*stress*f,
                   response.slip_from_f*f*f))
    return pi*radius*bulk*stress**2, pi*radius*spring
