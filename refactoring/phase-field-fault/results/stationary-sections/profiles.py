"""Independent normal integrals, including both sides of a known oblique cut."""
from pathlib import Path
import sys

import numpy as np
from scipy.integrate import quad
from scipy.special import roots_legendre

from checks import close, save

ell = .25
width = 2*ell


def normal_shapes(name, r):
    """r = z / width. Both densities vanish outside the shared support."""
    if name == "AT1":
        return 3*np.maximum(1-abs(r), 0.)**2/(4*ell)
    return 15*np.maximum(1-r*r, 0.)**2/(16*width)


def moments(name, x, lo, hi):
    # The continuation is supplied at every arclength x, measured in metres.
    # Split at r=0 for the cusp of the bounded AT1 density.
    def values(r):
        density = normal_shapes(name, r)
        speed = .12+.04*x
        shear = .50+.10*x+.05*r
        return np.array([density, density**2, density*speed, density*shear, density*speed*shear])

    nodes, weights = roots_legendre(8)
    result = np.zeros(5)
    for left, right in [(lo, min(hi, 0.)), (max(lo, 0.), hi)]:
        if right > left:
            half = (right-left)/2
            result += width*half*(values(left+half*(1+nodes)) @ weights)
    return result


def main(out):
    def pole(r):
        # Evaluate 1-phi as r(2-r) to retain precision near the peak.
        phi = (1-r)**2
        return phi*(1+phi)/(r*(2-r))**2

    cuts = []
    for ratio in (1/4, 1/16, 1/64, 1/256, 1/1024, 1/4096, 1/16384):
        # Logarithmic substitution resolves the positive half of the pole.
        integral, error = quad(lambda y: np.exp(y)*pole(np.exp(y)), np.log(ratio), 0.,
                               epsabs=1e-12, epsrel=1e-13)
        integral *= 2*width
        cuts.append(dict(cut_m=ratio*width, H=pole(ratio), integral_m=integral,
                         scaled=ratio*integral/width, quadrature_error_m=2*width*error))
    assert abs(cuts[-1]["scaled"]-1.) < .002
    save(out/"cutoff.csv", cuts)

    shapes, boundary = [], []
    for name, squared, variance in [("AT1", 9/(20*ell), width**2/10),
                                    ("compliance", 5/(7*width), width**2/7)]:
        def integrate(function):
            return 2*width*quad(lambda r: function(normal_shapes(name, r), r*width), 0, 1)[0]

        norm = integrate(lambda chi, z: chi)
        chi2 = integrate(lambda chi, z: chi**2)
        second = integrate(lambda chi, z: z*z*chi)
        close(name, [norm, chi2, second], [1, squared, variance], atol=1e-13, rtol=0.)
        shapes.append(dict(profile=name, norm=norm, peak=normal_shapes(name, 0.),
                           rms_m=np.sqrt(second), chi2_per_m=chi2))

        # Physical domain z <= width*(x/1m-1), x in [0,2] m.
        # Test both Q1 rows separately over the 2 m line.
        inside, outside = np.zeros((2, 5)), np.zeros((2, 5))
        nodes, weights = roots_legendre(10)
        for left in (0., 1.):
            for x, dx in zip(left+.5*(1+nodes), .5*weights):
                test = dx*np.array([1-x/2, x/2])
                inside += np.outer(test, moments(name, x, -1., x-1))
                outside += np.outer(test, moments(name, x, x-1, 1.))
        # On the complete symmetric section the term odd in z cancels.
        # Each basis integrates to 1 m. Its x and x² moments follow directly.
        for i, (first, second) in enumerate([(2/3, 2/3), (4/3, 2.)]):
            full = np.array([1., squared, .12+.04*first, .5+.1*first,
                             .06+.032*first+.004*second])
            close("completed boundary", inside[i]+outside[i], full, atol=2e-13, rtol=0.)
            assert np.all(abs(inside[i]-full) > 1e-3)
            for j, quantity in enumerate(("support", "chi2", "rate", "shear", "power")):
                boundary.append(dict(profile=name, node=i, quantity=quantity,
                                     interior=inside[i, j], exterior=outside[i, j], full=full[j],
                                     error=abs(inside[i, j]+outside[i, j]-full[j])))
    save(out/"shapes.csv", shapes)
    save(out/"boundary.csv", boundary)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
