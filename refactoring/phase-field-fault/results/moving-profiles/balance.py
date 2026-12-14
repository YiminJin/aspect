"""Parcel identity and exact shape substeps. Positive exchanges leave mechanics."""
from pathlib import Path
import sys

import numpy as np

from mechanics import G, eta, gauss
from checks import close, maximum, save


def phase(H):
    """Invert H = phi (1+phi)/(1-phi)^2 on [0,1)."""
    return 2*H/(1+2*H+np.sqrt(1+8*H))


def compliance(phi):
    return phi*(1+phi)/(1-phi)**2


def density(a, H):
    if np.any((H < 0) | ((H == 0) & (a != 0))):
        raise ValueError("loaded intact material or negative compliance")
    return G/2*np.divide(a*a, H, out=np.zeros_like(a), where=H > 0)


def surface(H, gradient):
    """Separate AT1 diagnostic. Gc = 1 J/m^2, ell = 0.25 m."""
    d = phase(H)
    derivative = gradient*(1-d)**3/(1+3*d)
    return 3/8*(4*d+.25*derivative**2)


def parcel():
    # Nonzero, independent residuals. Neither is fitted to energy.
    def data(t):
        H, a = 1+t+t*t, .02+.03*t**2
        return H, a, density(a, H)

    t, w = gauss(np.arange(2.), 20)
    H, a, _ = data(t)
    q, shear, resistance = .04+t/8, .8-.1*t, .17*t
    spring = G*a/H
    source = .06*t+G/eta*a-q
    reaction = shear-resistance-spring
    terms = dict(slip=w @ (shear*q), friction=w @ (resistance*q),
                 start=data(0.)[2], end=data(1.)[2], relaxation=w @ (G/eta*a*spring),
                 change_H=w @ (spring*a*(1+2*t)/(2*H)),
                 constraint=w @ (reaction*q), exchange=-w @ (spring*source))
    defect = (terms["slip"]+terms["start"]-terms["end"]-terms["friction"]
              -terms["relaxation"]-terms["change_H"]-terms["constraint"]-terms["exchange"])
    close("parcel", defect, 0.)
    return [dict(**terms, defect=defect)]


def phase_force():
    d, a = np.array([.1, .23, .35]), np.array([.01, .006, .009])
    dz = np.array([.3, .5, .7])
    U, H = dz @ a, compliance(d)
    slope = (1+3*d)/(1-d)**3
    rows = []
    for law in ("L", "R"):
        def energy(x):
            h = compliance(x)
            return dz @ density(a, h) if law == "L" else G*U**2/(2*(dz @ h))

        analytic = G/2*slope*(a/H if law == "L" else U/(dz @ H))**2
        for step in (1.e-4, 1.e-5, 1.e-6):
            fd = np.array([(energy(d-v)-energy(d+v))/(2*step) for v in step*np.eye(3)])/dz
            rows.append(dict(law=law, step=step, error_Pa=maximum(analytic-fd),
                             first_Pa=analytic[0], difference_Pa=fd[0]))
        close("negative phase derivative", fd, analytic)
    return rows


def shape_leg(a, H0, H1, dz, restricted):
    """Return local end strain, prescribed-H work and redistribution exchange.

    Fixed positive support, constant I. Compare the explicit split to a
    separate Gauss integral of both powers along the linear compliance path.
    """
    keep = H0 > 0
    close("same support", (H1 > 0).astype(float), keep)
    close("same normalization", dz @ H0, dz @ H1)
    ratio = (dz @ a)/(dz @ H0)
    if restricted:
        close("R parent", a, H0[:, None]*ratio)
        end = H1[:, None]*ratio
        prescribed = G/2*ratio**2*(H1-H0)[:, None]
        exchange = -G*ratio*(end-a)
    else:
        end = a
        prescribed = density(a, H0[:, None])-density(a, H1[:, None])
        exchange = np.zeros_like(a)
    close("shape balance", density(end, H1[:, None])-density(a, H0[:, None])
          + prescribed+exchange, 0.)
    dh = (H1-H0)[keep, None]
    integrated_H, integrated_a = 0., 0.
    for t, w in zip(*gauss(np.arange(2.), 12)):
        u = (a[keep]+t*(end-a)[keep])/(H0[keep, None]+t*dh)
        integrated_H += w*G/2*u*u*dh
        integrated_a -= w*G*u*(end-a)[keep]
    close("integrated prescribed change", integrated_H, prescribed[keep])
    close("integrated redistribution", integrated_a, exchange[keep])
    return end, prescribed, exchange


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    save(out/"parcel.csv", parcel())
    save(out/"derivative.csv", phase_force())
