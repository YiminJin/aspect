"""B3. Prescribed dry shape, frame and moving-section diagnostics."""
from pathlib import Path
import sys

import numpy as np

from balance import density, shape_leg
from checks import close, maximum, save
from mechanics import G, gauss


def exchange(restricted):
    dz = np.ones(2)
    a = np.array([[.005], [.015]])
    shear = np.array([.316, .356])
    profile = lambda t: np.array([2-np.cos(np.pi*t), 2+np.cos(np.pi*t)])
    rows = []
    for left, right in ((0., 1.), (1., 2.)):
        H0, H1 = profile(left), profile(right)
        end, XH, Xa = shape_leg(a, H0, H1, dz, restricted)
        virtual = shear @ (end-a)[:, 0]
        reaction = 0.
        if restricted:
            # Alternative with s_a=0. Remove the admitted constant traction
            # at each time. Its action on the redistribution is zero.
            time, w = gauss(np.array([left, right]), 16)
            for t, dt in zip(time, w):
                chi = profile(t)/4
                r = shear-chi @ shear
                close("admitted power", r @ chi, 0.)
                q = .005*np.pi*np.sin(np.pi*t)*np.array([1, -1])
                reaction += dt*r @ q
            close("redistribution", reaction, virtual)
            assert abs(reaction) > 3.e-4
        start = dz @ density(a[:, 0], H0)
        finish = dz @ density(end[:, 0], H1)
        if left == 0.:
            close("swap", finish, .0005 if restricted else .001166666666666667)
            close("virtual", virtual, -.0004 if restricted else 0.)
        close("U", dz @ end, .02)
        rows.append(dict(law="R" if restricted else "L", t=right, a1=end[0, 0], a2=end[1, 0],
                         start=start, end=finish, XH1=XH[0, 0], XH2=XH[1, 0],
                         Xa1=Xa[0, 0], Xa2=Xa[1, 0], virtual=virtual, reaction=reaction))
        a = end
    close("reverse", a[:, 0], [.005, .015])
    return rows


def geometry():
    # Uniform compliance scaling at fixed chi and U.
    H = np.array([1., 3.])
    a = .005*H
    after = 1.5*H
    t, w = gauss(np.arange(2.), 16)
    change = w @ (G*.02**2/(4+2*t)**2)
    close("fixed chi", density(a, H).sum()-density(a, after).sum(), change)

    theta = np.pi/6
    c, s = np.cos(theta), np.sin(theta)
    Q = np.array([[c, -s], [s, c]])
    P = np.array([[0., .5], [.5, 0.]])
    rotated = Q @ P @ Q.T
    A = .02*P
    carried = 2*np.sum(A*rotated)
    spun = 2*np.sum((Q @ A @ Q.T)*rotated)
    close("fixed Cartesian", carried, .02*np.cos(2*theta))
    close("objective rotation", spun, .02)
    close("tensor norm", np.linalg.norm(A), np.linalg.norm(Q @ A @ Q.T))

    # A material two-layer quadrature. J1=1+.4t, J2=1.
    J = np.array([1.4, 1.])
    end = J @ density(a, H)
    weight_work = w @ (.4*np.ones_like(t))*density(a, H)[0]
    close("Jacobian", end-density(a, H).sum(), weight_work)
    dchi = -.4*H[:, None]/(4+.4*t)**2
    missing = w @ ((1+.4*t)*dchi[0]+dchi[1])
    close("d normalization", missing+.4*w @ (1/(4+.4*t)), 0.)

    # Advect e=2+z-.4t through [.1t,1+.2t].
    energy = lambda z, t: 2+z-.4*t
    incoming = w @ (.3*energy(.1*t, t))
    outgoing = w @ (.2*energy(1+.2*t, t))
    initial = w @ energy(t, 0.)
    final = 1.1*w @ energy(.1+1.1*t, 1.)
    close("relative flux", final-initial, incoming-outgoing)
    assert maximum(missing) > .08 and abs(final-initial) > .01
    return [dict(scaling_XH=change, carried=carried, rotated=spun, projected_loss=G/2*(spun**2-carried**2),
                 weighted_U=J @ a, weighted_I=J @ H, weight_work=weight_work, missing=missing,
                 incoming=incoming, outgoing=outgoing, initial=initial, final=final)]


if __name__ == "__main__":
    out = Path(sys.argv[1])
    save(out/"layers.csv", exchange(False)+exchange(True))
    save(out/"geometry.csv", geometry())
