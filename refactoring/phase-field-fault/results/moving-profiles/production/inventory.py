"""Independent native storage and DG AT1 inventory. Results in J/m."""
import numpy as np

from mobile import along, moments, nodes, weights
from records import check, compliance, peak
from run import G, H, B


def fracture(pilot, phase):
    # Uniform square cells. Evaluate the symmetric interior penalty energy
    # once per shared face, including both normal gradient traces.
    h, ell, penalty = 1/32, .25, 10.
    d = pilot.grid(phase)
    derivative = np.column_stack((nodes*0., np.ones(6), 3*nodes)) @ moments*2/h
    gradient = 0.
    for axis in (1, 3):
        gradient += pilot.area @ pilot.flat(along(derivative, d, axis)**2)
        patch = d if axis == 1 else d.transpose(2, 3, 0, 1)
        traces = along(np.array([[1., -1., 1.], [1., 1., 1.]]) @ moments, patch)
        slopes = along(np.array([[0., 1., -3.], [0., 1., 3.]]) @ moments*2/h, patch)
        jump = traces[:-1, 1]-traces[1:, 0]
        flux = slopes[:-1, 1]+slopes[1:, 0]
        gradient += (h/2*weights*(penalty*9/h*jump**2-jump*flux)).sum()
    return 26.6666666667*3/8*((pilot.area @ phase)/ell+ell*gradient)


def stress(data, prefix):
    xx, yy, xy = [data[prefix+key] for key in ("xx", "yy", "xy")]
    return np.array([xx, yy, -xx-yy, xy])


def cohesive(a, phi):
    C = compliance(phi)
    check(a[C == 0], 0.)
    return G/2*np.divide(a*a, C, where=C > 0, out=np.zeros_like(C))


def bulk(tensor):
    return ((tensor**2).sum(axis=0)+tensor[3]**2)/(4*G)


def gradients(p):
    """Evaluate Q2 gradients and Q1 pressure in the original cell numbering."""
    from mobile import nodes
    fields = np.vstack([np.loadtxt(f, delimiter=",", skiprows=1, converters={0: lambda x: int(x.split("_")[0])})
                        for f in p.folder.glob("fields-0001-r*.csv")])
    r = (nodes+1)/2
    v = np.column_stack(((1-r)*(1-2*r), 4*r*(1-r), r*(2*r-1)))
    derivative = 32*np.column_stack((4*r-3, 4-8*r, 4*r-1))
    linear = np.column_stack((1-r, r))

    def coefficients(component, local):
        cell, _, index, value = fields[fields[:, 1] == component].T
        table = np.zeros((2048, np.size(local)))
        table[cell.astype(int), index.astype(int)] = value
        return table[:, local]

    pressure = linear @ coefficients(2, [[0, 2], [1, 3]]) @ linear.T
    x, y = [coefficients(k, [[0, 4, 2], [6, 8, 7], [1, 5, 3]]) for k in (0, 1)]
    ux, vy = derivative @ x @ v.T, v @ y @ derivative.T
    shear = .5*(v @ x @ derivative.T+derivative @ y @ v.T)
    div = ux+vy
    rate = np.array([ux-div/3, vy-div/3, -div/3, shear]).reshape(4, -1)
    return rate, 2*H*(p.area @ (pressure*div).ravel())


def stress_flux(p, leg):
    """SSPRK3 stage face fluxes of stored energy, positive inflow and outflow."""
    from mobile import along, moments
    tensor = stress(leg, "dg")
    modal = np.array([along(moments, p.grid(field)) for field in tensor])
    inlet = np.array([-2500.125, 2500.125, 0., 0.])
    incoming = .03*bulk(inlet)
    outgoing = 0.

    def euler(u):
        down = u.sum(axis=2)
        up = np.roll(down, 1, axis=1)
        up[:, 0] = inlet[:, None, None]
        rhs = np.stack([up-down, 3*(2*u[:, :, 0]-up-down), 5*(2*u[:, :, 1]+up-down)], axis=2)
        return u+.096*rhs, (bulk(down[:, -1])*weights/64).sum()

    for _ in range(10):
        trial, f0 = euler(modal)
        trial, f1 = euler(trial)
        trial, f2 = euler(.75*modal+.25*trial)
        modal = modal/3+2*trial/3
        outgoing += .003*(f0+f1+4*f2)/6
    return incoming, outgoing


def ledger(p, raw):
    d, e = p.first, p.second
    w = p.area
    start, mid, end = d["phi0"], d["phi1"], e["phi1"]
    Eb = [w @ bulk(stress(data, key)) for data, key in
          [(d, "stress"), (d, "transport"), (e, "stress"), (e, "dg"), (e, "transport")]]
    Ec = [w @ cohesive(data[key+"yy"]-data[key+"xx"], phi) for data, key, phi in
          [(d, "A", start), (d, "arrived", mid), (e, "A", mid), (e, "arrived", end)]]
    gamma = [fracture(p, phi) for phi in (start, mid, end)]
    limiter = [Ec[i]-w @ cohesive(a, phi) for i, a, phi in zip((1, 3), raw, (mid, end))]
    tau = .5*(stress(d, "transport")+stress(e, "stress"))
    a = .5*(d["arrivedyy"]-d["arrivedxx"]+e["Ayy"]-e["Axx"])
    Db, Dc = 4*H*G/1.e8*np.array([w @ bulk(tau), w @ cohesive(a, mid)])
    book = np.genfromtxt(p.folder/"balance-0001.csv", delimiter=",", names=True)
    Df, wall = book["Df"], book["Wext"]
    check([Eb[-1], Ec[-1], gamma[-1], Db, Dc, Eb[3]-Eb[2]],
          [book[k] for k in ("bulk", "cohesive", "fracture", "Db", "Dc", "projection_energy")])
    incoming = Eb[1]-Eb[0]+Ec[1]-Ec[0]+gamma[1]-gamma[0]
    outgoing = Eb[4]-Eb[3]+Ec[3]-Ec[2]+gamma[2]-gamma[1]
    check([incoming+outgoing, outgoing], [book["transport_energy"], book["outgoing_transport_energy"]])
    rate, pressure = gradients(p)
    q = e["signed0"]/(2*H)
    rate[0] += .5*q
    rate[1] -= .5*q
    predicted = (2*B-1)*stress(d, "transport")+4*G*B*H*rate
    gradient_error = peak(predicted-stress(e, "stress"))
    # Subtraction of the 6 m/s translation in differentiating published
    # velocities is ill-conditioned. Retain the original 1e-8 Pa scale.
    assert gradient_error < 1.e-8
    defect = Eb[2]-Eb[1]+Ec[2]-Ec[1]+Db+Dc+Df-wall-pressure
    check(defect, 0.)
    fi, fo = stress_flux(p, d)
    gi, go = stress_flux(p, e)
    return dict(ranks=p.ranks, bulk0=Eb[0], bulk_in=Eb[1], bulk_raw=Eb[2], bulk_dg=Eb[3], bulk1=Eb[4],
                cohesive0=Ec[0], cohesive_in=Ec[1], cohesive_raw=Ec[2], cohesive1=Ec[3],
                fracture0=gamma[0], fracture_in=gamma[1], fracture1=gamma[2],
                wall=wall, pressure=pressure, Db=Db, Dc=Dc, Df=Df, defect=defect,
                gradient_stress_Pa=gradient_error, projection=Eb[3]-Eb[2], incoming=incoming,
                outgoing=outgoing, limiter_in=limiter[0], limiter_out=limiter[1],
                inlet1=fi, outlet1=fo, inlet2=gi, outlet2=go,
                transport1=incoming-fi+fo-limiter[0], transport2=outgoing-gi+go-limiter[1])
