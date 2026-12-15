"""Reduced normal-constant sections on an unfitted Cartesian Q1 background."""
import numpy as np
from scipy.integrate import quad
from scipy.sparse import coo_matrix

from experiment import write

half_width = .5
unit = 1.e-9


def target(s):
    # Signed speed, stationary on [-.5,.5], C² at both edges.
    return unit*np.sign(s)*np.sin(np.pi*np.maximum(abs(s)-.5, 0.)/1.5)**4


def shear_rate(s, z, redistribute=True):
    r = z/half_width
    mean = target(s)*(1+.4*(r*r-1/3))/(2*half_width)
    return mean + (unit*r/half_width if redistribute else 0.)


def traction(s):
    return 30.e6*(1+.4*np.sin(1.3*s))


def cuts(s, tangent, normal, h, shift):
    """Two Gauss points per cut segment integrate Q1 restrictions exactly."""
    nodes = [-half_width, half_width]
    for i in range(2):
        if abs(normal[i]) > 1.e-14:
            ends = (s*tangent[i]+normal[i]*np.array(nodes[:2]))/h-shift[i]
            grid = np.arange(np.floor(ends.min())+1, ends.max())
            nodes.extend(((grid+shift[i])*h-s*tangent[i])/normal[i])
    ends = np.unique(nodes)
    radius = np.diff(ends)/2
    z = ends[:-1] + radius
    return np.r_[z-radius/np.sqrt(3), z+radius/np.sqrt(3)], np.tile(radius, 2)


def reduced(n, angle, offset):
    h = 1/n
    shift = np.array([offset, -.7*offset])
    tangent = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
    normal = np.array([-tangent[1], tangent[0]])
    mid = np.arange(-2+h/2, 2, h)
    stations = np.sort(np.r_[mid-h/np.sqrt(12), mid+h/np.sqrt(12)])
    ds = h/2
    data = [cuts(s, tangent, normal, h, shift) for s in stations]
    z, dz = np.concatenate(data, axis=1)
    row = np.repeat(np.arange(len(stations)), [len(pair[0]) for pair in data])
    xy = (stations[row, None]*tangent + z[:, None]*normal)/h-shift
    origin = np.floor(xy).astype(int)
    x, y = (xy-origin).T
    nodes = origin[:, None, :] + np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
    indices, inverse = np.unique(nodes.reshape(-1, 2), axis=0, return_inverse=True)
    basis = np.column_stack([(1-x)*(1-y), x*(1-y), (1-x)*y, x*y])
    normal_integral = coo_matrix(((basis*dz[:, None]).ravel(), (row.repeat(4), inverse)),
                                 shape=(len(stations), len(indices))).tocsr()
    coordinates = (indices+shift)*h
    s_node, z_node = coordinates @ tangent, coordinates @ normal
    q = shear_rate(s_node, z_node)
    # A different, asymmetric section weight, strictly positive.
    w = (1+.6*z/half_width*np.cos(stations[row]))/(2*half_width)
    mass = np.bincount(row, dz*w)
    rate = (normal_integral@q)/mass
    test = traction(stations)
    load = normal_integral.T @ (test*ds/mass)
    expected = target(stations)
    error = np.sqrt(ds*np.sum((rate-expected)**2)/4)/unit
    plateau = abs(stations) < .5-np.sqrt(2)*h
    stationary = np.max(abs(rate[plateau]))/unit
    zero = normal_integral @ shear_rate(s_node, z_node, False)
    assert np.all(zero[plateau] == 0)
    # Pull back the same nodal field by direct two-stage interpolation.
    def sample(values):
        ll, lr, ul, ur = values[inverse.reshape(-1, 4)].T
        return (1-y)*(ll+x*(lr-ll)) + y*(ul+x*(ur-ul))

    lift = rate[row]
    work = test @ rate * ds
    integral = quad(lambda s: traction(s)*target(s), -2., 2., points=[-.5, .5], epsabs=1.e-15)[0]
    work_error = abs(work-integral)
    defect = 0.
    variation = np.random.default_rng(71).normal(size=len(q))*unit
    for direction in [variation, q]:
        volume = ds*np.sum(dz*test[row]*sample(direction))
        line = ds*test @ ((normal_integral@direction)/mass)
        defect = max(defect, abs(volume-load@direction), abs(line-volume))
    weak = np.max(abs(np.bincount(row, dz*(w*lift-sample(q)))))/unit
    pointwise = np.max(abs(w*lift-sample(q)))*half_width/unit
    constant = np.max(abs((normal_integral @ np.ones_like(q))/mass-2*half_width))
    wrong = abs(work-np.sum(sample(q)*test[row]*w*dz*2*half_width)*ds)
    # Spread computed across actual quadrature locations on each cut.
    ends = np.r_[0, np.cumsum([len(pair[0]) for pair in data])[:-1]]
    spread = np.max(np.maximum.reduceat(lift, ends)-np.minimum.reduceat(lift, ends))
    assert max(weak, stationary, constant, np.max(abs(mass-1))) < 5.e-14
    assert defect < 1.e-14 and spread == 0 and pointwise > .5 and wrong > 1.e-3
    if angle == 23 and offset == .37 and n in (4, 64):
        write(f"rate_{n}.csv", [dict(position_m=s, rate_m_s=v, exact_m_s=u)
                               for s, v, u in zip(stations, rate, expected)])
    return dict(n=n, angle_deg=angle, shift=offset, rms_U=error, stationary_U=stationary,
                spread_m_s=spread, weak_U=weak, constant_error_m=constant,
                work_abs_W_m=work_error, adjoint_W_m=defect, pointwise=pointwise,
                wrong_measure_W_m=wrong)


def strong_constraint(n, angle):
    """Nullspace of the exact cell gradient tested at all four corners."""
    c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    ids = np.arange((n+1)**2).reshape(n+1, n+1)
    rows = []
    for i in range(n):
        for j in range(n):
            for x, y in [(0, 0), (1, 0), (0, 1), (1, 1)]:
                r = np.zeros_like(ids, dtype=float)
                r[i:i+2, j+y] -= s*np.array([-1, 1])
                r[i+x, j:j+2] += c*np.array([-1, 1])
                rows.append(r.ravel())
    _, singular, vectors = np.linalg.svd(rows, full_matrices=False)
    null = vectors[singular < 1.e-11]
    assert len(null) == (n+1 if angle == 0 else 2)
    x, y = np.indices(ids.shape)/n
    wave = np.cos(2*np.pi*(c*x+s*y)).ravel()
    best = null.T @ (null @ wave)
    return np.linalg.norm(best-wave)/np.linalg.norm(wave)


if __name__ == "__main__":
    rows = []
    for angle in [0, 23, 45, 67]:
        locking = strong_constraint(8, angle)
        print("angle", angle, "best strong relative nodal error", locking)
        assert locking < 1.e-12 if angle == 0 else locking > .9
        for offset in [0., .37]:
            group = [reduced(n, angle, offset) for n in (4, 8, 16, 32, 64)]
            errors = np.array([r["rms_U"] for r in group])
            order = np.log2(errors[-2]/errors[-1])
            assert order > 1.85 and errors[-1] < .001
            print(offset, errors[-1], order)
            rows.extend(group)
    write("sections.csv", rows)
