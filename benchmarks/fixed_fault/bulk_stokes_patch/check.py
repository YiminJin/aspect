"""Independent tensor-product quadrature in physical coordinates for the Stokes patch."""
import csv
from functools import lru_cache
from pathlib import Path

import numpy as np

N = 8
DT, G, ETA, SPEED = .025, 100., 20., .04
B = 1 / (1 + .5 * DT * G / ETA)
K = B * G * .5 * DT
ROW_ATOL, RTOL, END_ATOL = 2e-11, 2e-11, 2e-10


def check(label, measured, expected, atol=ROW_ATOL, units=""):
    a, b = np.broadcast_arrays(measured, expected)
    error = np.abs(a-b)
    bad = np.argwhere(~np.isfinite(error) | (error > atol + RTOL*np.abs(b)))
    if len(bad):
        i = tuple(bad[0])
        raise ValueError(f"{label} {i}: expected {b[i]:.16g}, observed {a[i]:.16g}, "
                         f"defect {a[i]-b[i]:+.9g} {units}")
    return float(np.max(error))


def phase(y, profile):
    if profile == "uniform":
        return np.full_like(y, .2)
    return .2*np.maximum(0., 1-8*np.abs(y-.5))**2


def weight(y, route, profile):
    d = phase(y, profile)
    excess = 4*d*(1+d)/(1-d)**2
    return excess


@lru_cache(None)
def gauss(order):
    x, w = np.polynomial.legendre.leggauss(order)
    return (1+x)/2, w/2


def interval(left, right, order):
    x, w = gauss(order)
    return left+(right-left)*x, (right-left)*w


@lru_cache(None)
def normalization(route, profile, order):
    # Mature rays use adaptive Q12 panels over cells. Independent Q32
    # converges to roundoff.
    n = 32
    return sum(w @ weight(y, route, profile) for y, w in
               (interval(j/N, (j+1)/N, n) for j in range(N)))


def shear_density(y, route, profile, order):
    return weight(y, route, profile)/normalization(route, profile, order)


def basis(x, i, degree):
    t = N*x-i
    if degree == 1:
        return np.array([1-t, t]), np.array([-np.ones_like(t), np.ones_like(t)])*N
    return (np.array([(1-t)*(1-2*t), 4*t*(1-t), t*(2*t-1)]),
            N*np.array([4*t-3, 4-8*t, 4*t-1]))


def keys():
    return [(c, i, j) for c in range(3) for i in range((N if c==2 else 2*N)+1)
            for j in range((N if c==2 else 2*N)+1)]


KEYS = keys()


def fixed(key):
    c, i, j = key
    return (i==j==0) if c==2 else (i in (0, 2*N) or j in (0, 2*N))


def position(key):
    c, i, j = key
    return np.array([i, j])/(N if c==2 else 2*N)


def describe(key):
    x, y = position(key)
    return f"{('x-momentum','y-momentum','continuity')[key[0]]} ({x:g},{y:g}) m, {'reaction' if fixed(key) else 'free'}"


@lru_cache(None)
def reference(route, profile, order, ridge_speed=1e-30):
    # Columns are R(0), R(V), J*d, R at the ordinarily imposed V, and
    # an offline wrong-time-level R(0) and J*d without the 1/3 correction.
    rows = {k: np.zeros(6) for k in KEYS}
    ordinary = SPEED if profile == "uniform" else ridge_speed
    for iy in range(N):
        for ix in range(N):
            left, right = ix/N, (ix+1)/N
            edges = [left, right]
            for a, b in zip(edges, edges[1:]):
                xp, wx = interval(a, b, order)
                yp, wy = interval(iy/N, (iy+1)/N, order)
                x, y = np.meshgrid(xp, yp, indexing='ij')
                area = wx[:, None]*wy
                density = shear_density(y, route, profile, order)
                parent = 1+.3*y
                p = .5+.16*x-.1*y+.08*x*y
                dp = .2*x+.1*y
                div = .16*x-.24*y
                for c in range(3):
                    degree = 1 if c == 2 else 2
                    vx, dx = basis(xp, ix, degree)
                    vy, dy = basis(yp, iy, degree)
                    for i in range(degree+1):
                        for j in range(degree+1):
                            row = rows[c, degree*ix+i, degree*iy+j]
                            if c == 2:
                                continuity = -np.sum(area*vx[i,:,None]*vy[j]*div)
                                row[2] += continuity
                                row[5] += continuity
                                continue
                            gx, gy = dx[i,:,None]*vy[j], vx[i,:,None]*dy[j]
                            diag, shear = (gx, gy) if c == 0 else (gy, gx)
                            bulk = (B*parent-p)*diag + K*.6*shear
                            slip = K*SPEED*density*shear
                            ddiag = .16*x if c == 0 else -.24*y
                            tangent = (2*K*(ddiag-div/3)-dp)*diag + (2*K*.07)*shear
                            endpoint = ((2*B-1)*parent-p)*diag + 2*K*.6*shear
                            no_trace = (2*K*ddiag-dp)*diag + (2*K*.07)*shear
                            for k, term in enumerate((bulk, bulk-slip, tangent, bulk-(ordinary/SPEED)*slip, endpoint, no_trace)):
                                row[k] += np.sum(area*term)
    return np.array([rows[k] for k in KEYS])


def read(directory, stem, rank):
    with (directory/f"{stem}-{rank}.csv").open() as stream:
        return list(csv.DictReader(stream))


def from_point(c, x, y):
    n = N if c==2 else 2*N
    i, j = round(n*x), round(n*y)
    if max(abs(n*x-i), abs(n*y-j)) > 1e-10:
        raise ValueError(f"Unexpected support point {(c, x, y)}")
    return c, i, j


def stress_stages(profile, speed, pulse):
    """Independent Cartesian strong DGQ2 advection with the accepted u=(speed*y,0)."""
    nodes = np.array([0., .5, 1.])
    y = (np.arange(N)[:,None] + nodes)/N
    normal = (2*B-1)*(1+.3*y)
    shear = 2*K*(.6-speed*shear_density(y, "mature", profile, 32))
    # (cell y, cell x, local y, local x, Cartesian component). Ridge slip
    # at the ordinary floor is below 4e-21 Pa, including its Q2 projection.
    recovered = np.broadcast_to(np.stack([normal, normal, shear], axis=-1)[:,None,:,None,:],
                                (N,N,3,3,3)).copy()

    def inlet_stress(yq, time):
        inlet = 1+.3*yq
        return np.stack([inlet + (pulse if time>DT/2 else 0.), inlet, 0*yq], axis=-1)

    return recovered, advect_shear(recovered, speed, DT/2, DT/2, inlet_stress)


def advect_shear(source, speed, start, duration, inlet_stress):
    """One SSPRK3 half-step on a square grid, with speed times transverse position."""
    n = source.shape[0]
    nodes = np.array([0., .5, 1.])
    # Exact transverse L2 projection of the product y*Q2. In the flow
    # direction, integration by parts gives -u*d_x plus the left-face lift.
    g, w = gauss(4)
    legendre = np.polynomial.legendre.legvander
    modes = legendre(2*nodes-1, 2)
    quadrature = legendre(2*g-1, 2)
    interpolate = quadrature @ np.linalg.inv(modes)
    project = modes @ np.diag([1,3,5]) @ (quadrature.T*w)
    lift = modes @ [1,-3,5]
    derivative = np.array([[-3,4,-1],[-1,0,1],[1,-4,3]])
    yq = (np.arange(n)[:,None]+g)/n

    def rhs(field, time):
        q = np.einsum("ij,abjkc->abikc", interpolate, field)
        upstream = np.roll(q[:,:,:,-1,:], 1, axis=1)
        upstream[:,0] = inlet_stress(yq, time)
        jump = upstream-q[:,:,:,0,:]
        action = (jump[:,:,:,None,:]*lift[None,None,None,:,None]
                  - np.einsum("ij,abkjc->abkic", derivative, q))
        return n*speed*np.einsum("ij,aj,abjkc->abikc", project,yq,action)

    first = source + duration*rhs(source, start)
    second = .75*source + .25*(first + duration*rhs(first, start+duration))
    return (source + 2*(second + duration*rhs(second, start+.5*duration)))/3


def dg_field(directory, stem, ranks):
    """Preserve each side of a DG face, including at MPI partition boundaries."""
    data = np.full((N,N,3,3,3), np.nan)
    for rank in range(ranks):
        points = read(directory,stem,rank)
        if not points:
            raise ValueError(f"No owned {stem} coefficients on rank {rank}")
        for p in points:
            cx, cy, x, y = (float(p[k]) for k in ("cell_x","cell_y","x","y"))
            indices = (N*cy,N*cx,2*N*(y-cy),2*N*(x-cx))
            key = tuple(round(v) for v in indices)
            if any(abs(i-v)>1e-10 or not 0<=i<size for i,v,size in zip(key,indices,data.shape[:4])):
                raise ValueError(f"Unexpected DG support point {(cx,cy,x,y)}")
            if np.isfinite(data[key]).any():
                raise ValueError(f"Duplicate {stem} coefficient at {key}")
            data[key] = [float(p[k]) for k in ("xx","yy","xy")]
            if not np.isfinite(data[key]).all():
                raise ValueError(f"Nonfinite {stem} at {key}")
    if not np.isfinite(data).all():
        raise ValueError(f"Incomplete or nonfinite {stem} in {directory}")
    return data


def measurements(directory, ranks, profile, route, ridge_speed=1e-30, pulse=0.):
    rows, assembled = {}, {}
    ordinary = SPEED if profile=="uniform" else ridge_speed
    recovery, publication = stress_stages(profile, ordinary, pulse)
    actual_recovery = dg_field(directory, "recovered", ranks)
    actual_publication = dg_field(directory, "endpoint", ranks)
    rec_error = check(f"{directory} recovered DG", actual_recovery, recovery, END_ATOL, "Pa")
    dg_error = check(f"{directory} published DG", actual_publication, publication, END_ATOL, "Pa")
    samples = []
    for rank in range(ranks):
        entries = read(directory, "rows", rank)
        if not entries:
            raise ValueError(f"No owned mechanical rows on rank {rank}")
        for r in entries:
            c, x, y = int(r["c"]), float(r["x"]), float(r["y"])
            key = from_point(c, x, y)
            if bool(int(r["constrained"])) != fixed(key):
                raise ValueError(f"Constraint mismatch at {describe(key)}")
            if fixed(key):
                prescribed = (.3*y, .3*x, .5)[c]
                check(f"{directory} physical lift {describe(key)}", float(r["lift"]), prescribed)
            rows.setdefault(key, np.zeros(4))[:] += [float(r[k]) for k in ("bulk","formed","tangent","ordinary")]
        if route == "mature":
            for r in read(directory, "assembled", rank):
                key = from_point(int(r["c"]), float(r["x"]), float(r["y"]))
                if key in assembled:
                    raise ValueError(f"Duplicate condensed row {describe(key)}")
                assembled[key] = [float(r["ordinary"]), float(r["tangent"])]
        points = read(directory, "native", rank)
        if not any(float(p["rate"])>.001 for p in points):
            raise ValueError(f"No slip contribution on rank {rank}")
        samples.extend(points)
        for p in read(directory, "endpoint", rank):
            key = tuple(float(p[k]) for k in ("cell_x","cell_y","x","y"))
            x, y = key[-2:]
            check(f"{directory} fixed phase {key}", [float(p[k]) for k in ("phase_old","phase_new")], phase(y, profile))
            check(f"{directory} endpoint stage velocity {key}", [float(p["u"]), float(p["v"])], [.3*y, .3*x], units="m/s")
            check(f"{directory} equilibrium pressure {key}", float(p["p"]), .5 + .3*B*y, END_ATOL, "Pa")
        for p in read(directory, "recovered", rank):
            check("Outgoing accepted velocity", [float(p["old_u"]),float(p["old_v"])],
                  [ordinary*float(p["y"]),0.],units="m/s")
    if set(rows)!=set(KEYS):
        raise ValueError("Incomplete physical row inventory")
    if route == "mature":
        free = [key for key in KEYS if not fixed(key)]
        if set(assembled) != set(free):
            raise ValueError("Incomplete condensed ASPECT matrix rows")
        for key in free:
            check(f"{directory} assembled matrix and lifted load {describe(key)}",
                  assembled[key], rows[key][[3,2]], units="m²/s" if key[0]==2 else "Pa m")
    return np.array([rows[k] for k in KEYS]), samples, rec_error, dg_error


def native_measure(samples, route, profile, order):
    def column(key):
        return np.array([float(r[key]) for r in samples])
    x, y, segment, area = map(column, ("x","y","segment","area"))
    rho = shear_density(y, route, profile, order)
    rate = SPEED*rho
    check("Native phase", column("phase"), phase(y, profile))
    check("Local prescribed shear rate", column("rate"), rate, units="1/s")
    for component, expected in (("xx", 1+.3*y), ("yy", 1+.3*y), ("xy", 0.)):
        check("Transported parent "+component, column("parent_"+component), expected, END_ATOL, "Pa")
    normal = (2*B-1)*(1+.3*y)
    stress = [normal, normal, 2*K*(.6-rate), -2*normal]
    endpoint_error = check("Pointwise endpoint", np.array([column(k) for k in ("xx","yy","xy","zz")]),
                           stress, END_ATOL, "Pa")
    inside = (x>.25) & (x<.375) & (y>.375) & (y<.5)
    active = inside & (column("phase")>0)
    check("Cut cell segment ID", segment[active], np.floor(3*x[active]), atol=0)
    in_first = inside & (segment==0)
    measure = area[in_first].sum()
    xi,w = interval(.25,.375,order)
    expected = w[xi<1/3].sum()/N
    check("First segment's cut area", measure, expected, units="m²")
    check("Owned area", area.sum(), 1., units="m²")
    return endpoint_error, measure, np.sum(area*rate)


def verify(work: Path, ranks, ridge_speed=1e-30, inspect=False):
    for profile in ("uniform", "ridge"):
        reference_by_route = {}
        for nr in ranks:
            route, order = "mature", 8
            directory = work/f"{profile}-{route}-{nr}"
            data, samples, rec, dg = measurements(directory, nr, profile, route, ridge_speed)
            ref = reference(route, profile, order, ridge_speed)
            error = np.abs(data-ref[:,:4])
            for k, key in enumerate(KEYS):
                check(f"{profile} {route} {describe(key)} [R0,RV,Jd,Rordinary]",
                      data[k], ref[k,:4], units="m²/s" if key[0]==2 else "Pa m")
            # Power of the slip load applied to the positive stage velocity.
            u = np.array([(.3*position(key)[1], .3*position(key)[0], 0)[key[0]] for key in KEYS])
            power = u @ (data[:,0]-data[:,1])
            endpoint, cut, v = native_measure(samples, route, profile, order)
            check("Mechanical power from nodal load", power, K*.6*v, units="W/m")
            check("Integrated prescribed rate", v, SPEED, units="m²/s")
            check("Prescribed slip power", power, K*.6*SPEED, units="W/m")
            is_free = np.array([not fixed(k) for k in KEYS])
            vel = np.array([k[0]<2 for k in KEYS])
            residual_error = error[:,[0,1,3]]
            if np.max(abs(data[~vel,2])) < 1e-5 or np.max(abs(data[vel,2])) < 1e-4:
                raise ValueError("Insufficient directional continuity or momentum signal")
            quad = np.max(np.abs(ref[:,1]-reference(route,profile,24)[:,1]))
            convergence = np.max(np.abs(reference(route,profile,24)[:,1]-reference(route,profile,32)[:,1]))
            check("Refined quadrature convergence", convergence, 0.)
            print(f"{profile} {route} np={nr}: free momentum R {residual_error[is_free & vel].max():.3g} Pa m, "
                  f"free continuity R {residual_error[is_free & ~vel].max():.3g} m²/s, "
                  f"wall reaction {residual_error[~is_free & vel].max():.3g} Pa m, "
                  f"datum reaction {residual_error[~is_free & ~vel].max():.3g} m²/s, "
                  f"momentum Jd {error[vel,2].max():.3g}, "
                  f"continuity Jd {error[~vel,2].max():.3g}, recovered DG {rec:.3g} Pa, published DG {dg:.3g} Pa, "
                  f"native endpoint {endpoint:.3g} Pa, cut area {cut:.12g} m², power {power:.12g} W/m, "
                  f"quadrature effect {quad:.5g} Pa m, Q24–32 {convergence:.3g}", flush=True)
            if profile=="uniform":
                perturbed = work/f"uniform-outgoing-pulse-{route}-{nr}"
                _, _, pulse_rec, pulse_pub = measurements(perturbed,nr,profile,route,ridge_speed,pulse=1.)
                dr = dg_field(perturbed,"recovered",nr)-dg_field(directory,"recovered",nr)
                dp = dg_field(perturbed,"endpoint",nr)-dg_field(directory,"endpoint",nr)
                baseline, published = stress_stages(profile,SPEED,0.)
                _, expected = stress_stages(profile,SPEED,1.)
                check("Recovery invariant under outgoing pulse", dr, 0., END_ATOL, "Pa")
                response_error = check("Outgoing inlet response", dp, expected-published, END_ATOL, "Pa")
                corner = (-1,0,2,0,0)
                if dp[corner] < .02 or np.max(abs(published-baseline)) < .005:
                    raise ValueError("Outgoing inlet control lacks a resolvable transport signal")
                print(f"uniform outgoing +1 Pa xx np={nr}: recovered {pulse_rec:.4g} Pa, "
                      f"published {pulse_pub:.4g} Pa, max recovered change {abs(dr).max():.4g} Pa, "
                      f"upper-left published change {dp[corner]:.12g} Pa, response error {response_error:.4g} Pa")
            if route in reference_by_route:
                check("Partition comparison", data, reference_by_route[route])
            reference_by_route[route] = data
            if profile=="uniform" and route=="mature" and nr==ranks[0]:
                bad = np.flatnonzero(is_free & vel & (np.abs(data[:,0]-ref[:,4])>ROW_ATOL+RTOL*abs(data[:,0])))
                if not len(bad):
                    raise ValueError("Wrong endpoint stress passed the stage equation")
                j = bad[0]
                row_id = next(r["id"] for rank in range(nr) for r in read(directory, "rows", rank)
                              if from_point(int(r["c"]), float(r["x"]), float(r["y"])) == KEYS[j])
                print(f"Endpoint-in-momentum negative control: row {row_id}, {describe(KEYS[j])}, "
                      f"expected {ref[j,0]:.16g}, variant {ref[j,4]:.16g}, defect {ref[j,4]-ref[j,0]:+.9g} Pa m")
                bad = np.flatnonzero(is_free & vel & (np.abs(data[:,2]-ref[:,5])>ROW_ATOL+RTOL*abs(data[:,2])))
                if not len(bad):
                    raise ValueError("Omitting the plane-strain one-third correction passed the directional check")
                j = bad[0]
                row_id = next(r["id"] for rank in range(nr) for r in read(directory, "rows", rank)
                              if from_point(int(r["c"]), float(r["x"]), float(r["y"])) == KEYS[j])
                print(f"Omitted one-third correction: row {row_id}, {describe(KEYS[j])}, "
                      f"expected {ref[j,2]:.16g}, variant {ref[j,5]:.16g}, defect {ref[j,5]-ref[j,2]:+.9g} Pa m")
