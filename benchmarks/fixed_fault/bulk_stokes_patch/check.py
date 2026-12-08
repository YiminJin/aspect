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
    return excess if route == "mature" else excess/(1+excess)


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
    # converges to roundoff. Growing normalizes its discrete area/length sum.
    n = 32 if route == "mature" else order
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
    # an offline wrong-time-level R(0), J*d without the 1/3 correction,
    # and J applied to the independent nonuniform shear direction.
    rows = {k: np.zeros(7) for k in KEYS}
    ordinary = SPEED if profile == "uniform" else ridge_speed
    for iy in range(N):
        for ix in range(N):
            left, right = ix/N, (ix+1)/N
            edges = [left, right]
            if route == "growing":
                edges = [left] + [v for v in (1/3, 2/3) if left<v<right] + [right]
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
                # Fixed strip speed gives delta(f)=K/2 because F is symmetric
                # in y. The resulting local delta(gamma) has zero strip mean.
                mixed_rate = weight(y, "growing", profile)*(y-.5)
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
                            mixed = K*(y-mixed_rate)*shear
                            for k, term in enumerate((bulk, bulk-slip, tangent, bulk-(ordinary/SPEED)*slip, endpoint,
                                                      no_trace, mixed)):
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


def measurements(directory, ranks, profile, route, ridge_speed=1e-30):
    rows, assembled, endpoints = {}, {}, set()
    dg_error = 0.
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
            if route == "growing":
                if key in rows:
                    raise ValueError(f"Duplicate owned growing row {key}")
                check(f"{directory} intact tangent {describe(key)}", float(r["bulk_tangent"]), float(r["tangent"]),
                      units="m²/s" if c==2 else "Pa m")
                check(f"{directory} centered derivatives {describe(key)}",
                      [float(r["fd_1e3"]), float(r["fd_1e4"])], float(r["tangent"]),
                      units="m²/s" if c==2 else "Pa m")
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
        count = 0
        for p in read(directory, "endpoint", rank):
            key = tuple(float(p[k]) for k in ("cell_x","cell_y","x","y"))
            if key in endpoints:
                raise ValueError(f"Duplicate DG coefficient {key}")
            endpoints.add(key)
            count += 1
            x, y = key[-2:]
            check(f"{directory} fixed phase {key}", [float(p[k]) for k in ("phase_old","phase_new")], phase(y, profile))
            check(f"{directory} endpoint stage velocity {key}", [float(p["u"]), float(p["v"])], [.3*y, .3*x], units="m/s")
            check(f"{directory} equilibrium pressure {key}", float(p["p"]), .5 + .3*B*y, END_ATOL, "Pa")
            ordinary = SPEED if profile=="uniform" else ridge_speed
            # Uniform shear is exactly DGQ2. In the ridge floor run the
            # entire slip stress is below 4e-21 Pa at either bootstrap speed.
            expected = [(2*B-1)*(1+.3*y)]*2 + [2*K*(.6-ordinary*shear_density(y, route, profile, 32))]
            err = check(f"{directory} accepted DG {key}", [float(p[k]) for k in ("xx","yy","xy")], expected, END_ATOL, 'Pa')
            dg_error = max(dg_error, err)
        if not count:
            raise ValueError(f"No owned DG cells on rank {rank}")
    if set(rows)!=set(KEYS) or len(endpoints)!=9*N*N:
        raise ValueError("Incomplete physical row or DG coefficient inventory")
    if route == "mature":
        free = [key for key in KEYS if not fixed(key)]
        if set(assembled) != set(free):
            raise ValueError("Incomplete condensed ASPECT matrix rows")
        for key in free:
            check(f"{directory} assembled matrix and lifted load {describe(key)}",
                  assembled[key], rows[key][[3,2]], units="m²/s" if key[0]==2 else "Pa m")
    return np.array([rows[k] for k in KEYS]), samples, dg_error


def native_measure(samples, route, profile, order):
    def column(key):
        return np.array([float(r[key]) for r in samples])
    x, y, strip, area = map(column, ("x","y","strip","area"))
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
    check("Cut cell strip ID", strip[active], np.floor(3*x[active]), atol=0)
    in_first = inside & (strip==0)
    measure = area[in_first].sum()
    xi,w = interval(.25,.375,order)
    expected = (1/3-.25)/N if route=="growing" else w[xi<1/3].sum()/N
    check("First strip's cut area", measure, expected, units="m²")
    check("Owned area", area.sum(), 1., units="m²")
    return endpoint_error, measure, np.sum(area*rate)


def mixed_shear_check(directory, ranks, profile, reference_rows):
    mechanical = {k: row[6] for k, row in zip(KEYS, reference_rows)}
    max_phase, max_rate, max_fd = 0., 0., 0.
    max_fd_continuity, phase_signal = 0., 0.
    phase_seen = set()
    for rank in range(ranks):
        for r in read(directory, "rows", rank):
            key = from_point(int(r["c"]), float(r["x"]), float(r["y"]))
            units = "m²/s" if key[0] == 2 else "Pa m"
            action = float(r["mixed_tangent"])
            check(f"Mixed shear action {describe(key)}", action, mechanical[key], units=units)
            err = check(f"Mixed shear centered difference {describe(key)}", [float(r["mixed_fd_1e3"]), float(r["mixed_fd_1e4"])], action, units=units)
            if key[0] == 2:
                max_fd_continuity = max(max_fd_continuity, err)
            else:
                max_fd = max(max_fd, err)
        for r in read(directory, "mixed-phase", rank):
            i = int(r["id"])
            if i in phase_seen:
                raise ValueError(f"Duplicate owned phase row {i}")
            phase_seen.add(i)
            phase_signal = max(phase_signal, abs(float(r["tangent"])))
            err = check(f"Mixed shear centered phase direction row {i}",
                        [float(r["fd_1e3"]), float(r["fd_1e4"])], float(r["tangent"]), units="m²")
            max_phase = max(max_phase, err)
        for r in read(directory, "native", rank):
            x, y, measured = (float(r[k]) for k in ("x", "y", "mixed_rate"))
            expected = weight(y, "growing", profile)*(y-.5)
            check(f"Mixed native shear-rate derivative at ({x:g},{y:g})", measured, expected, units="1/s")
            if .25 < x < .375 and .375 < y < .5:
                max_rate = max(max_rate, abs(measured))
    if len(phase_seen) != 9*N*N or phase_signal < 1e-10 or max_rate < .001:
        raise ValueError("Missing phase rows or nonzero slip-rate derivative on the section-split cell")
    print(f"  Mixed shear in [1/4,3/8]x[3/8,1/2]: max |delta rate| {max_rate:.9g} 1/s; "
          f"max centered defects {max_fd:.3g} Pa m, {max_fd_continuity:.3g} m²/s, {max_phase:.3g} m².")


def verify(work: Path, ranks, ridge_speed=1e-30, inspect=False):
    for profile in ("uniform", "ridge"):
        reference_by_route = {}
        for nr in ranks:
            measured = {}
            for route, order in (("mature",8), ("growing",6)):
                directory = work/f"{profile}-{route}-{nr}"
                data, samples, dg = measurements(directory, nr, profile, route, ridge_speed)
                ref = reference(route, profile, order, ridge_speed)
                # Old archived row exports predate the mixed shear probe. Fresh
                # runs always require its observations on every rank.
                if route == "growing" and (not inspect or (directory/"mixed-phase-0.csv").exists()):
                    mixed_shear_check(directory, nr, profile, ref)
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
                      f"continuity Jd {error[~vel,2].max():.3g}, accepted DG {dg:.3g} Pa, "
                      f"native endpoint {endpoint:.3g} Pa, cut area {cut:.12g} m², power {power:.12g} W/m, "
                      f"quadrature effect {quad:.5g} Pa m, Q24–32 {convergence:.3g}", flush=True)
                measured[route] = data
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
            # First remove each numerical quadrature error, then compare
            # continuum weights. No difference between transfer models is
            # absorbed into either row tolerance.
            diff = measured["mature"]-measured["growing"]
            check("Common bulk and fixed-rate tangent", diff[:,[0,2]], 0.)
            cm, cg = (reference(r,profile,32)[:,1] for r in ("mature","growing"))
            qm = reference("mature",profile,8)[:,1]-cm
            qg = reference("growing",profile,6)[:,1]-cg
            check("Transfer and quadrature account for every formed row", diff[:,1], cm-cg+qm-qg)
            if profile=="ridge" and np.max(abs(cm-cg)) < 1e-4:
                raise ValueError("Graded transfer did not distinguish the two densities")
            if profile == "ridge":
                station = KEYS.index((0, 3, 7))  # x-momentum at (3/16, 7/16) m
                check("Preserved finite-slip ridge row", diff[station,1], 0.00567625787210, units="Pa m")
                print(f"  ridge row at {describe(KEYS[station])}: {diff[station,1]:+.12g} Pa m")
            j = np.argmax(abs(diff[:,1]))
            print(f"  {profile} cross-route, max formed difference at {describe(KEYS[j])}: "
                  f"observed {diff[j,1]:+.9g}, continuum transfer {cm[j]-cg[j]:+.9g}, "
                  f"mature quadrature {qm[j]:+.9g}, growing quadrature {qg[j]:+.9g} Pa m")
