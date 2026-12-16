"""Independent fitted Q2/Q1 assembly and locked elastic response.

Use micrometres, MPa and seconds. Geometry and the zero-wall pressure
datum agree with Stage 15B. The unknown order is interleaved Q2 then Q1.
"""
import csv
from pathlib import Path
import resource
import sys
import time

import numpy as np
from numpy.polynomial.legendre import legval, leggauss
from scipy.sparse import coo_matrix, csr_matrix, diags
from scipy.sparse.linalg import splu

here = Path(__file__).resolve().parent
previous = here.parent/"stationary-cut-weakening"
sys.path.insert(0, str(previous))
import fitted

D = .5/512
k = 1.e12/(80.e9/3)  # microstrain per MPa
w = .125
magnitude = 2*(80.e9/3)*60000/(85.e6)**2
F0 = .19746991669237887
c = k*w*F0
beta4 = 24600*.9
tangent = np.array([np.sqrt(.75), .5])
normal = np.array([-.5, np.sqrt(.75)])
scales = np.array([.08, .16, .32])
moderate = np.array([.08, .10, .12])
orders = {"flat": 4, "taper": 6, "control": 8}
central = np.arange(-20, 21)*.005


def peak(x):
    return np.max(np.abs(x))


def table(path, rows):
    with path.open("w") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def memory():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024


def fraction(profile, xi):
    if profile == "flat":
        value = F0*np.ones_like(xi)
    elif profile == "taper":
        value = F0*15/8*(1-xi**2)**2
    elif profile == "control":
        value = F0*legval(xi, [1, 0, 0, 0, -18/13, 0, 0, 0, 5/13])
    elif profile == "phase":
        phi = .25*(1-xi**2)**2
        excess = magnitude*phi*(1+phi)
        value = excess/(excess+(1-phi)**2)
    else:
        raise ValueError(profile)
    return np.where(abs(xi) <= 1, value, 0.)


def gauss(order):
    x, weights = leggauss(order)
    return (x+1)/2, weights/2


def shape(x):
    """Quadratic interval shapes and derivatives in the unit coordinate."""
    return (np.stack(((1-x)*(1-2*x), 4*x*(1-x), x*(2*x-1)), axis=-1),
            np.stack((4*x-3, 4-8*x, 4*x-1), axis=-1))


def corners_and_dofs(n):
    grid = fitted.vertices(n)
    y, x = np.indices((n, n)).reshape(2, -1)
    corners = grid[y[:, None]+[0, 0, 1, 1], x[:, None]+[0, 1, 0, 1]]
    nv = 2*(2*n+1)**2
    base = 2*(x+y*(2*n+1))
    nodes = base[:, None]+[i+j*(2*n+1) for j in range(3) for i in range(3)]
    pressure = nv+x+y*(n+1)
    ids = np.c_[2*nodes, 2*nodes+1, pressure[:, None]+[0, 1, n+1, n+2]]
    free = np.ones(nv+(n+1)**2, bool)
    v = free[:nv].reshape(2*n+1, 2*n+1, 2)
    v[[0, -1]] = False
    v[:, [0, -1]] = False
    free[nv] = False
    assert free.sum() == 2*(2*n-1)**2+(n+1)**2-1
    return corners, ids, free


class Square:
    """Bilinear maps, direct physical derivatives and explicit viscous blocks."""
    def __init__(self, n, order=8, lengths=scales):
        self.n = n
        self.order = order
        corners, ids, self.free = corners_and_dofs(n)
        self.ids = ids[:, :18]
        self.nv = 2*(2*n-1)**2
        self.rows = int(self.free.sum())
        length = len(self.free)
        self.minimum = np.inf
        origin = corners[:, 0]
        east = corners[:, 1]-origin
        north = corners[:, 2]-origin
        cross = corners[:, 3]-origin-east-north

        def jacobian(x, y):
            dx, dy = east+y*cross, north+x*cross
            return dx[:, 0]*dy[:, 1]-dx[:, 1]*dy[:, 0], dx, dy

        for x in (0., 1.):
            for y in (0., 1.):
                self.minimum = min(self.minimum, n*n*jacobian(x, y)[0].min())
        assert self.minimum > 0
        self.load = np.zeros((length, len(lengths)))
        cell = np.zeros((n*n, 22, 22))
        volume = 0.
        points, weights = gauss(order)
        values, slopes = shape(points)
        for j, y in enumerate(points):
            for i, x in enumerate(points):
                det, dx, dy = jacobian(x, y)
                area = weights[i]*weights[j]*det
                volume += area.sum()
                a = np.kron(values[j], slopes[i])
                b = np.kron(slopes[j], values[i])
                gx = (dy[:, 1, None]*a-dx[:, 1, None]*b)/det[:, None]
                gy = (dx[:, 0, None]*b-dy[:, 0, None]*a)/det[:, None]
                # 2 eps:eps - 2/3 div div in plane strain.
                xy = gx[:, :, None]*gy[:, None, :]
                xx = gx[:, :, None]*gx[:, None, :]
                yy = gy[:, :, None]*gy[:, None, :]
                cell[:, :9, :9] += area[:, None, None]*(4*xx/3+yy)
                cell[:, 9:18, 9:18] += area[:, None, None]*(xx+4*yy/3)
                cell[:, :9, 9:18] += area[:, None, None]*(xy.transpose(0, 2, 1)-2*xy/3)
                pressure = np.array([(1-x)*(1-y), x*(1-y), (1-x)*y, x*y])
                cell[:, 18:, :18] -= pressure[None, :, None]*(area[:, None]*np.c_[gx, gy])[:, None, :]
                location = origin+x*east+y*north+x*y*cross
                s, r = location@tangent, location@normal
                factors = (k*area*r)[:, None]*np.exp(-.5*((s[:, None]/.24)**2+(r[:, None]/lengths)**2))
                vector = np.kron(tangent, np.kron(values[j], values[i]))
                for axis in range(len(lengths)):
                    self.load[:, axis] += np.bincount(self.ids.ravel(), (factors[:, axis, None]*vector).ravel(),
                                                       minlength=length)
        assert abs(volume-1) < 2.e-12
        cell[:, 9:18, :9] = cell[:, :9, 9:18].transpose(0, 2, 1)
        cell[:, :18, 18:] = cell[:, 18:, :18].transpose(0, 2, 1)
        A = coo_matrix((cell.ravel(), (ids.repeat(22, axis=1).ravel(), np.tile(ids, (1, 22)).ravel())),
                       shape=(length, length)).tocsc()
        self.A = A[self.free][:, self.free]
        self.A.eliminate_zeros()
        self.load = self.load[self.free]

    def intact(self):
        self.base = splu(self.A).solve(self.load)


def panels(n, order):
    x, weights = gauss(order)
    s = (np.arange(3*n//4)[:, None]+x).ravel()/n-.375
    return s, np.tile(weights/n, 3*n//4)


def evaluate(n, s, side=1):
    """Map the three polynomial shear samples of each column to any labels."""
    x = n*(s+.375)
    col = np.floor(x+side*1.e-10).astype(int).clip(0, 3*n//4-1)
    local = x-col
    nodes, _ = gauss(3)
    basis = shape(local)[0]@np.linalg.inv(shape(nodes)[0])
    return csr_matrix((basis.ravel(), (3*col[:, None]+np.arange(3)).ravel(), np.arange(0, 3*len(s)+1, 3)),
                      shape=(len(s), 9*n//4))


class Band:
    """Full normal stencil and matrix at independent along-band labels."""
    def __init__(self, mesh, profile, radial, panel=3):
        n = mesh.n
        self.profile = profile
        self.radial = radial
        self.s, self.ds = panels(n, panel)
        x, weights = gauss(radial)
        width = n//8
        self.r = (np.arange(width)[:, None]+x).ravel()/n-w/2
        self.dr = np.tile(weights/n, width)
        self.F = fraction(profile, 2*self.r/w)
        assert min(self.F) > 0 and max(self.F) < 1
        self.weight = self.dr*self.F
        self.c = k*self.weight.sum()
        self.bound = k*sum(self.weight/(1-self.F))
        assert abs(self.c-c) < 2.e-14 and .7*self.bound < 1
        # Along s, Q2 gamma is quadratic. Derivatives are exact in the rotated affine core.
        xs, _ = gauss(panel)
        X, dX = shape(xs)
        Y, dY = shape(x)
        ds = n*np.einsum("ij,kl->iklj", dX, Y).reshape(panel, radial, 9)
        dr = n*np.einsum("ij,kl->iklj", X, dY).reshape(panel, radial, 9)
        shear = np.concatenate([tangent[i]*dr+normal[i]*ds for i in range(2)], axis=2)
        col = np.repeat(np.arange(n//8, 7*n//8), panel)
        cells = (col[:, None]+n*(7*n//16+np.arange(width))).ravel()
        values = np.tile(np.repeat(shear, width, axis=0), (3*n//4, 1, 1))
        self.grad = csr_matrix((values.ravel(), mesh.ids[cells].repeat(radial, axis=0).ravel(),
                               np.arange(0, values.size+1, 18)), shape=(len(cells)*radial, len(mesh.free)))[:, mesh.free]
        rows = len(self.s)
        lengths = np.tile(self.weight, rows)
        integral = csr_matrix((lengths, np.arange(len(lengths)), np.arange(0, len(lengths)+1, len(self.r))),
                              shape=(rows, len(lengths)))
        self.B = integral@self.grad
        self.P = k*self.B.T@diags(self.ds)
        self.area = np.outer(self.ds, self.dr)
        assert abs(self.area.sum()-.75*w) < 1.e-14
        self.K = mesh.A-self.grad.T@diags((self.area*self.F).ravel())@self.grad
        self.locked = (self.K+self.P@self.B/self.c).tocsc()
        self.locked.eliminate_zeros()


def reduce(mesh, band, folder, setup, label):
    """Eliminate with the locked operator. Never divide by the aged force slope."""
    start = time.monotonic()
    factor = splu(band.locked)
    u = factor.solve(mesh.load)
    # The additional N=128 taper exceeded the reciprocity screen with
    # unrefined sparse LU. Retain the raw actions and solve their signed
    # row defects with the same factors, without symmetrizing the map.
    refine = mesh.n == 128
    if refine:
        print("Factored", mesh.n, band.profile, memory(), "MiB", flush=True)
    raw_load = (band.B@u/band.c).copy()
    if refine:
        u += factor.solve(mesh.load-band.locked@u)
    J = band.B@u/band.c
    normal = (band.grad@mesh.base).reshape(len(J), -1, len(scales))
    intact = np.einsum("ijk,j->ik", normal, band.weight)/band.c
    residual = beta4*peak(band.K@u+band.P@J-mesh.load)
    assert residual < 1.e-8
    # Unweighted Green matrix. Apply ds only after selecting the active panel order.
    response = np.zeros((len(J), len(J)))
    raw = np.zeros_like(response)
    initial_residual = final_residual = 0.
    if label == "moderate":
        # Load variation leaves the elastic Green matrix fixed.
        with np.load(folder/f"{mesh.n}-{band.profile}-base.npz") as base:
            assert peak(base["J"][:, 0]-J[:, 0]) < 1.e-12
            response = base["response"]
    else:
        for i in range(0, len(J), 24):
            block = slice(i, i+24)
            rhs = (k/band.c)*band.B[block].T.toarray()
            displacements = factor.solve(rhs)
            if refine:
                raw[:, block] = band.B@displacements
                defect = rhs-band.locked@displacements
                initial_residual = max(initial_residual, peak(defect))
                displacements += factor.solve(defect)
                final_residual = max(final_residual, peak(rhs-band.locked@displacements))
            response[:, block] = band.B@displacements
            if refine:
                print(i+len(rhs.T), "columns", time.monotonic()-start, flush=True)
    if refine:
        i, j = np.unravel_index(np.argmax(abs(raw-raw.T)), raw.shape)
        item = dict(profile=band.profile, row=i, column=j, s_m=band.s[i], other_m=band.s[j],
                    raw=peak(raw-raw.T), refined=peak(response-response.T), max_change=peak(response-raw),
                    initial_residual=initial_residual, final_residual=final_residual,
                    drive_change_MPa=beta4*peak(J-raw_load))
        print(item, flush=True)
        table(folder/f"refinement-{band.profile}.csv", [item])
    assert peak(response-response.T) < 1.e-10
    weighted = np.sqrt(band.ds)
    eigen = np.linalg.eigvalsh(weighted[:, None]*response*weighted)
    assert eigen.min() > -1.e-11
    maximum = band.c/(1-eigen.max())
    assert maximum <= band.bound+1.e-12
    sample = evaluate(mesh.n, central)
    mean = (sample@J).mean(axis=0)*beta4
    if band.profile == "flat" and mesh.n in (32, 48, 64, 96):
        with (previous/"data/fitted_cost.csv").open() as old:
            ref = next(float(r["mean_MPa"]) for r in csv.DictReader(old)
                       if int(r["n"]) == mesh.n and r["order"] == "8")
        assert abs(mean[0]-ref) < 1.e-7
    key = f"{mesh.n}-{band.profile}-{label}"
    np.savez(folder/(key+".npz"), J=J, response=response, intact=intact, shear=normal,
             r=band.r, dr=band.dr, weight=band.weight, means=mean)
    cost = dict(n=mesh.n, profile=band.profile, label=label, bulk=mesh.order, radial=band.radial,
                rows=mesh.rows, det_min=mesh.minimum, locked_residual_um=residual, c=band.c,
                demand=.7*band.bound, upper=band.bound, spectral_max=maximum, locked_MPa=mean[0],
                intact_MPa=(sample@intact[:, 0]).mean()*beta4, shared_s=setup,
                reduction_s=time.monotonic()-start, MiB=memory())
    table(folder/(key+".csv"), [cost])
    print(cost, flush=True)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    folder.mkdir(exist_ok=True)
    n = int(sys.argv[2])
    label = sys.argv[3] if len(sys.argv) > 3 else "base"
    start = time.monotonic()
    mesh = Square(n, 10 if label == "bulk" else 8, moderate if label == "moderate" else scales)
    mesh.intact()
    shared = time.monotonic()-start
    for profile, order in orders.items():
        if len(sys.argv) > 4 and profile not in sys.argv[4:]:
            continue
        band = Band(mesh, profile, order+2 if label == "normal" else order)
        reduce(mesh, band, folder, shared, label)
        del band
