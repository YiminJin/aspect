"""Periodic Q2/Q1 plane strain with a separate periodic Q1 line. SI throughout."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, onenormest, splu

G, eta, beta = 10., 10., 1.


@dataclass(frozen=True)
class Mesh:
    nx: int = 16
    nz: int = 8
    line: int = 8
    dt: float = 1/8
    order: int = 4
    width: float = .5
    m: float = 1.
    patch: bool = False

    @property
    def length(self):
        return 2. if self.patch else 8.

    def compliance(self, z):
        if self.patch:
            return self.m*np.where(z < 0., 1., 3.)
        # Keep integrated compliance fixed when changing the support.
        return self.m*(1.5/self.width)*np.maximum(1.-(z/self.width)**2, 0.)**2

    @property
    def integral(self):
        return self.m*(4. if self.patch else 1.6)


def gauss(edges, order):
    """Split before quadrature, including at any nonmatching line vertices."""
    x, w = np.polynomial.legendre.leggauss(order)
    half = .5*np.diff(edges)[:, None]
    return (edges[:-1, None]+half*(1+x)).ravel(), (half*w).ravel()


def basis(points, lower, upper, cells, degree, periodic=False, derivative=False):
    """Uniform 1-D Lagrange elements. Last periodic node aliases the first."""
    dx = (upper-lower)/cells
    i = np.minimum(np.floor((points-lower)/dx).astype(int), cells-1)
    r = (points-lower)/dx-i
    if degree == 1:
        assert not derivative
        values = [1-r, r]
    elif derivative:
        values = [(4*r-3)/dx, (4-8*r)/dx, (4*r-1)/dx]
    else:
        values = [(1-r)*(1-2*r), 4*r*(1-r), r*(2*r-1)]
    size = cells*degree+int(not periodic)
    columns = (i[:, None]*degree+np.arange(degree+1)) % size
    rows = np.repeat(np.arange(len(points)), degree+1)
    return sparse.csr_matrix((np.column_stack(values).ravel(), (rows, columns.ravel())),
                             shape=(len(points), size))


def tensor(z, x):
    return sparse.kron(z, x, format="csr")


def weighted(left, w, right):
    return left.T @ sparse.diags(w.ravel()) @ right


class Strip:
    def __init__(self, mesh):
        self.mesh = mesh
        L = mesh.length
        xcuts = np.union1d(np.linspace(0, L, mesh.nx+1), np.linspace(0, L, mesh.line+1))
        zcuts = np.linspace(-1, 1, mesh.nz+1)
        if not mesh.patch:
            zcuts = np.union1d(zcuts, [-mesh.width, mesh.width])
        self.x, self.dx = gauss(xcuts, mesh.order)
        self.z, self.dz = gauss(zcuts, mesh.order)
        self.area = np.outer(self.dz, self.dx).ravel()
        self.H = mesh.compliance(self.z)
        self.I = self.dz @ self.H
        self.chi = self.H/self.I
        np.testing.assert_allclose(self.I, mesh.integral, rtol=2e-14)
        self.h = mesh.dt/2
        self.B = 1/(1+self.h*G/eta)
        self.k = G*self.B*self.h
        self.line = basis(self.x, 0, L, mesh.line, 1, True)
        self.mass = weighted(self.line, self.dx, self.line).tocsr()
        spectrum = np.linalg.eigvalsh(self.mass.toarray())
        assert spectrum.min() > 0 and np.all(self.line.T @ self.dx > 0)
        self.mass_condition = spectrum.max()/spectrum.min()

        x = basis(self.x, 0, L, mesh.nx, 2, True)
        z = basis(self.z, -1, 1, mesh.nz, 2)
        self.value = tensor(z, x)
        self.X = tensor(z, basis(self.x, 0, L, mesh.nx, 2, True, derivative=True))
        self.Z = tensor(basis(self.z, -1, 1, mesh.nz, 2, derivative=True), x)
        self.pressure = tensor(basis(self.z, -1, 1, mesh.nz, 1),
                               basis(self.x, 0, L, mesh.nx, 1, True))
        self.N = tensor(np.ones((len(self.z), 1)), self.line)
        self.shear = sparse.hstack([self.Z, self.X], format="csr")
        self.div = sparse.hstack([self.X, self.Z], format="csr")
        self.nu = self.value.shape[1]    # nodes per Cartesian velocity component
        self.np = self.pressure.shape[1]
        self.size = 2*self.nu+self.np+mesh.line
        self.top = self.nu-2*mesh.nx+np.arange(2*mesh.nx)
        self.bottom = np.arange(2*mesh.nx)
        walls = np.r_[self.bottom, self.top]
        # Zero normal velocity at both walls, prescribed tangential data,
        # lower left pressure coefficient pinned to zero.
        self.fixed = np.r_[walls, self.nu+walls, 2*self.nu]
        self.free = np.setdiff1d(np.arange(self.size), self.fixed)

    def loading(self, case):
        """Unit-amplitude inhomogeneous Dirichlet data and weak external load."""
        wall = np.zeros(self.size)
        force = np.zeros(self.size)
        x = np.arange(2*self.mesh.nx)*self.mesh.length/(2*self.mesh.nx)
        if case != "zero":
            wall[self.top] = .30*(1+.5*np.cos(2*np.pi*x/8) if case == "wave" else 1.)
        if case == "jump":
            face = tensor(basis(np.array([0.]), -1, 1, self.mesh.nz, 2),
                          basis(self.x, 0, self.mesh.length, self.mesh.nx, 2, True))
            force[:self.nu] = face.T @ (-.04*self.dx)
        if case == "spot":
            force[:self.nu] = self.value.T @ (self.area*body_force(self.x, self.z).ravel())
        return wall, force


def body_force(x, z):
    return .1*np.exp(-(np.sin(np.pi*(x-4)/8)/.20)**2-((z[:, None]-.20)/.25)**2)


@dataclass
class History:
    stress: np.ndarray   # xx, zz, out of plane, xz
    a: np.ndarray        # local recoverable engineering strain
    U: np.ndarray        # line coefficients in R only


def initial(strip, case, law, nx=None, z=None):
    z = strip.z if z is None else z
    shape = (len(z), len(strip.x) if nx is None else nx)
    parent = History(np.zeros((4, *shape)), np.zeros(shape), np.zeros(strip.mesh.line))
    if strip.mesh.patch and case != "zero":
        parent.stress[3] = .30
        if law in ("L", "R"):
            parent.a[:] = np.where(z[:, None] < 0, .005, .015)
            if case == "perturbed":
                assert law == "L"
                parent.a += np.where(z[:, None] < 0, .001, -.001)
            if law == "R":
                parent.U[:] = .02
    return parent


@dataclass
class Stage:
    V: np.ndarray
    speed: np.ndarray
    gradient: np.ndarray
    q: np.ndarray
    stress: np.ndarray
    a: np.ndarray
    end: History


def response(strip, law, old, gradient, V, line, H):
    """Physical midpoint and reflected endpoint at fixed points, without projection."""
    h, B, k = strip.h, strip.B, strip.k
    ux, wz, uz, wx = gradient
    third = (ux+wz)/3
    strain = np.array([ux-third, wz-third, -third, (uz+wx)/2])
    stress = B*old.stress+2*k*strain
    speed = line @ V
    H = H[:, None]
    chi = H/strip.I
    U = old.U
    if law == "L":
        q = (H*(stress[3]-beta*speed)/k-old.a/h)/(1+H)
        a = B*(old.a+h*q)
    elif law in ("R", "R0"):
        q = chi*speed
        if law == "R":
            mid = B*(U+h*V)
            a = chi*(line @ mid)
            U = 2*mid-U
        else:
            a = np.zeros_like(q)
    else:
        raise ValueError(law)
    stress[3] -= k*q
    end = History(2*stress-old.stress, 2*a-old.a, U)
    return Stage(V, speed, gradient, q, stress, a, end)


class System:
    """Eliminate the point rates only. Keep u, pressure and signed line V coupled."""
    def __init__(self, strip, law):
        self.s = s = strip
        self.law = law
        self.local = law in ("L", "L0")
        A, k, S, N = s.area, s.k, s.shear, s.N
        H = s.H
        fraction = H/(1+H) if law == "L" else (H > 0).astype(float)
        self.F = fraction[:, None]
        repeat = lambda profile: np.repeat(profile, len(s.x))

        # Normal strain terms in plane strain. Subtraction of div(u) div(v)/3
        # retains the third diagonal component even on weakly solenoidal fields.
        normal = sparse.block_diag([weighted(s.X, A, s.X), weighted(s.Z, A, s.Z)])
        normal -= weighted(s.div, A/3, s.div)
        constraint = -weighted(s.pressure, A, s.div)
        if self.local:
            mobile = A*repeat(fraction)
            shear = weighted(S, k*(A-mobile), S)
            cross = beta*weighted(S, mobile, N)
            # Multiply the line equation by -beta for a symmetric block.
            line = -beta*(s.mass+beta/k*weighted(N, mobile, N))
        else:
            chi = repeat(s.chi)
            shear = weighted(S, k*A, S)
            cross = -k*weighted(S, A*chi, N)
            line = (beta+(k/s.I if law == "R" else 0))*s.mass+k*weighted(N, A*chi**2, N)

        self.matrix = sparse.bmat([[2*k*normal+shear, constraint.T, cross],
                                   [constraint, None, None],
                                   [cross.T, None, line]], format="csr")
        self.reduced = self.matrix[s.free, :][:, s.free].tocsc()

    def factor(self):
        # L0 is only ever inspected as a matrix, including its left nullspace.
        assert self.law != "L0"
        start = perf_counter()
        self.lu = splu(self.reduced, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=.02)
        inverse = LinearOperator(self.reduced.shape, matvec=self.lu.solve,
                                 rmatvec=lambda x: self.lu.solve(x, trans="T"), dtype=float)
        self.condition = sparse.linalg.norm(self.reduced, 1)*onenormest(inverse, t=1)
        self.factor_seconds = perf_counter()-start

    def rhs(self, old, force):
        s = self.s
        A = s.area
        rhs = force.copy()
        xx, zz, _, t = s.B*old.stress
        if self.local:
            free = self.F*t/s.k-(1-self.F)*old.a/s.h
            rhs[-s.mesh.line:] = -beta*(s.N.T @ (A*free.ravel()))
            t = t-s.k*free
        else:
            rhs[-s.mesh.line:] = s.N.T @ (A*(s.chi[:, None]*t).ravel())
            if self.law == "R":
                rhs[-s.mesh.line:] -= G*s.B/s.I*(s.mass @ old.U)
        rhs[:s.nu] -= s.X.T @ (A*xx.ravel())
        rhs[s.nu:2*s.nu] -= s.Z.T @ (A*zz.ravel())
        rhs[:2*s.nu] -= s.shear.T @ (A*t.ravel())
        return rhs

    def solve(self, old, wall, force):
        s = self.s
        rhs = self.rhs(old, force)
        solution = wall.copy()
        solution[s.free] = self.lu.solve((rhs-self.matrix @ wall)[s.free])
        residual = self.matrix @ solution-rhs
        u, w = solution[:2*s.nu].reshape(2, s.nu)
        gradient = np.array([s.X @ u, s.Z @ w, s.Z @ u, s.X @ w]).reshape(4, *old.a.shape)
        stage = response(s, self.law, old, gradient, solution[-s.mesh.line:], s.line, s.H)
        return solution, stage, residual
