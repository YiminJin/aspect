"""Fixed-phase mixed Hessian, relaxed energy and exact Newton corrections in B."""
from dataclasses import replace
from time import process_time

import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve, eigvalsh
from scipy.sparse.linalg import splu

from hold_fe import G, peak, recover
from stages import Coupled, magnitude
from check_entry import checks


def positive(matrix):
    """Check SPD via a symmetric ordering and unpivoted LDL^T in the displacement space."""
    assert peak((matrix-matrix.T).data) < 2.e-13
    factor = splu(matrix.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0,
                  options={"SymmetricMode": True, "Equil": False})
    assert np.array_equal(factor.perm_c, factor.perm_r)
    diagonal = factor.U.diagonal()
    assert min(diagonal) > 0
    assert peak((factor.U-sparse.diags(diagonal)@factor.L.T).data) < 2.e-12
    return min(diagonal)


def equilibrium(o, s, fields):
    """Uncondensed Cartesian momentum, all divergence rows and wall work conjugate."""
    ax, ay = o.ax, o.ay
    u = s.u[:o.nu]
    pressure = o.pressure_nodes(s.u)
    x = o.w*fields["A"]*o.metric.cos2
    y = o.w*fields["A"]*o.metric.sin2
    load = np.r_[ay.T@x-ax.T@y, ax.T@x+ay.T@y]
    record = dict(momentum=peak(o.K0@u+o.C.T@(pressure/G)-load),
                  divergence=peak(o.C@u), gauge=abs(o.mean@pressure),
                  wall_probe=abs(fields["resultant"]-fields["reaction"])*1.e6/G)
    checks(record)
    assert s.shear == 82.e6 and record["wall_probe"] < 1.e-9
    return record


def direct_energy(o, s, fields):
    """Intact Q2 strain quadrature plus elastic correction and G A²/(2H), J/m."""
    u, v = np.split(s.u[:o.nu], 2)
    xy = o.shear@s.u[:o.nu]+s.shear/G
    strain = 2*((o.exx@u)**2+(o.eyy@v)**2)+xy**2-2*(o.div@s.u[:o.nu])**2/3
    A, H = fields["A"], fields["H"]
    zone = H > 0
    bulk = G/2*(o.mixed_weights@strain+o.w@(A*(A-2*fields["Z"])))
    spring = G/2*(o.w[zone]@(A[zone]**2/H[zone]))
    assert abs(bulk-fields["bulk"])+abs(spring-fields["spring"]) < 1.e-9
    return bulk+spring


class FixedSystem:
    """Eliminate shear at fixed d. Use the same mixed inverse for the static test and B."""
    def __init__(self, o, n):
        self.o = o
        self.d = n.d
        self.live = n.theta > 0
        phi = o.N@n.d
        H = magnitude*phi*(1+phi)/(1-phi)**2
        F = H/(1+H)
        active = F > 0
        self.GC = o.integral(F*o.R)[self.live]
        assert min(self.GC) > 0
        B = o.B[active]
        wf = np.asarray((o.w*F)[active], float)
        self.matrix = (o.K-B.T@B.multiply(wf[:, None])).tocsc()
        self.lu = splu(self.matrix, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=.001)
        # Q = sqrt(ds/(GC)) I(F B), using the line weights, including 1/J.
        line = sparse.csr_matrix((np.asarray((o.rays.line*F)[active], float),
                                  (o.station[active], np.arange(active.sum()))),
                                 shape=(o.ns, active.sum()))[self.live]
        scale = np.sqrt(o.ds[self.live]/self.GC).astype(float)
        self.Q = sparse.diags(scale)@(line@B)
        # Keep only the small compliance matrix, never a dense inverse of the FE block.
        block = np.empty((len(scale), len(scale)))
        for j in range(0, len(scale), 12):
            rhs = self.Q[j:j+12].T.toarray()
            block[:, j:j+12] = self.Q@self.lu.solve(rhs)
        self.asymmetry = peak(block-block.T)
        assert self.asymmetry < 1.e-12
        self.compliance = (block+block.T)/2

    def relaxed(self, n):
        o = self.o
        y = recover(o, n)
        before = direct_energy(o, n, y)
        equilibrium(o, n, y)
        pivot = positive(self.matrix[:o.nu, :o.nu])
        pressure_pivot = positive(o.C[1:]@o.C[1:].T)
        eig = eigvalsh(self.compliance)+1
        assert eig[0] >= 1-1.e-12
        # Solve the inhomogeneous wall problem from zero correction, independent of n.u or n.f.
        shear = n.shear/G*o.metric.cos2
        v = np.zeros_like(n.u)
        for _ in range(2):
            A = y["F"]*(shear+o.B@v)
            residual = o.B.T@(o.w*A)-o.K@v
            v += self.lu.solve(residual.astype(float))
        relaxed = replace(n, u=v, f=np.zeros_like(n.f))
        z = recover(o, relaxed)
        assert peak(o.K@v-o.B.T@(o.w*z["A"])) < 2.e-18
        U = o.integral(z["A"])
        assert not U[~self.live].any()
        available = before-direct_energy(o, relaxed, z)
        work = .5*o.ds@(n.f*(U-n.slip))
        # Independent section Schur action for the actual signed stop tractions.
        scale = np.sqrt(o.ds[self.live]/self.GC)
        driven = n.f[self.live]*np.sqrt(o.ds[self.live]*self.GC)/G
        change = scale*(U-n.slip)[self.live]
        schur = peak(change-driven-self.compliance@driven)
        assert schur < 1.e-14 and available > 0 and abs(available-work) < 1.e-9
        # Wrong sign or omitting ds in the work formula must be detectable.
        unweighted = .5*n.f@(U-n.slip)
        assert abs(available-unweighted) > 1 and abs(available+work) > 1
        return dict(initial=before, relaxed=before-available, available=available, half_work=work,
                    mismatch=available-work, no_ds=unweighted, max_delta_U=peak(U-n.slip),
                    min_C=min(self.GC)/G, max_C=max(self.GC)/G, min_pivot=pivot,
                    pressure_pivot=pressure_pivot, symmetry=self.asymmetry, schur=schur,
                    min_normalized_stiffness=1/eig[-1], max_normalized_stiffness=1/eig[0],
                    resultant=z["resultant"], **equilibrium(o, relaxed, z))


class Frozen(Coupled):
    """Constrain every DG coefficient. Keep the signed return, state update and Newton stop."""
    def __init__(self, fixed):
        super().__init__(fixed.o)
        self.fixed = fixed
        self.max_linear = 0.

    def restrict(self, live):
        assert np.array_equal(live, self.fixed.live)
        super().restrict(live)
        self.allowed = np.zeros_like(self.allowed)

    def correction(self, rm, rd, data, free):
        # A + Q^T diag(GC/length) Q. The pressure block stays in A.
        assert not free.any()
        fixed = self.fixed
        start = process_time()
        self.corrections += 1
        rhs = -rm.astype(float)
        v = fixed.lu.solve(rhs)
        inv = np.asarray(data[4][fixed.live]/fixed.GC, float)
        assert inv.min() >= 1.-1.e-13
        reduced = fixed.compliance+np.diag(inv)
        lu = cho_factor(reduced)
        self.factor += process_time()-start
        start = process_time()
        lam = cho_solve(lu, fixed.Q@v)
        du = fixed.lu.solve(rhs-fixed.Q.T@lam)
        linear = fixed.matrix@du+fixed.Q.T@((fixed.Q@du)/inv)-rhs
        ratio = np.linalg.norm(linear)/np.linalg.norm(rhs)
        self.max_linear = max(self.max_linear, ratio)
        self.backsolve += process_time()-start
        assert ratio < 8.e-13, ratio
        return du, np.empty(0)

    def trial(self, parent, end, pending):
        # At the fork the ramp predictor would increase d. Start with n instead.
        self.incoming_stage = None
        assert not len(pending) and np.array_equal(parent.d, self.fixed.d)
        trial = super().trial(parent, end, pending)
        assert all(np.array_equal(s.d, self.fixed.d) for s in trial[:2])
        return trial
