"""Keep independent station rows to avoid dense cross-strip fill during LU."""
import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import splu

from hold import System, G
from slab import magnitude


class Bordered(System):
    def correction(self, rm, rd, data, free):
        o = self.o
        self.corrections += 1
        phi, F, tau, Hp, denominator = data
        # Restrict integration of the variable blocks to cells with mobility
        # or free phase tests. The entire slab remains in mixed equilibrium.
        cells = ((F > 0).reshape(o.ny, 4, o.nx, 8).any(axis=(1, 3)) |
                 free.reshape(o.ny, o.nx, 9).any(axis=2))
        use = np.broadcast_to(cells[:, None, :, None], (o.ny, 4, o.nx, 8)).ravel()
        active = np.repeat(cells.any(axis=0), 8)
        B, P = o.B[use], o.N[use][:, free]
        phi, F, tau, Hp = (np.asarray(v[use], float) for v in (phi, F, tau, Hp))
        cross = Hp*(1-F)*tau/G
        Hpp = float(magnitude)*6*(1+phi)/(1-phi)**4
        drive = (Hpp-2*Hp**2*(1-F))*(tau/G)**2/2
        w = o.w[use]
        flux = B.multiply((w*F)[:, None])
        coupling = P.multiply((w*cross)[:, None])
        bulk = o.K-B.T@flux
        off = -B.T@coupling
        phase = o.L[free][:, free]/G-P.T@P.multiply((w*drive)[:, None])
        fixed = sp.bmat([[bulk, off], [off.T, phase]], format="csc")
        # Removing the auxiliary variables gives Q.T diag(2/(ds*den)) Q
        # exactly as in the 18B Newton correction. No new physical history.
        integral = self.interpolation[use][:, active].T
        Q = integral@sp.hstack((flux, coupling), format="csr")
        mass = np.asarray(o.ds[active]*denominator[active], float)/2
        assert min(mass) > 0
        border = Q.multiply((1/np.sqrt(mass))[:, None]).tocsr()
        # Very small capacity can make a border column huge. Eliminate
        # just those terms before diagonal scaling, preserving their rows.
        stiff = np.asarray(abs(border).max(axis=1).toarray()).ravel() > 1.
        if stiff.any():
            fixed += border[stiff].T@border[stiff]
            border = border[~stiff]
        n = border.shape[0]
        matrix = sp.bmat([[fixed, border.T], [border, -sp.eye(n)]], format="csc")
        scale = np.maximum(1., abs(matrix.diagonal()))
        matrix.data /= np.repeat(scale, np.diff(matrix.indptr))
        rhs = -np.r_[rm, rd[free]/G, np.zeros(n)].astype(float)
        lu = splu(matrix, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=.001)
        delta = lu.solve(rhs)
        delta += lu.solve(rhs-matrix@delta)
        delta /= scale
        return delta[:len(rm)], delta[len(rm):fixed.shape[0]]
