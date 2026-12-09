"""Check physical Bernstein surface residuals, stage tangents and endpoint energies.

Independently integrate each physical interface piece once, finding neighbors by
rectangle intersection. Pair physical polynomial traces on both sides, with
the normal from left to right or bottom to top. Rows have units of m².
The endpoint energy includes Kf=Gc/(c0 ell) and has units of J/m.
"""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix


@dataclass
class Cell:
    name: str
    lo: np.ndarray
    hi: np.ndarray
    dofs: np.ndarray
    owner: int

    @property
    def size(self):
        return self.hi - self.lo

    def shape(self, points):
        """Physical tensor Bernstein Q2 values and x/y derivatives, x fastest."""
        x, y = ((points-self.lo)/self.size).T
        def basis(t):
            return (np.array([(1-t)**2, 2*t*(1-t), t**2]).T,
                    np.array([2*(t-1), 2-4*t, 2*t]).T)
        bx, dx = basis(x)
        by, dy = basis(y)
        def tensor(v, u):
            return (v[:, :, None]*u[:, None, :]).reshape(-1, 9)
        val = tensor(by, bx)
        grad = [tensor(by, dx)/self.size[0], tensor(dy, bx)/self.size[1]]
        return val, grad


# Coefficients of the independently integrated alpha(d)=a*d+b*d*d.
LAWS = {"AT1": (1., 0., 8/3), "CZM": (2., -1., np.pi), "AT2": (0., 1., 2.)}


def read_rows(path, step, ranks):
    cells, mass, entries = [], {}, {}
    rows = {law: {} for law in LAWS}
    energy = {law: np.zeros(4) for law in LAWS}
    scale = None
    for rank in range(ranks):
        shard = path/f"fracture-rows-{step:04d}-r{rank}.txt"
        owned, rank_mass, rank_energies = set(), {}, {}
        rank_rows = {law: {} for law in LAWS}
        rank_entries = {}
        settings = None
        for line in shard.read_text().splitlines():
            kind, *words = line.split()
            if kind == "scale":
                assert settings is None
                settings = tuple(map(float, words))
            elif kind == "cell":
                coords = np.array(words[1:5], float)
                dofs = np.array(words[5:], int)
                assert len(dofs) == 9 and not owned.intersection(dofs)
                owned.update(dofs)
                cells.append(Cell(words[0], coords[:2], coords[2:], dofs, rank))
            elif kind == "mass":
                i, val = words
                assert int(i) not in rank_mass
                rank_mass[int(i)] = float(val)
            elif kind == "stiffness":
                i, j, val = words
                key = int(i), int(j)
                assert key not in rank_entries
                rank_entries[key] = float(val)
            elif kind == "row":
                law, i, *values = words
                assert int(i) not in rank_rows[law] and len(values) == 6
                rank_rows[law][int(i)] = np.array(values, float)
            elif kind == "energy":
                law, *values = words
                assert law not in rank_energies and len(values) == 4
                rank_energies[law] = np.array(values, float)
            else:
                raise ValueError(line)
        assert settings is not None and scale in (None, settings)
        scale = settings
        assert owned and rank_mass.keys() == owned and not owned.intersection(mass)
        assert {i for i, _ in rank_entries} == owned
        mass.update(rank_mass)
        entries.update(rank_entries)
        for law in LAWS:
            assert rank_rows[law].keys() == owned and np.isfinite(rank_energies[law]).all()
            rows[law].update(rank_rows[law])
            energy[law] += rank_energies[law]
    n = 9*len(cells)
    assert sorted(mass) == list(range(n))
    ordered = lambda records: np.array([records[i] for i in range(n)])
    rows = {law: ordered(records) for law, records in rows.items()}
    assert all(np.isfinite(r).all() for r in rows.values())
    i, j = np.array(list(entries)).T
    hessian = coo_matrix((list(entries.values()), (i, j)), shape=(n, n)).tocsr()
    assert np.all(np.isfinite(hessian.data)) and np.all(np.isfinite(ordered(mass)))
    return scale, cells, ordered(mass), hessian, rows, energy


def surface_quadrature(cells, ell, penalty):
    """Geometric cell quadrature and SIPG matrix with natural exterior flux."""
    k = 2*ell**2
    t, w = np.polynomial.legendre.leggauss(7)
    t, w = (t+1)/2, w/2
    grid = np.array(np.meshgrid(t, t)).reshape(2, -1).T
    weights = np.outer(w, w).ravel()
    n = 9*len(cells)
    local_quadrature = []
    I, J, V = [], [], []
    def block(rows, cols, a):
        I.extend(np.repeat(rows, len(cols)))
        J.extend(np.tile(cols, len(rows)))
        V.extend(a.ravel())

    for c in cells:
        area = np.prod(c.size)
        v, grad = c.shape(c.lo+grid*c.size)
        local_quadrature.append((c.dofs, v, area*weights))
        block(c.dofs, c.dofs, k*area*sum(g.T@(weights[:, None]*g) for g in grad))
    hanging = []
    remote = 0
    for left in cells:
        for right in cells:
            for d in range(2):
                e = 1-d
                if abs(left.hi[d]-right.lo[d]) > 1e-13:
                    continue
                lo, hi = max(left.lo[e], right.lo[e]), min(left.hi[e], right.hi[e])
                if hi-lo <= 1.e-13:
                    continue
                pts = np.empty((len(w), 2))
                pts[:, d], pts[:, e] = left.hi[d], lo+(hi-lo)*t
                lv, lg = left.shape(pts)
                rv, rg = right.shape(pts)
                jump = np.column_stack((lv, -rv))
                flux = .5*k*np.column_stack((lg[d], rg[d]))
                measure = (hi-lo)*w[:, None]
                sigma = 9*penalty*k/min(left.size[d], right.size[d])
                a = jump.T@(measure*(sigma*jump-flux)) - flux.T@(measure*jump)
                indices = np.r_[left.dofs, right.dofs]
                block(indices, indices, a)
                if not np.allclose(left.size, right.size, rtol=0., atol=1e-13):
                    remote += int(left.owner != right.owner)
                    hanging.append((indices,a))
    stiffness = coo_matrix((V, (I, J)), shape=(n, n)).tocsr()
    return local_quadrature, stiffness, hanging, remote


def endpoint_energies_and_midpoint_row(incoming, endpoint, law, kf, volume, stiffness):
    a, b, _ = LAWS[law]
    stage = .5*(incoming+endpoint)
    row = stiffness@stage
    energies = .5*kf*np.array([z@(stiffness@z) for z in (incoming, endpoint)])
    for indices, basis, dw in volume:
        row[indices] += (dw*(a+2*b*(basis@stage[indices])))@basis
        for index, z in enumerate((incoming, endpoint)):
            phase = basis@z[indices]
            energies[index] += kf*(dw@(a*phase+b*phase**2))
    return energies[0], energies[1], row


def surface_step(cells, incoming, endpoint, law, ell, penalty, kf):
    """Return both endpoint energies (J/m) and the normalized midpoint row (m²).

    The two flat phase arrays use the cell Bernstein indices in Cell.dofs.
    Crack work (J/m) is kf*(endpoint-incoming)@row. Geometric face quadrature
    includes both consistency terms and the penalty on every interface piece.
    """
    volume, stiffness, _, _ = surface_quadrature(cells, ell, penalty)
    return endpoint_energies_and_midpoint_row(incoming, endpoint, law, kf, volume, stiffness)


def check(path, step, ranks):
    (ell, penalty, gc), cells, mass, actual, rows, energy = read_rows(path, step, ranks)
    local_quadrature, ref, hanging, remote = surface_quadrature(cells, ell, penalty)
    assert hanging and (ranks == 1 or remote), (len(hanging), remote, ranks)
    k = 2*ell**2
    t, w = np.polynomial.legendre.leggauss(7)
    t, w = (t+1)/2, w/2
    n = 9*len(cells)
    incoming, endpoint, stage, direction, continuous, x_test = np.zeros((6, n))
    local_mass = np.zeros(n)
    for indices, basis, dw in local_quadrature:
        local_mass[indices] = dw@basis
    boundary_flux = np.zeros(n)
    box_lo = np.min([c.lo for c in cells], axis=0)
    box_hi = np.max([c.hi for c in cells], axis=0)
    for c in cells:
        # Deliberately discontinuous cell-local shapes, tied to physical cells
        # rather than partition-dependent DoF indices.
        j = np.arange(9)
        incoming[c.dofs] = .24 + .11*np.cos(2.1*c.lo[0]+3.4*c.hi[1]+.83*j)
        direction[c.dofs] = .4*np.sin(c.hi[0]-2.7*c.lo[1]+.64*j)
        endpoint[c.dofs] = incoming[c.dofs] + .1 + .1*direction[c.dofs]
        stage[c.dofs] = (incoming[c.dofs]+endpoint[c.dofs])/2
        x, y = c.lo[:, None]+c.size[:, None]*np.array([j%3, j//3])/2
        x_test[c.dofs] = x
        continuous[c.dofs] = .1+.2*x+.3*y+.13*x*y
        # For the globally bilinear field the volume Laplacian and all
        # interior jumps vanish. Only the outer Neumann flux remains in K b.
        for d in range(2):
            e = 1-d
            for side, sign, wall in ((c.lo, -1, box_lo), (c.hi, 1, box_hi)):
                if not np.isclose(wall[d], side[d], rtol=0., atol=1e-13):
                    continue
                points = np.empty((len(w), 2))
                points[:, d], points[:, e] = side[d], c.lo[e] + t*c.size[e]
                val, _ = c.shape(points)
                derivative = (.2 if d == 0 else .3) + .13*points[:, e]
                boundary_flux[c.dofs] += k*sign*c.size[e] * ((w*derivative)@val)

    units = max(1., abs(ref).max())
    def norm(x):
        return float(np.max(np.abs(x)))
    results = dict(cells=len(cells), hanging_pieces=len(hanging), hanging_partition_pieces=remote,
                   mass_error=norm(local_mass-mass), matrix_error=float(abs(ref-actual).max()),
                   continuous_flux_error=norm(actual@continuous-boundary_flux),
                   omitted_subface_error=max(norm(a@stage[indices]) for indices, a in hanging))
    for name in ("mass_error", "matrix_error", "continuous_flux_error"):
        assert results[name] <= units*1.e-12, (name, results)
    assert results["omitted_subface_error"] > units*1.e-5, results

    def check_tangent(law, trial, expected):
        bad = np.flatnonzero(np.abs(trial-expected) > units*1.e-12)
        if len(bad):
            i = bad[0]
            raise ValueError(f"{law} tangent row {i}: {trial[i]:.12g} vs {expected[i]:.12g}, "
                             f"budget {units*1.e-12:.6g}")

    assert np.all((incoming > 0) & (endpoint > incoming) & (endpoint < 1))
    for law, (a, b, c0) in LAWS.items():
        kf = gc/(c0*ell)
        production, tangent, minus, plus, affine_r, affine_j = rows[law].T
        e0, e1, change, affine_e = energy[law]
        before, after, r = endpoint_energies_and_midpoint_row(incoming, endpoint, law, kf, local_quadrature, ref)
        expected_energy = np.array([before, after])
        action = ref@direction
        for indices, basis, dw in local_quadrature:
            action[indices] += (dw*2*b*(basis@direction[indices]))@basis
        work = kf*((endpoint-incoming)@production)
        stats = dict(residual_error=norm(production-r),
                     tangent_error=norm(tangent-action),
                     centered_tangent_error=norm(tangent-(plus-minus)/2e-4),
                     endpoint_energy_error_J_m=norm([e0-expected_energy[0], e1-expected_energy[1]]),
                     energy_change_error_J_m=abs(change-np.diff(expected_energy)[0]),
                     midpoint_work_error_J_m=max(abs(e1-e0-work), abs(change-work)))
        results[law] = stats
        energy_scale = max(1., norm(expected_energy))
        assert stats["residual_error"] <= units*1.e-12, (law, stats)
        check_tangent(law, tangent, action)
        assert stats["centered_tangent_error"] <= units*2.e-10, (law, stats)
        for name in ("endpoint_energy_error_J_m", "energy_change_error_J_m", "midpoint_work_error_J_m"):
            assert stats[name] <= energy_scale*1.e-12, (law, name, stats)

        # Strip off the analytic continuous gradient contribution, leaving
        # only the local density terms. This also checks absolute scales.
        if np.allclose(box_lo, [0,0]) and np.allclose(box_hi, [1,1]):
            analytic = {"AT1": (3/8, 1/2, 0.), "CZM": (29/48, 7/12, -2/3),
                        "AT2": (7/48, 5/12, 2/3)}[law]
            local = [affine_e/kf-.5*k/16, x_test@affine_r-k/4, x_test@affine_j-k]
            np.testing.assert_allclose(local, analytic, rtol=0., atol=units*1.e-12)
            stats["unit_square_local_energy_residual_tangent"] = local

        if law == "CZM":
            # Privately replace the consistent -2M tangent by zero or by a
            # lumped diagonal. Apply the same strict tangent check to both.
            for label, private in (("omitted", ref@direction),
                                   ("lumped", ref@direction-2*local_mass*direction)):
                try:
                    check_tangent(law, private, action)
                except ValueError as error:
                    stats[label+"_tangent_first_failure"] = str(error)
                    stats[label+"_tangent_max_error"] = norm(private-action)
                else:
                    raise AssertionError(f"{law} {label} tangent escaped the row comparison")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--ranks", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(check(args.output, args.step, args.ranks), indent=2))
