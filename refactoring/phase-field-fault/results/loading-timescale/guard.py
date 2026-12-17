"""Diagnostic replay on the archived long-seed interval. Never publish these states."""
from pathlib import Path
import sys

import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import splu

from loading import prior, Bordered, Dc, G, b, peak, read, save, same, reconstruct, audit
from hold import columns, ell, wide, work
from coupled import a, eta, balance
from advance import unpack, reload
from diagnose import exact_row

pressure = 6.e6
nodes, weights = np.polynomial.legendre.leggauss(24)
s = (1+nodes.astype(wide))/2
w = weights.astype(wide)/2


def law(initial, V, h):
    """Independent convolution and its first moment, including rest."""
    z = abs(V)*h/Dc
    source = np.exp(-np.outer(s, z))
    parent = initial*np.exp(-z)
    theta = parent+h*(w@source)
    p = z*(parent+h*((w*s)@source))/theta
    assert min(p) >= 0 and np.all(p <= z*(1+1.e-14))
    inverse = np.exp((.75+b*np.log(theta))/a)/2.e-6
    Z = V*inverse
    rho = eta+pressure*(a-b*p)*inverse/np.hypot(1., Z)
    return theta, eta*V+pressure*a*np.arcsinh(Z), rho, inverse


def signed(initial, velocity, h, C):
    """Perturb both signs and the smooth traction at the cusp in age."""
    velocities = np.r_[velocity, -velocity, np.zeros_like(velocity)].astype(wide)
    initial, C = np.tile(initial, 3), np.tile(C, 3)
    _, f, rho, inverse = law(initial, velocities, h)
    lower = eta-pressure*b*h/Dc
    derivative = h+C*rho
    assert min(derivative) > 0 and min(rho) >= lower > 0
    assert np.array_equal(*np.split(rho[:2*len(velocity)], 2))
    _, _, actual = balance(pressure, initial, h, C, h*velocities+C*f)
    slope_error = peak(actual/rho-1)
    assert slope_error < 1.e-11
    results = []
    for step in (1.e-3, 1.e-4, 1.e-5):
        delta = step*np.hypot(velocities, 1/inverse)
        fp, fm = (law(initial, velocities+sign*delta, h)[1] for sign in (1, -1))
        fd = (fp-fm)/(2*delta)
        inventory = ((h*(velocities+delta)+C*fp)-(h*(velocities-delta)+C*fm))/(2*delta)
        results.append(dict(relative_step=step, bound=lower, rho_min=min(rho), rest_min=min(rho[velocities == 0]),
                            derivative_min=min(derivative), slope_error=slope_error,
                            law_error=peak(fd/rho-1), inventory_error=peak(inventory/derivative-1)))
    assert max(results[-1]["law_error"], results[-1]["inventory_error"]) < 1.e-8
    return rho[:len(velocity)], results


def spectrum(o, state, fields, rho, h):
    """Use the actual mixed pressure constraints. Test D symmetry and both orders."""
    F = np.asarray(fields["F"], float)
    live = state.theta > 0
    C, upper = (np.asarray(o.integral(x)[live]/G, float) for x in (F, fields["H"]))
    K = o.K-o.B.T@o.B.multiply((o.w*F)[:, None])
    I = sp.kron(2*o.dr[None, :], sp.eye(o.ns), format="csr")[live]
    L = I@o.B.multiply(F[:, None])
    ds = o.ds[live]
    force = L.T.toarray()*ds/(2*G)
    lu = splu(K.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=.001)
    response = lu.solve(force)
    error = peak(K@response-force)/peak(force)
    divergence = peak(o.C@response[:o.nu])/peak(force)
    S = np.diag(C)+L@response
    weighted = S*np.sqrt(ds[:, None]/ds)
    reciprocity = peak(weighted-weighted.T)/peak(weighted)
    assert max(error, divergence, reciprocity) < 1.e-11
    normalized = weighted/np.sqrt(np.outer(C, C))
    lo = np.linalg.eigvalsh(normalized)[0]
    hi = np.linalg.eigvalsh(weighted/np.sqrt(np.outer(upper, upper)))[-1]
    assert lo > 1-1.e-10 and hi < 1+1.e-10
    # A traction perturbation, equilibrating the full mixed system from zero.
    def inventory(sign):
        f = np.zeros(o.ns)
        f[live] = state.f[live]+sign*1.e5*np.sin(np.arange(len(C))+1)
        Z = state.shear/G-f/G
        rhs = o.B.T@(o.w*F*np.tile(Z, len(o.dr)))
        displacement = lu.solve(rhs)
        return o.integral(F*(np.tile(Z, len(o.dr))+o.B@displacement))[live]
    change = (inventory(1)-inventory(-1))/2.e5
    expected = -S@np.sin(np.arange(len(C))+1)
    fd_error = peak(change-expected)/peak(expected)
    assert fd_error < 1.e-9
    # The direct small eigenvalue can be swamped by the slope at near-rest
    # stations. Retain it and test inertia by positive diagonal congruence.
    slope = np.asarray(rho, float)
    direct = np.linalg.eigvalsh(h*np.linalg.inv(weighted)+np.diag(slope))[0]
    inverse = np.linalg.inv(normalized)/np.sqrt(np.outer(C, C))
    J = h*inverse+np.diag(slope)
    scale = np.sqrt(J.diagonal())
    scaled = J/np.outer(scale, scale)
    smallest = np.linalg.eigvalsh(scaled)[0]
    assert smallest > 0
    np.linalg.cholesky(scaled)
    Jinv = np.linalg.inv(scaled)/np.outer(scale, scale)
    minimum = 1/np.linalg.eigvalsh(Jinv)[-1]
    assert minimum >= (min(slope)+h/max(upper))*(1-1.e-10)
    return dict(s_min=1/np.linalg.eigvalsh(inverse)[-1], lower_ratio=lo, upper_ratio=hi,
                direct_eigen=direct, largest_entry=max(J.diagonal()), scaled_min=smallest,
                reciprocity=reciprocity, divergence=divergence, mixed_error=error,
                compliance_fd=fd_error, transformed_min=minimum, live=len(C))


def coupled_rows(o, solver, old, before, state, h, prescribed, rho):
    """Differentiate on this face of the obstacle using the uncondensed system."""
    free = state.d > before.d
    live = state.theta > 0
    rm, rd, H, F, tau, _, Hp = o.local(state.u, state.d, state.shear, state.f)
    J = o.tangent(F, tau, Hp, state.d, free, live)
    n, k = len(rm), live.sum()
    # Slab orders mixed, station, phase. Move station multipliers to
    # the end before eliminating them against the two physical blocks.
    order = np.r_[0:n, n+k:J.shape[0], n:n+k]
    J = J[order][:, order]
    # The last unknown is f/G. Add the derivative of -hV to compatibility.
    J = J-sp.diags(np.r_[np.zeros(J.shape[0]-k), o.ds[live]*G*h/(2*np.asarray(rho, float))])
    weights = J.diagonal()[-k:]
    assert max(weights) < 0
    cross = J[:-k, -k:]
    reduced = (J[:-k, :-k]-cross@sp.diags(1/weights)@cross.T).tocsc()
    A, B = reduced[:n, :n], reduced[:n, n:].toarray()
    mixed = splu(A, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=.001)
    phase = reduced[n:, n:].toarray()-B.T@mixed.solve(B)
    diag = np.sqrt(abs(phase.diagonal()))
    eigen = np.linalg.eigvalsh(phase/np.outer(diag, diag))
    cond = max(abs(eigen))/min(abs(eigen))
    # Physical feasible direction for both signs. Keep pressure and velocity
    # DOFs in the residual, with a mixed perturbation satisfying divergence.
    delta = np.asarray((state.d-before.d)[free], float)
    delta *= np.cos(np.arange(len(delta))+.1)
    du = -mixed.solve(B@delta)*.5
    expected = reduced@np.r_[du, delta]

    def residual(eps):
        d = state.d.copy()
        d[free] += eps*delta
        residuals = solver.evaluate(old, state.u+eps*du, d, state.shear, h, prescribed)
        return np.r_[residuals[0], residuals[1][free]/G]

    errors = []
    for eps in (.01, .001):
        fd = (residual(eps)-residual(-eps))/(2*eps)
        errors.append(peak(fd-expected)/peak(expected))
    # Exercise the actual bordered Newton action independently of this FD.
    data = solver.evaluate(old, state.u, state.d, state.shear, h, prescribed)[-1]
    rhs = np.zeros_like(rd)
    rhs[free] = -G*expected[n:]
    x, y = solver.correction(-expected[:n], rhs, data, free)
    action = peak(reduced@np.r_[x, y]-expected)/peak(expected)
    assert max(errors[-1], action) < 1.e-6
    fixed = o.allowed & ~free
    return dict(free=sum(free), bound=sum(fixed), ties=sum(abs(rd[fixed]) <= o.tol),
                reaction_min=min(rd[fixed]), residual=peak(rd[free]), tolerance=o.tol,
                eigen_min=min(eigen), eigen_max=max(eigen), negatives=sum(eigen < 0),
                condition=cond, rank=sum(abs(eigen) > max(abs(eigen))*1.e-12),
                coarse_fd=errors[0], fine_fd=errors[-1], action=action)


def diagnostic(o, solver, old, mid, end, pieces, substep, tests):
    """Verify every physical row separately while recording the old sufficiency test."""
    start = reconstruct(o, old)
    dt = end.time-old.time
    assert np.array_equal(mid.birth, end.birth) and peak(mid.V)*dt/(2*Dc) <= .43
    before, previous = old, start
    for label, state, h, elapsed, target in (("mid", mid, dt/2, dt/2, None),
                                             ("end", end, 0., dt, old.slip+dt*mid.V)):
        fields = reconstruct(o, state)
        live = np.repeat(columns(state.d, o), 8)
        assert np.array_equal(live, np.isfinite(state.birth)) and np.array_equal(old.birth, state.birth)
        assert min(state.theta[live]) > 0 and min(state.V*state.f) >= 0
        for component in (state.theta, state.V, state.f, state.travel, state.slip):
            assert not component[~live].any()
        for component in (fields["A"], fields["F"], state.local):
            assert not component.reshape(-1, o.ns)[:, ~live].any()
        theta = law(old.theta[live], mid.V[live], elapsed)[0]
        age = peak(theta-state.theta[live])
        traction = peak(state.f[live]-law(theta, state.V[live], 0.)[1])
        assert age < 1.e-13 and traction < 1.e-4
        du = elapsed*mid.V
        C = o.integral(fields["F"])/G
        inventory = o.integral(fields["F"]*fields["Z"]-start["A"])-C*state.f
        errors = [peak(x) for x in (inventory-du, o.integral(fields["A"])-state.slip,
                                    o.integral(fields["A"]-start["A"])-du, state.slip-old.slip-du,
                                    state.travel-old.travel-abs(du),
                                    state.local-before.local-abs(fields["A"]-previous["A"]))]
        balance_error = peak(o.K@state.u-o.B.T@(o.w*fields["A"]))
        phase = fields["phase"]
        ratio = o.violation(state.d, before.d, phase)/o.tol
        projection = peak(np.minimum(state.d-before.d, phase/o.scale)[o.allowed])
        shape = state.d.reshape(o.shape)
        assert min(phase[~o.allowed]) > 0 and not shape[-1].any() and not shape[:, -1].any()
        assert max(errors) < 1.e-15 and balance_error < 1.e-13 and ratio < 1 and projection < 5.e-10
        weak = max(o.integral(fields["H"]))*pressure*b/(G*Dc)
        initial = old.theta[live] if h else theta
        rho, tangents = signed(initial, state.V[live], h, C[live])
        meta = dict(pieces=pieces, step=substep, stage=label, time=state.time)
        tests["signed"].extend(dict(**meta, **row) for row in tangents)
        mechanical = spectrum(o, state, fields, rho, h)
        coupled = coupled_rows(o, solver, old, before, state, h, target, rho)
        tests["guard"].append(dict(**meta, old_guard=weak, ratio=ratio, projection=projection,
                                   distance=max(errors), mixed=balance_error, age=age, traction=traction,
                                   **mechanical, **coupled))
        before, previous = state, fields
    energy, identity = work(o, old, mid, end, start, previous)
    assert energy["wall"] == 0 and old.shear == end.shear
    return dict(**energy, identity=identity, core=end.slip[0], V=mid.V[0], endpoint=end.V[0],
                travel=peak(mid.V)*dt/(2*Dc), **{k: previous[k]-start[k]
                                                for k in ("bulk", "spring", "fracture")})


def challenge(directory):
    tests = {k: [] for k in ("stops", "signed", "guard", "subdivision")}
    for name in ("3-0-6-82-64-8-6-2", "2-0-6-82-64-14-8-2"):
        o, N, _, _, _ = unpack(name)
        old, release, _ = reload(prior/"data"/(name+"_parent.npz"))
        mid, end = read(prior/"data"/(name+"_rejected.npz"))
        solver = Bordered(o, N)
        repeated = solver.trial(old, end.time, end.shear, release)
        assert same(mid, repeated[0]) and same(end, repeated[1])
        for label, state in (("parent", old), ("mid", mid), ("end", end)):
            fields = reconstruct(o, state)
            idx = np.argmin(np.where(o.allowed, np.inf, fields["phase"]))
            i, j, r, t = np.unravel_index(idx, o.shape)
            row = exact_row(o, state, idx)
            weak = peak(o.integral(fields["H"]))*pressure*b/(G*Dc)
            margin = row["direct"]/o.scale
            tests["stops"].append(dict(case=name, stage=label, time=state.time, row=idx,
                                       i=i, j=j, r=r, s=t, x=(j+t/2)*o.x.h/ell, y=(i+r/2)*o.y.h/ell,
                                       weak=weak, direct=row["direct"], independent=row["exact"],
                                       margin=margin))
            assert (margin <= 0 or weak >= 1) == (label == "end")
        try:
            audit(o, solver, old, reconstruct(o, old), mid, end)
        except AssertionError:
            pass
        else:
            raise AssertionError("original stop lost")
        save(directory/"stops.csv", tests["stops"])
        if margin <= 0:
            continue
        assert weak >= 1 and abs(eta-pressure*b*(end.time-old.time)/(2*Dc)-4200248.4) < 1.e-7
        for pieces in (1, 2, 4):
            parent = old
            for j, t in enumerate(np.linspace(old.time, end.time, pieces+1)[1:], 1):
                stages = solver.trial(parent, t, old.shear, release)
                result = diagnostic(o, solver, parent, *stages[:2], pieces, j, tests)
                parent = stages[1]
                if pieces == 1:
                    assert same(parent, end)
                tests["subdivision"].append(dict(pieces=pieces, step=j, time=t, **result,
                    phase_error=peak(end.d-parent.d) if j == pieces else "",
                    slip_error=peak(end.slip-parent.slip) if j == pieces else "",
                    age_error=peak(end.theta-parent.theta) if j == pieces else ""))
                print(pieces, j, result["defect"], tests["guard"][-1]["condition"], flush=True)
            for key, rows in tests.items():
                save(directory/(key+".csv"), rows)


if __name__ == "__main__":
    challenge(Path(sys.argv[1]))
