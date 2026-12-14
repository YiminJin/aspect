"""Physical residual action, section integrals, work and exact patch tests."""
import csv
from fractions import Fraction
from pathlib import Path
import sys

import numpy as np

from mechanics import G, eta, beta, Mesh, Strip, System, initial, response, body_force, basis
import section  # Stage 1, independent rational elimination


def save(path, rows):
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def maximum(x):
    return float(np.max(np.abs(x), initial=0.))


def close(label, actual, target, atol=1e-10, rtol=1e-9):
    np.testing.assert_allclose(actual, np.broadcast_to(target, np.shape(actual)),
                               atol=atol, rtol=rtol, err_msg=label)


def section_fields(stage, old, H, I, dz, h, k, law):
    """All inputs have shape (normal, strike), except the 1-D measures and profiles."""
    chi = H[:, None]/I
    active = H > 0.
    inverse = np.divide(1., H, out=np.zeros_like(H), where=active)[:, None]
    t, q = stage.stress[3], stage.q
    V = dz @ q
    mean = (dz*chi[:, 0]) @ t
    traction = G*inverse*stage.a
    deviation = q-chi*V
    stress_term = H[:, None]*(t-mean)/k
    parent_term = -(old.a-chi*(dz @ old.a))/h
    if law == "L":
        close("point identity", deviation, stress_term+parent_term, atol=2e-10)
        close("line projection correction", q-chi*stage.speed,
              stress_term+parent_term+chi*(V-stage.speed), atol=2e-10)
    else:
        close("prescribed rate", q, chi*stage.speed)
    return dict(Vint=V, tbar=mean, traction=traction, deviation=deviation,
                stress_term=stress_term, parent_term=parent_term)


def inventory(stress, a, H, I, dz):
    # Tensor norm counts xz twice and includes the out-of-plane stress.
    bulk = dz @ (np.sum(stress**2, axis=0)+stress[3]**2)/(4*G)
    U = dz @ a
    weight = G/2*np.divide(dz, H, out=np.zeros_like(H), where=H > 0)
    cohesive = weight @ (a*a)
    projected = G*U**2/(2*I)
    excess = weight @ (a-H[:, None]*U/I)**2
    close("section inventory", cohesive, projected+excess)
    return dict(Eb=bulk, Ec=cohesive, projected=projected, excess=excess, U=U)


def physical_rows(s, law, old, sol, stage, force):
    """Uncondensed stress and power-conjugate test rows, including constrained rows."""
    area = s.area
    p = s.pressure @ sol[2*s.nu:2*s.nu+s.np]
    xx, zz, _, t = stage.stress.reshape(4, -1)
    rx = s.X.T @ (area*(xx-p))+s.Z.T @ (area*t)
    rz = s.Z.T @ (area*(zz-p))+s.X.T @ (area*t)
    divergence = (stage.gradient[0]+stage.gradient[1]).ravel()
    continuity = -(s.pressure.T @ (area*divergence))
    # Separate transverse and along-line integrations. No use of the assembled
    # line matrix, condensed stiffness coefficients or eliminator's RHS.
    if law == "L":
        difference = stage.speed-s.dz @ stage.q
        line = -beta*(s.line.T @ (s.dx*difference))
    else:
        spring = G*(s.dz @ stage.a)/s.I
        difference = beta*stage.speed+spring-(s.dz*s.chi) @ stage.stress[3]
        line = s.line.T @ (s.dx*difference)
    rows = np.r_[rx, rz, continuity, line]-force
    return rows, p @ (area*divergence)


def check_step(system, case, old, solution, stage, residual, force, amplitude):
    """Test the provisional midpoint before the caller replaces its parent."""
    s, law = system.s, system.law
    h, dt = s.h, s.mesh.dt
    rows, pressure_power = physical_rows(s, law, old, solution, stage, force)
    n = s.nu
    velocity = solution[:2*n]
    ux, wz, uz, wx = stage.gradient
    div3 = (ux+wz)/3
    elastic_rate = np.array([ux-div3, wz-div3, -div3, (uz+wx-stage.q)/2])
    end = stage.end
    constitutive = (end.stress-old.stress)/(2*G*dt)+stage.stress/(2*eta)-elastic_rate
    active = s.H > 0
    close("inactive q and a", np.array([stage.q, stage.a])[:, ~active], 0.)
    data = section_fields(stage, old, s.H, s.I, s.dz, h, s.k, law)
    reaction = stage.stress[3]-beta*stage.speed-data["traction"]
    errors = dict(linear=maximum(residual[s.free]), physical=maximum(rows[s.free]),
                  momentum=maximum((rows[:2*n])[s.free[s.free < 2*n]]),
                  continuity=maximum(rows[2*n:2*n+s.np]), line=maximum(rows[-s.mesh.line:]),
                  action=maximum(residual-rows), constitutive=maximum(constitutive))
    errors["point_Pa"] = maximum(reaction[active]) if law == "L" else 0.
    if law != "R0":
        evolution = (end.a-old.a)/dt+G*stage.a/eta-stage.q
        errors["constitutive"] = max(errors["constitutive"], maximum(evolution))
    before = inventory(old.stress, old.a, s.H, s.I, s.dz)
    after = inventory(end.stress, end.a, s.H, s.I, s.dz)
    mid = inventory(stage.stress, stage.a, s.H, s.I, s.dz)
    if law == "R":
        close("restricted inventory", s.dx @ after["Ec"], G/(2*s.I)*end.U @ (s.mass @ end.U))
        close("restricted endpoint", end.a, s.chi[:, None]*(s.line @ end.U))
    # Reaction work uses all unreplaced wall rows. Check external power again
    # from actual FE velocities and the prescribed physical force density.
    load = solution @ force
    if case == "spot":
        u = (s.value @ solution[:n]).reshape(stage.q.shape)
        close("body load", load, amplitude*s.dz @ (u*body_force(s.x, s.z)) @ s.dx)
    if case == "jump":
        center = solution[n//2-s.mesh.nx:n//2+s.mesh.nx]
        close("internal traction", load, -.04*amplitude*s.dx @ (
            basis(s.x, 0, s.mesh.length, s.mesh.nx, 2, True) @ center))
    top, bottom = rows[s.top].sum(), rows[s.bottom].sum()
    errors["force"] = abs(top+bottom+force[:n].sum())
    friction = dt*beta*stage.V @ (s.mass @ stage.V)
    native = dt*beta*(stage.speed*data["Vint"]) @ s.dx
    slip = dt*s.dz @ (stage.stress[3]*stage.q) @ s.dx
    spring = dt*s.dz @ (data["traction"]*stage.q) @ s.dx
    wall_work = dt*rows[s.fixed] @ solution[s.fixed]
    external = wall_work+dt*load
    bulk = s.dx @ (after["Eb"]-before["Eb"])
    cohesive = s.dx @ (after["Ec"]-before["Ec"])
    viscous = dt*2*G/eta*(s.dx @ mid["Eb"])
    relaxation = dt*2*G/eta*(s.dx @ mid["Ec"])
    errors.update(pressure=abs(dt*pressure_power), pairing=abs(native-friction),
                  constraint=abs(dt*s.dz @ (reaction*stage.q) @ s.dx),
                  slip_defect=abs(slip-spring-friction),
                  energy=abs(external-bulk-cohesive-viscous-relaxation-friction))
    for key, value in errors.items():
        if not np.isfinite(value) or value > 1e-9:
            raise AssertionError((case, law, key, value))
    ledger = dict(top=top, bottom=bottom, wall=wall_work, applied=dt*load, external=external,
                  bulk=bulk, cohesive=cohesive, viscous=viscous, relaxation=relaxation,
                  friction=friction, native=native, slip_work=slip, spring_work=spring,
                  pressure_work=dt*pressure_power)
    return ledger, errors, before, after, data


def check_action(system, old, wall, force):
    """Independent weak action on an arbitrary, non-solenoidal periodic Q2 field."""
    s = system.s
    rng = np.random.default_rng(37)
    x = wall.copy()
    x[s.free] = rng.normal(size=len(s.free))
    values = x[:2*s.nu].reshape(2, 2*s.mesh.nz+1, 2*s.mesh.nx)
    # Contract 1-D evaluations in separate directions, bypassing all assembled
    # gradient, divergence, shear and transpose operators in the saddle matrix.
    X = basis(s.x, 0, s.mesh.length, s.mesh.nx, 2, True)
    Z = basis(s.z, -1, 1, s.mesh.nz, 2)
    dX = basis(s.x, 0, s.mesh.length, s.mesh.nx, 2, True, True)
    dZ = basis(s.z, -1, 1, s.mesh.nz, 2, derivative=True)
    u, w = values
    grad = np.array([Z @ u @ dX.T, dZ @ w @ X.T, dZ @ u @ X.T, Z @ w @ dX.T])
    stage = response(s, system.law, old, grad, x[-s.mesh.line:], s.line, s.H)
    rows, _ = physical_rows(s, system.law, old, x, stage, force)
    close("arbitrary physical rows", system.matrix @ x-system.rhs(old, force), rows)
    return maximum(system.matrix @ x-system.rhs(old, force)-rows)


def zero_stiffness(s):
    """Rank and compatibility only. Never solve or regularize L0."""
    system = System(s, "L0")
    A = system.reduced.toarray()
    left, spectrum, _ = np.linalg.svd(A)
    cutoff = len(A)*np.finfo(float).eps*spectrum[0]
    rank = int(sum(spectrum > cutoff))
    null = np.zeros(s.size)
    null[:s.nu] = np.repeat(1-abs(np.linspace(-1, 1, 2*s.mesh.nz+1)), 2*s.mesh.nx)
    null = null[s.free]
    assert rank < len(A)
    close("redistribution mode", A @ null, 0.)
    rows = []
    for case in ("wall", "jump"):
        wall, force = s.loading(case)
        b = (system.rhs(initial(s, case, "L0"), force)-system.matrix @ wall)[s.free]
        defect = np.linalg.norm(left[:, rank:].T @ b)
        close("virtual load", null @ b, 0. if case == "wall" else -.04*s.mesh.length)
        assert (defect < 1e-10) == (case == "wall")
        rows.append(dict(case=case, size=len(A), rank=rank, cutoff=cutoff,
                         smallest_nonzero=spectrum[rank-1], largest_null=spectrum[rank],
                         mode_error=maximum(A @ null), virtual_load=null @ b, incompatibility=defect))
    return rows


def patch(out):
    records, perturbations = [], []
    for m in section.scales:
        s = Strip(Mesh(2, 2, 2, .5, 4, m=m, patch=True))
        for law in ("L", "R", "R0"):
            if law == "R0" and m != 1:
                continue
            system = System(s, law)
            system.factor()
            for case in ("zero", "wall", "jump"):
                parent = initial(s, case, law)
                wall, force = s.loading(case)
                action = check_action(system, parent, wall, force)
                sol, st, res = system.solve(parent, wall, force)
                ledger, errors, before, after, data = check_step(
                    system, case, parent, sol, st, res, force, 1.)
                close("all patch residuals", list(errors.values()), 0.)
                if case == "zero":
                    assert not np.any(sol) and not np.any(st.q) and not any(ledger.values())
                    continue
                exact = section.section(law[0], case, Fraction(0 if law == "R0" else 1, m))
                L = s.mesh.length
                fields = {"g": st.gradient[2], "q": st.q, "t": st.stress[3],
                          "t_end": st.end.stress[3], "a_m": st.a, "a_end": st.end.a}
                comparisons = []
                for name, field in fields.items():
                    key, _, suffix = name.partition("_")
                    for i, mask in enumerate([s.z < 0, s.z > 0]):
                        label = f"{key}{i+1}"+("_"+suffix if suffix else "")
                        comparisons.append((label, field[mask], exact.get(label, 0)))
                comparisons.extend([("speed", st.V, exact["V"]),
                                    ("interior", sol[4*s.mesh.nx], exact["g1"]),
                                    ("upper", ledger["top"]/L, exact["t2"]),
                                    ("lower", ledger["bottom"]/L, -exact["t1"]),
                                    ("plane work", ledger["applied"]/L, exact["internal_work"]),
                                    ("total", ledger["external"]/L, exact["work"])])
                for name in ("bulk", "cohesive", "viscous", "relaxation", "friction"):
                    comparisons.append((name, ledger[name]/L, exact[name]))
                for level, inventory_at_level in [("n", before), ("end", after)]:
                    comparisons.append(("Ec_"+level, inventory_at_level["Ec"], exact.get("Ec_"+level, 0)))
                worst = 0.
                for label, value, target in comparisons:
                    close(f"{law} {case} {m} {label}", value, float(target))
                    worst = max(worst, maximum(value-float(target)))
                missing = abs(ledger["wall"]/L-float(exact["work"]))
                if case == "jump":
                    assert missing > 1e-6
                records.append(dict(case=case, law=law, m=m, V=st.V[0], internal=sol[4*s.mesh.nx],
                                    q1=st.q[0, 0], q2=st.q[-1, 0], qmax=maximum(st.q),
                                    t1=st.stress[3, 0, 0], t2=st.stress[3, -1, 0],
                                    Ec=after["Ec"].mean(), excess=after["excess"].mean(),
                                    work=ledger["external"]/L, missing=missing, cond1=system.condition,
                                    error=worst, rows=max(errors.values()), action=action))
    for dt in (.5, .25, .125):
        s = Strip(Mesh(2, 2, 2, dt, 4, patch=True))
        system = System(s, "L")
        system.factor()
        wall, force = s.loading("wall")
        old = initial(s, "perturbed", "L")
        for step in range(1, int(2/dt)+1):
            sol, st, res = system.solve(old, wall, force)
            _, _, before, after, data = check_step(system, "wall", old, sol, st, res, force, 1.)
            mid = inventory(st.stress, st.a, s.H, s.I, s.dz)
            e = st.end.a-s.chi[:, None]*after["U"]
            close("reversing deviation", e[0], (-1)**step*.001)
            close("mid excess", mid["excess"], 0.)
            close("end excess", after["excess"], 1/150000)
            perturbations.append(dict(dt=dt, step=step, time=step*dt, e1=e[0, 0],
                                      q1_deviation=data["deviation"][0, 0], Ec_n=before["Ec"][0],
                                      Ec_end=after["Ec"][0], projected=after["projected"][0],
                                      excess=after["excess"][0], excess_mid=mid["excess"][0]))
            old = st.end
    save(out/"patch.csv", records)
    save(out/"perturbed.csv", perturbations)
    save(out/"rank.csv", zero_stiffness(Strip(Mesh(2, 2, 2, .5, 4, patch=True))))
    print("patch max error", max(row["error"] for row in records))


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(exist_ok=True)
    patch(out)
