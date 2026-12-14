"""Run the stationary strip. Only the FE quadrature history drives equilibrium."""
from dataclasses import asdict, replace
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from mechanics import G, beta, Mesh, Strip, System, initial, response, gauss, basis
from checks import check_step, check_action, inventory, section_fields, close, maximum, save


class Observer:
    """Evaluate the FE trajectory at fixed extra points, never fed back into the solve."""
    def __init__(self, s, case, law, x, z):
        m = s.mesh
        self.X = basis(x, 0, m.length, m.nx, 2, True)
        self.Z = basis(z, -1, 1, m.nz, 2)
        self.dX = basis(x, 0, m.length, m.nx, 2, True, True)
        self.dZ = basis(z, -1, 1, m.nz, 2, derivative=True)
        self.line = basis(x, 0, m.length, m.line, 1, True)
        self.H = m.compliance(z)
        self.old = initial(s, case, law, len(x), z)

    def evaluate(self, s, law, solution):
        u, w = solution[:2*s.nu].reshape(2, 2*s.mesh.nz+1, 2*s.mesh.nx)
        X, Z, dX, dZ = self.X, self.Z, self.dX, self.dZ
        grad = np.array([Z @ u @ dX.T, dZ @ w @ X.T, dZ @ u @ X.T, Z @ w @ dX.T])
        stage = response(s, law, self.old, grad, solution[-s.mesh.line:], self.line, self.H)
        horizontal = Z @ u @ X.T
        old, self.old = self.old, stage.end
        return old, stage, horizontal


def reference_grid():
    # Same panels on every comparison, containing every bulk and line cut.
    return (*gauss(np.linspace(0, 8, 65), 2), *gauss(np.linspace(-1, 1, 65), 3))


def section_records(s, law, case, name, time, x, observer, solution, slip, profile):
    old, stage, velocity = observer.evaluate(s, law, solution)
    z, dz, H, I = s.z, s.dz, s.H, s.I
    info = section_fields(stage, old, H, I, dz, s.h, s.k, law)
    start = inventory(old.stress, old.a, H, I, dz)
    end = inventory(stage.end.stress, stage.end.a, H, I, dz)
    mid = inventory(stage.stress, stage.a, H, I, dz)
    integral = info["Vint"]
    rows, samples = [], []
    for j, position in enumerate(x):
        q, t = stage.q[:, j], stage.stress[3, :, j]
        cohesion = info["traction"][:, j]
        support = H > 0
        tbar = info["tbar"][j]
        rows.append(dict(run=name, case=case, law=law, x=position, end=time, mid=time-s.h,
                         V=stage.speed[j], slip=(observer.line @ slip)[j], Vint=integral[j],
                         projection=integral[j]-stage.speed[j], absolute=dz @ abs(q),
                         counter=dz @ np.maximum(-q*np.sign(integral[j]), 0.),
                         qmin=q[support].min(), qmax=q[support].max(), tbar=tbar,
                         shear_range=np.ptp(t[support]), traction_range=np.ptp(cohesion[support]),
                         stress_term=maximum(info["stress_term"][:, j]),
                         parent_term=maximum(info["parent_term"][:, j]),
                         deviation=maximum(info["deviation"][:, j]),
                         U_n=start["U"][j], U_mid=mid["U"][j], U_end=end["U"][j],
                         Ec_n=start["Ec"][j], projected_n=start["projected"][j],
                         Ec_end=end["Ec"][j], projected_end=end["projected"][j],
                         excess_end=end["excess"][j], excess_mid=mid["excess"][j]))
        if profile:
            for i in range(len(z)):
                samples.append(dict(case=case, law=law, x=position, z=z[i], dz=dz[i],
                                    mid=time-s.h, H=H[i], chi=s.chi[i], velocity=velocity[i, j],
                                    t=t[i], cohesion=cohesion[i], q=q[i], a=stage.a[i, j],
                                    prescribed=s.chi[i]*integral[j], Vh=stage.speed[j],
                                    stress_term=info["stress_term"][i, j],
                                    parent_term=info["parent_term"][i, j]))
    return rows, samples


def reference_1d(s, state, speed, st, end):
    """Eliminate the uniform shear using the total wall separation D=2 m."""
    t, U = state
    numerator = s.B*t+s.k*speed/2-G*s.B*U/s.I
    V = numerator/(beta+s.k/2+s.k/s.I)
    shear = s.B*t+s.k*(speed-V)/2
    mid = s.B*(U+s.h*V)
    next_U = 2*mid-U
    errors = dict(ref_V=maximum(st.V-V), ref_t=maximum(st.stress[3]-shear),
                  ref_q=maximum(st.q-s.chi[:, None]*V),
                  ref_a=maximum(st.end.a-s.chi[:, None]*next_U),
                  ref_Ec=maximum(end["Ec"]-G*next_U**2/(2*s.I)))
    return (2*shear-t, next_U), errors


def run(out, label, case, mesh, law):
    start = perf_counter()
    s = Strip(mesh)
    system = System(s, law)
    system.factor()
    wall, force = s.loading(case)
    parent = initial(s, case, law)
    dt, L = mesh.dt, mesh.length
    count = round(2/dt)
    slip = np.zeros(mesh.line)
    state = (0., 0.)
    peak = {}
    ledger_rows, section_rows, profiles, clocks, trajectory = [], [], [], [], []
    record_all = label in ("fine", "narrow") and case != "uniform"
    # These fields are observed on a common spatial grid. Native integrals
    # and the actual solver history stay on each run's own quadrature.
    x, _, z, reference_dz = reference_grid()
    common = Observer(s, case, law, x, z)
    locations = np.array([2.01 if case == "wave" else 4.36, .01])
    stations = Observer(s, case, law, locations, s.z)
    work = friction = 0.
    assembly = perf_counter()-start
    for step in range(1, count+1):
        time = step*dt
        amplitude = np.sin(np.pi*(time-s.h)/2)**2
        sol, st, residual = system.solve(parent, amplitude*wall, amplitude*force)
        ledger, errors, before, after, data = check_step(
            system, case, parent, sol, st, residual, amplitude*force, amplitude)
        ref = {}
        if case == "uniform":
            state, ref = reference_1d(s, state, .30*amplitude, st, after)
        slip += dt*st.V
        work += ledger["external"]
        friction += ledger["friction"]
        totals = {k: s.dx @ v/L for k, v in after.items() if k != "U"}
        totals.update(work=work/L, friction=friction/L, U=maximum(after["U"]))
        active = s.H > 0
        q, t = st.q[active], st.stress[3, active]
        Vint = data["Vint"]
        diagnostic = dict(V=maximum(st.V), avg_V=(s.dx @ st.speed)/L, slip=maximum(slip),
                          projection=maximum(Vint-st.speed), q=maximum(q), a=maximum(st.a),
                          negative=max(0., -q.min()), absolute=(s.dz @ abs(st.q) @ s.dx)/L,
                          counter=s.dz @ np.maximum(-st.q*np.sign(Vint), 0.) @ s.dx/L,
                          shear_range=np.ptp(t, axis=0).max(), t=maximum(t),
                          traction_range=np.ptp(data["traction"][active], axis=0).max(),
                          deviation=maximum(data["deviation"]),
                          stress_term=maximum(data["stress_term"]), parent_term=maximum(data["parent_term"]),
                          **totals)
        for key, value in (diagnostic | errors | ref).items():
            peak[key] = max(peak.get(key, 0.), value)
        if label == "fine" and case != "uniform":
            if step == count//2:
                # Reactions before any essential-row replacement, including
                # the normal components relative to the specified pressure gauge.
                save(out/f"{case}-{label}-{law}-walls.csv",
                     [dict(case=case, law=law, mid=time-s.h, wall=side,
                           x=i*L/(2*mesh.nx), u=sol[j], Fx=residual[j], Fz=residual[s.nu+j])
                      for side, nodes in [("lower", s.bottom), ("upper", s.top)]
                      for i, j in enumerate(nodes)])
            ledger_rows.append(dict(case=case, law=law, end=time, mid=time-s.h,
                                    Eb_n=s.dx @ before["Eb"], Ec_n=s.dx @ before["Ec"],
                                    projected_n=s.dx @ before["projected"],
                                    Eb_end=s.dx @ after["Eb"], Ec_end=s.dx @ after["Ec"],
                                    projected_end=s.dx @ after["projected"], **ledger, **errors))
            rows, samples = section_records(s, law, case, label, time, locations,
                                            stations, sol, slip, step == count//2)
            section_rows.extend(rows)
            profiles.extend(samples)
        if label == "pilot" and step == count//2:
            peak["random_rows"] = check_action(system, parent, wall*amplitude, force*amplitude)
            if case == "wave" and law in ("L", "R0"):
                export(out, s, law, parent, st)
        _, sampled, u = common.evaluate(s, law, sol)
        # Rates live at midpoints. Center at interior observation times and
        # extrapolate the last pair by half a step at 2 s.
        rates = dict(V=sampled.speed, q=sampled.q, velocity=u)
        if step > 1 and (step-1) % (count//4) == 0:
            for key, value in rates.items():
                clocks[-1][key] = (clocks[-1][key]+value)/2
        if record_all or step % (count//4) == 0:
            end = sampled.end
            traction = G*np.divide(end.a, common.H[:, None], out=np.zeros_like(end.a),
                                   where=common.H[:, None] > 0)
            fields = dict(t=end.stress[3], a=end.a, traction=traction, slip=common.line @ slip,
                          Ec=totals["Ec"], excess=totals["excess"], Eb=totals["Eb"],
                          U=reference_dz @ end.a, work=totals["work"], friction=totals["friction"])
            if record_all:
                trajectory.append(fields | rates)
            if step % (count//4) == 0:
                if step == count:
                    rates = {k: (3*v-previous[k])/2 for k, v in rates.items()}
                clocks.append(fields | rates)
        previous = rates
        parent = st.end

    tag = f"{case}-{label}-{law}"
    np.savez(out/f"{tag}.npz", **{key: np.array([c[key] for c in clocks]) for key in clocks[0]})
    if record_all:
        np.savez(out/f"{tag}-history.npz", **{k: np.array([c[k] for c in trajectory]) for k in clocks[0]})
    if label == "fine" and case != "uniform":
        for key, rows in [("ledger", ledger_rows), ("sections", section_rows), ("profile", profiles)]:
            save(out/f"{tag}-{key}.csv", rows)
    record = dict(case=case, run=label, law=law, **asdict(mesh), size=s.size, free=len(s.free),
                  points=len(s.area), steps=count, I=s.I, norm_error=abs(s.I-mesh.integral),
                  cond_mass=s.mass_condition, cond1=system.condition, nnz=system.reduced.nnz,
                  factor_seconds=system.factor_seconds, setup_seconds=assembly,
                  total_seconds=perf_counter()-start,
                  **{"peak_"+k: v for k, v in peak.items()})
    save(out/f"{tag}.csv", [record])
    print(tag, s.size, f"{record['total_seconds']:.2f}s", "V q Ec excess",
          *(f"{peak[k]:.6g}" for k in ("V", "q", "Ec", "excess")), flush=True)


def export(out, s, law, old, stage):
    """Full nonuniform native state. Evaluate the inverse phase map without cancellation."""
    x, z = np.meshgrid(s.x, s.z)
    H0 = s.H/s.mesh.m
    phi = 2*H0/(1+2*H0+np.sqrt(1+8*H0))
    close("inverse profile", phi*(1+phi)/(1-phi)**2, H0)
    fields = [x, z, s.area, np.broadcast_to(phi[:, None], x.shape),
              *stage.gradient, *old.stress, old.a]
    with (out/f"{law}.txt").open("w") as stream:
        print(s.mesh.line, s.mesh.length, s.h, s.mesh.m, s.I, len(s.area), file=stream)
        # Only R0 receives a supplied trial line field.
        if law == "R0":
            assert min(stage.V) > 1.e-20
            print(*stage.V, file=stream)
        np.savetxt(stream, np.column_stack([v.ravel() for v in fields]), fmt="%.17g")
    np.savez(out/f"{law}-reference.npz", q=stage.q, a=stage.a, stress=stage.stress, V=stage.V)


def suite(group):
    pilot = Mesh()
    fine = Mesh(64, 32, 32, 1/32, 5)
    pair = ("L", "R")
    if group == "pilot":
        for case in ("uniform", "wave", "spot"):
            for law in (("L", "R", "R0") if case == "wave" else pair):
                yield "pilot", case, pilot, law
    if group == "axes":
        for label, mesh in [
                ("bulk1", replace(fine, nx=16, nz=8)), ("bulk2", replace(fine, nx=32, nz=16)),
                ("line1", replace(fine, line=8)), ("line2", replace(fine, line=16)),
                ("time1", replace(fine, dt=1/8)), ("time2", replace(fine, dt=1/16)),
                ("quad1", replace(fine, order=3)), ("quad2", replace(fine, order=4)),
                ("fine", fine)]:
            for case in ("wave", "spot"):
                for law in pair:
                    yield label, case, mesh, law
    if group == "uniform":
        for label, mesh in [("bulk1", replace(fine, nx=16, nz=8)),
                            ("bulk2", replace(fine, nx=32, nz=16)), ("fine", fine)]:
            for law in pair:
                yield label, "uniform", mesh, law
    if group == "width":
        for label, mesh in [("narrow1", replace(fine, nx=32, nz=32, width=.25)),
                            ("narrow", replace(fine, nz=64, width=.25))]:
            for case in ("spot", "wave"):
                for law in pair:
                    yield label, case, mesh, law
    if group == "extra":
        # Check the sensitivity to the normal resolution, without also changing x.
        # Isolate the other three axes for the narrow band.
        narrow = replace(fine, nz=64, width=.25)
        for label, mesh in [("z64", replace(fine, nz=64)),
                            ("narrowLine", replace(narrow, line=16)),
                            ("narrowTime", replace(narrow, dt=1/16)),
                            ("narrowQuad", replace(narrow, order=4))]:
            for case in ("spot", "wave"):
                for law in pair:
                    yield label, case, mesh, law
    if group == "joint":
        for case in ("wave", "spot"):
            for law in pair:
                yield "joint", case, replace(fine, nz=64, line=64, dt=1/64), law
    if group == "stiffness":
        for m in (1, 4, 16, 64):
            for case in ("wave", "spot"):
                for law in (*pair, "R0") if m == 1 else pair:
                    yield f"m{m}", case, Mesh(32, 16, 16, 1/16, 5, m=m), law


if __name__ == "__main__":
    destination = Path(sys.argv[1])
    destination.mkdir(exist_ok=True)
    for group in sys.argv[2:]:
        for entry in suite(group):
            run(destination, *entry)
