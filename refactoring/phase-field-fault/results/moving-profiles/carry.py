"""B1. Exact material shifts and translating-mesh equilibrium."""
from pathlib import Path
import sys

import numpy as np

from balance import phase, surface
from mechanics import History, Mesh, Strip, System
from checks import check_step, close, inventory, maximum, save


def translate(plane, dx, dz):
    nz, nx = plane.shape
    k = np.fft.fftfreq(nx, 8/nx)*dx+np.fft.fftfreq(nz, 2/nz)[:, None]*dz
    return np.fft.ifft2(np.fft.fft2(plane)*np.exp(-2j*np.pi*k)).real


def fields(x, z, perturb):
    H = 2+np.cos(np.pi*z)
    U = .02+.003*np.cos(np.pi*x/4)
    a = H/4*U+perturb*.001*np.sin(np.pi*z)
    slip = .01*np.sin(np.pi*x/4)
    return dict(H=H, phase=phase(H), a=a, tau=.3+.02*np.cos(np.pi*z)*np.sin(np.pi*x/4),
                label_cos=np.cos(np.pi*x/4), label_sin=np.sin(np.pi*x/4),
                normal=np.sin(np.pi*z), signed=slip, absolute=.02+slip/2)


def rigid(perturb):
    # Odd grids have no unpaired Nyquist mode. Shift phase independently.
    x, z = np.meshgrid(np.arange(41)*8/41, np.arange(51)*2/51-1)
    start = fields(x, z, perturb)
    data = start
    dz = np.full(len(z), 2/len(z))
    rows = []
    for name, direction in (("zero", 0), ("forward", 1), ("reverse", -1)):
        dx, offset = direction*.137, direction*.063
        data = {key: translate(a, dx, offset) for key, a in data.items()}
        shifted = name == "forward"
        exact = fields(x-.137*shifted, z-.063*shifted, perturb)
        for key in exact:
            close(key, data[key], exact[key])
        pulled = {key: translate(a, -.137*shifted, -.063*shifted) for key, a in data.items()}
        for key in start:
            close("parcel "+key, pulled[key], start[key])
        # Normal from signed level set at the moving trace, positive z.
        trace = translate(data["normal"], 0, -.063*shifted)
        slope = (trace[26]-trace[24])/(2*dz[0])
        assert np.all(slope > 0)
        H = data["H"][:, 0]
        stress = np.zeros((4, *x.shape))
        stress[3] = data["tau"]
        inv = inventory(stress, data["a"], H, dz @ H, dz)
        close("U", inv["U"], .02+.003*exact["label_cos"][0])
        fracture = dz @ surface(H, -np.pi*np.sin(np.pi*(z[:, 0]-.063*shifted)))
        totals = {key: value.mean() for key, value in inv.items()}
        for key in ("signed", "absolute"):
            totals[key] = dz @ data[key].mean(axis=1)
        totals.update(total=totals["Eb"]+totals["Ec"], surface=fracture)
        if perturb:
            assert totals["excess"] > 1.e-6  # projecting to chi U fails
        else:
            close("compatible", totals["excess"], 0.)
        if rows:
            for key, value in totals.items():
                close(key, value, rows[0][key])
        rows.append(dict(perturb=perturb, leg=name, dx=dx, dz=offset,
                         point=max(maximum(data[k]-v) for k, v in exact.items()),
                         pullback=max(maximum(pulled[k]-v) for k, v in start.items()), **totals))
    return rows


def coupled(law, perturb):
    s = Strip(Mesh(dt=1/16))
    system = System(s, law)
    system.factor()
    wall, force = s.loading("wave")
    U = .02*np.ones(s.mesh.line)
    stress = np.zeros((4, len(s.z), len(s.x)))
    stress[3] = .30+.02*np.sin(np.pi*s.x/4)
    a = s.chi[:, None]*(s.line @ U)+perturb*.001*(s.z*s.H)[:, None]
    initial = History(stress, a, U)
    rows = []
    reference = []
    for drift in (0., .137):
        state = initial
        slip = np.zeros_like(a)
        absolute = np.zeros_like(a)
        for step in range(1, 5):
            mid = (step-.5)*s.mesh.dt
            # Both walls, mesh, line and history labels drift together.
            shifted = wall.copy()
            shifted[np.r_[s.top, s.bottom]] += drift
            sol, st, res = system.solve(state, shifted, force)
            ledger, error, before, after, _ = check_step(system, "wave", state, sol, st, res, force, 1.)
            state = st.end
            slip += s.mesh.dt*st.q
            absolute += s.mesh.dt*abs(st.q)
            local = [state.a, state.stress, st.V, slip.copy(), absolute.copy(), *after.values()]
            if not drift:
                reference.append(local)
            defect = max(maximum(u-v) for u, v in zip(local, reference[step-1]))
            close("moving mesh", defect, 0.)
            rows.append(dict(law=law, perturb=perturb, drift=drift, mid=mid, parcel=defect,
                             Eb0=s.dx @ before["Eb"], Ec0=s.dx @ before["Ec"],
                             Eb1=s.dx @ after["Eb"], Ec1=s.dx @ after["Ec"],
                             physical=error["physical"], defect=error["energy"], **ledger))
    return rows


if __name__ == "__main__":
    out = Path(sys.argv[1])
    save(out/"rigid.csv", rigid(0)+rigid(1))
    save(out/"drift.csv", coupled("L", 0)+coupled("L", 1)+coupled("R", 0))
