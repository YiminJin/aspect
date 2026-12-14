"""Equilibrate one smooth prescribed shape cycle and a frozen-profile control."""
from pathlib import Path
import sys
from time import perf_counter
import resource

import numpy as np

from balance import shape_leg, surface
from checks import check_step, close, inventory, maximum, save
from mechanics import Mesh, Strip, System, History, beta, initial, gauss, basis


def profile(s, b):
    w = s.mesh.width
    u = s.z/w
    H = s.mesh.compliance(s.z)
    derivative = -6*u*np.maximum(0., 1-u*u)/w**2
    return H*(1+b*u), derivative*(1+b*u)+H*b/w


def section(s, state, b):
    H, gradient = profile(s, b)
    inv = inventory(state.stress, state.a, H, s.I, s.dz)
    mean = {k: s.dx @ v/s.mesh.length for k, v in inv.items()}
    return dict(**mean, surface=s.dz @ surface(H, gradient))


def prescribe(s, law, state, b0, b1):
    if b0 == b1:
        return state, 0., 0., 0.
    H0, H1 = profile(s, b0)[0], profile(s, b1)[0]
    a, XH, Xa = shape_leg(state.a, H0, H1, s.dz, law == "R")
    total = lambda x: s.dz @ x @ s.dx
    return History(state.stress, a, state.U), total(XH), total(Xa), total(abs(Xa))/2


def advance(s, law, parent, time, moving, fixed):
    def b(t):
        return .5*np.sin(np.pi*(t-1))**2 if moving and 1 < t < 2 else 0.

    dt = s.mesh.dt
    start, mid, end = b(time-dt), b(time-s.h), b(time)
    before = section(s, parent, start)
    old, H0, a0, flow0 = prescribe(s, law, parent, start, mid)
    s.H = profile(s, mid)[0]
    close("constant I", s.dz @ s.H, s.I)
    s.chi = s.H/s.I
    system = fixed
    if mid:
        system = System(s, law)
        system.factor()
    wall, force = s.loading("wave")
    amplitude = np.sin(np.pi*(time-s.h)/2)**2
    sol, st, residual = system.solve(old, wall*amplitude, force*amplitude)
    work, errors, _, _, data = check_step(system, "wave", old, sol, st, residual, force, amplitude)
    result, H1, a1, flow1 = prescribe(s, law, st.end, mid, end)
    after = section(s, result, end)
    length = s.mesh.length
    XH, Xa = H0+H1, a0+a1
    reaction = st.stress[3]-data["traction"]-beta*st.speed
    constraint = dt*s.dz @ (reaction*st.q) @ s.dx
    defect = (work["external"]+work["pressure_work"]-work["viscous"]-work["relaxation"]
              -work["friction"]-constraint-XH-Xa
              -length*(after["Ec"]+after["Eb"]-before["Ec"]-before["Eb"]))
    close("complete balance", defect, 0.)
    close("zero net exchange", Xa, 0.)
    close("physical rows", max(errors.values()), 0.)
    # Report energy per unit *line area* for comparison with Stage 2.
    work = {k: v/length for k, v in work.items() if k not in ("bulk", "cohesive")}
    row = dict(time=time, b=end, Eb0=before["Eb"], Ec0=before["Ec"], surface0=before["surface"],
               **after, **work, XH=XH/length, Xa=Xa/length, transfer=(flow0+flow1)/length,
               reaction=constraint/length, defect=defect/length, physical=errors["physical"],
               constitutive=errors["constitutive"], point=errors["point_Pa"],
               Vint_projection=maximum(data["Vint"]-st.speed), qmin=st.q.min(), qmax=st.q.max())
    return result, st.V, row


def solve(out, name, law, nx, steps, order):
    started = perf_counter()
    s = Strip(Mesh(nx, nx//2, nx//2, 1/steps, order))
    fixed = System(s, law)
    fixed.factor()
    state = initial(s, "wave", law)
    prefix = []
    for i in range(1, steps+1):
        state, _, row = advance(s, law, state, i/steps, False, fixed)
        prefix.append(row)
    assert prefix[-1]["Ec"] > 0
    x, dx = gauss(np.linspace(0., 8., 33), 2)
    line = basis(x, 0., 8., s.mesh.line, 1, True)
    for moving in (False, True):
        parent = state
        rows = []
        speeds = []
        for i in range(steps+1, 2*steps+1):
            parent, V, row = advance(s, law, parent, i/steps, moving, fixed)
            speeds.append(line @ V)
            rows.append(row)
        label = "cycle" if moving else "fixed"
        stem = f"{name}-{law}-{label}"
        save(out/f"{stem}.csv", prefix+rows)
        # Average adjacent midpoint speeds about 1.5 s. Slip integrates
        # all midpoint values from 1 to 2 s.
        speed = np.mean(speeds[steps//2-1:steps//2+1], axis=0)
        np.savez(out/f"{stem}.npz", speed=speed, slip=np.mean(speeds, axis=0), dx=dx)
    print(name, law, nx, steps, order, round(perf_counter()-started, 2),
          resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, flush=True)


suite = {"coarse": (16, 32, 5), "central": (32, 32, 5), "fine": (64, 32, 5),
         "dt16": (32, 16, 5), "dt64": (32, 64, 5), "q3": (32, 32, 3), "q7": (32, 32, 7)}


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[2:] or suite:
        for law in ("L", "R"):
            solve(out, name, law, *suite[name])
