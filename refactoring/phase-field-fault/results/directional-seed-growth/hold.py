"""Fixed material plane. Restart and extend the private Stage 18B calculation."""
from pathlib import Path
import sys
import numpy as np

here = Path(__file__).resolve().parent
baseline = here.parent/"finite-seed-entry"
sys.path.insert(0, str(baseline))
from slab import Slab, columns, peak, save, ell, G, surface_rows, wide
from coupled import State, System, Dc
from entry import bracket, minimum, same
sys.path.insert(0, str(baseline))
from run import read, store
from verify_history import reconstruct, check_stage, work, argument, samples, table


def restore(o, folder):
    """Check prior commitment against the tracked archive, including both fields."""
    name = folder.name
    files = sorted(folder.glob("step*.npz"))
    row, = [t for t in table(baseline/"data/checks.csv") if t["case"] == name]
    assert len(files) == int(row["steps"])
    state = read(files[-1])[1]
    assert abs(state.time-16.e-6) < 1.e-17
    reference, = [t for t in table(baseline/"data/samples.csv")
                  if t["case"] == name and float(t["us"]) == 16]
    terms = reconstruct(o, state)
    data = samples(o, state, terms, {}, reconstruct(o, State.initial(o))["fracture"])
    for key, value in data.items():
        if value == "":
            assert reference[key] == ""
        else:
            assert np.isclose(value, float(reference[key]), atol=1.e-30, rtol=1.e-12), key
    assert peak(o.integral(terms["A"])-state.slip) < 1.e-15
    assert np.array_equal(np.repeat(columns(state.d, o), 8), np.isfinite(state.birth))
    return state


class Plane(Slab):
    """Change only the obstacle shape and how the same surface row is summed."""
    def __init__(self, n, shift=0, width=6, height=4, half_length=0):
        self.length = half_length
        super().__init__(n, shift, width, height)

    def obstacle(self):
        if not self.length:
            return super().obstacle()
        s = (np.arange(self.nx)[:, None]+np.arange(3)/2)*self.x.h
        r = (np.arange(self.ny)[:, None]+np.arange(3)/2)*self.y.h
        tip = np.maximum(0., s-self.length*ell)
        radius2 = (r[:, None, :, None]**2+tip[None, :, None, :]**2)/(1.25*ell)**2
        return (.2*np.maximum(1-radius2, 0.)**2).astype(wide).ravel()

    def variation(self, d):
        return surface_rows(self, d)


def audit(o, system, old, start, mid, end):
    middle, final = reconstruct(o, mid), reconstruct(o, end)
    dt = end.time-old.time
    assert np.array_equal(mid.birth, end.birth)
    checks = []
    for state, before, fields, prev, h in ((mid, start, middle, old, dt/2),
                                           (end, middle, final, mid, dt)):
        check = check_stage(o, system.N, old, prev, state, start, before, fields, mid.V, h)
        assert check["wall_phase"] == 0
        checks.append(check)
    energy, identity = work(o, old, mid, end, start, final)
    assert old.shear != end.shear or energy["wall"] == 0
    return checks, dict(**energy, identity=identity), final
