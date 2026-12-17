"""Replay two retained failures without changing either physical equation."""
from pathlib import Path
import sys

import numpy as np

from verify_history import reconstruct, check_stage, work
from coupled import State, System
from slab import Slab, columns, save, peak


def replay(n):
    folder = Path(__file__).resolve().parent/"failures"
    o = Slab(n)
    with np.load(folder/f"rejected{n}.npz", allow_pickle=False) as data:
        parent = State(**{key[7:]: data[key] if data[key].ndim else data[key].item()
                          for key in data.files if key.startswith("parent_")})
        u, d, f, rd, lower = (data[k] for k in ("u", "d", "f", "rd", "lower"))
        shear, target = data["shear"].item(), data["target"].item()
        rm, independent, _, _, tau, A, _ = o.local(u, d, data["load"].item(), f)
    assert peak(independent-rd) < o.tol
    violation = np.where(d > lower, abs(rd), np.maximum(0., -rd))*o.allowed
    row = np.argmax(violation)
    point = o.N[:, [row]].toarray().ravel().argmax()
    assert violation[row] > .01
    system = System(o, 6)
    release = np.arange(o.nx) == sum(columns(parent.d, o)) if n == 2 else None
    mid, end, _, _ = system.trial(parent, target, shear, release)
    start, middle, final = (reconstruct(o, x) for x in (parent, mid, end))
    checks = []
    for state, before, now, previous in ((mid, start, middle, parent), (end, middle, final, mid)):
        checks.append(check_stage(o, system.N, parent, previous, state, start, before, now,
                                  mid.V, state.time-parent.time))
    _, identity = work(o, parent, mid, end, start, final)
    return dict(n=n, stage="endpoint" if n == 2 else "midpoint", time=parent.time,
                target=target, row=row, phase=d[row], lower=lower[row], residual=rd[row],
                mechanical=peak(rm), point=point, A=A[point], tau=tau[point],
                f=f[point % o.ns], replay_steps=system.corrections,
                row_after=max(r["row"] for r in checks), limit=o.tol,
                compatibility=max(r["inventory"] for r in checks), identity=identity)


if __name__ == "__main__":
    save(Path(sys.argv[1])/"retry.csv", [replay(n) for n in (2, 4)])
