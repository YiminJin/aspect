"""Check both sides of each new release against independent moments and energy differences."""
from pathlib import Path
import resource
import sys
import time

import numpy as np
from scipy.sparse.linalg import splu

from native import Case, history, table, save, prior, read, G
sys.path.insert(0, str(prior))
from checks import variations
from diagnose import exact_row
from slab import magnitude


def refine_contact(root, key, step, side):
    """Probe the cancellation at entry in an entirely virgin test cell."""
    case = Case.parse(key)
    o = case.plane()
    folder = history(root, case)
    row, = (r for r in table(folder/"rows.csv") if int(r["step"]) == step and r["side"] == side)
    file = f"step{step:04d}" if side == "lo" else f"high{step}"
    state = read(folder/(file+".npz"))[1]
    index = int(row["row"])
    parts = exact_row(o, state, index)
    phi = o.N@state.d
    test = o.N[:, [index]].toarray().ravel()
    assert not phi[test > 0].any()
    H = magnitude*phi*(1+phi)/(1-phi)**2
    fraction = H/(1+H)
    strain = o.B@state.u+np.tile((state.shear-state.f)/G, len(phi)//o.ns)
    residual = o.K@state.u-o.B.T@(o.w*fraction*strain)
    # For a positive phase perturbation h, delta is the exact change
    # of H/(1+H). Hold the wall and section multipliers fixed. The
    # second term in release re-equilibrates both mixed fields.
    previous = None
    for h in 1.e-6/2.**np.arange(8):
        d = h*test
        delta = magnitude*d*(1+d)/((1-d)**2+magnitude*d*(1+d))
        matrix = o.K-o.B.T@o.B.multiply(np.asarray(o.w*(fraction+delta), float)[:, None])
        load = o.B.T@(o.w*delta*strain)-residual
        du = splu(matrix.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=.001).solve(
            np.asarray(load, float))
        release = G/2*((o.w*delta)@(strain**2)+load@du)
        slope = parts["surface"]+.5*h*o.L[index, index]-release/h
        if previous is not None:
            extrapolation = 2*slope-previous
            if h == 5.e-7:
                assert abs(extrapolation-float(row["fd"])) < .01*o.tol
            yield dict(case=key, step=step, side=side, h=h, raw=row["raw"], **parts,
                       fd=extrapolation, error=abs(extrapolation-parts["exact"]))
        previous = slope


def verify(root):
    for file in sorted((root/"checks").glob("*/audit.csv")):
        audit, = table(file)
        if audit["origin"] != "18E":
            continue
        case = Case.parse(file.parent.name)
        folder = history(root, case)
        start_cpu, start_wall = time.process_time(), time.perf_counter()
        if (file.parent/"entry_cost.csv").exists():
            continue
        rows = list(variations(folder, case))
        cost, = table(folder/"cost.csv")
        assert len(rows) == 2*int(float(cost["entries"]))
        assert sum(r["born"] for r in rows) == 16*int(audit["births"])
        save(folder/"rows.csv", rows)
        measurements = dict(cpu=time.process_time()-start_cpu, wall=time.perf_counter()-start_wall,
                            peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        save(file.parent/"entry_cost.csv", [measurements])
        print(case.name, len(rows), measurements, flush=True)


if __name__ == "__main__":
    assert __debug__
    root = Path(sys.argv[1])
    if sys.argv[2:] == ["contact"]:
        tests = (("8-3-82-6-1-6-6", 127, "lo"), ("8-3-82-6-1-12-8", 364, "hi"))
        save(root/"data/contact.csv", [r for args in tests for r in refine_contact(root, *args)])
    else:
        verify(root)
