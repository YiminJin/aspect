"""Short FE replay of an interior loading failure and both disputed stop controls."""
from pathlib import Path
import numpy as np

from fe_stream import (ActivationPlane, Unpredicted, knots, peak, refine, restore, tips)
from pair_retry import run
from audit_tr import check_pair, recover


def loading(o):
    endpoints = []
    for n in (16, 32):
        path = Path(__file__).resolve().parent/"data/replay"/f"r{n}.npz"
        previous, pending = restore(path, o)
        old = previous[1]
        assert not len(pending) and old.time == knots[84]
        solver = Unpredicted(o)
        for t in list(refine(old.time, knots[85], n))[:n//16]:
            pair = solver.trial(old, t, [])
            checks = list(check_pair(o, old, pair, recover(o, old)))
            assert len(checks) == 2
            old = pair[1]
        endpoints.append(pair)
    a, b = endpoints
    assert a[1].time == b[1].time
    f = abs(a[1].f-b[1].f)
    status = ((a[1].d > a[0].d) != (b[1].d > b[0].d))
    print("Loading", a[1].time, "force error (Pa)", float(max(f)), "key", f.argmax(),
          "motion differences", np.flatnonzero(status))
    assert f.argmax() == 1154 and abs(max(f)-2330.9287973) < .001 and status.sum() == 4
    assert abs(peak(a[1].V-b[1].V)-.0001244955654) < 1.e-10


if __name__ == "__main__":
    plane = ActivationPlane()
    loading(plane)
    for source in ("pending", "r8"):
        rows = run(plane, source, compact=True)
        for row in tips[::2]:
            old, fine = [r for r in rows if r["row"] == row]
            assert old["g"] == fine["g"] and old["end"] == fine["end"]
            assert old["kkt"] < 1 and fine["kkt"] < 1
            assert (old["dg"] == 0) == (source == "r8")
            assert fine["dg"] > 1.e-36 and fine["Rg"] > 0
            if source == "r8":
                assert fine["Rg"] > 9*old["Rg"]
            else:
                assert abs(old["Rg"]) < 2.4e-13
