"""Three nested refinements from one and the same coarse ramp pair. Reuse 20C.10 A."""
from time import process_time, perf_counter
import resource

import numpy as np

from controls import Frozen, FixedSystem, block
from fork import open_fork
from hold_fe import ActivationPlane, peak, trace, write
from sources import hold, root


def measure(o, start, history, j):
    old = start[0][1]
    keys = history["keys"]
    use = abs(o.rays.foot[keys]) > 1.5
    ds = o.ds[keys[use]]
    fresh = history["slip"][j]-old.slip[keys]
    loss = history["friction"][j]+history["radiation"][j]-start[3][:, keys].sum(axis=0)
    return {"mean_nm": 1.e9*(ds@fresh[use])/ds.sum(), "peak": peak(history["V"][j, use]),
            "loss": ds@loss[use], "reverse": (history["V"][j, use] < 0).sum()}


def check(o):
    start = open_fork(o, "coarse")
    old = start[0][1]
    fixed = FixedSystem(o, old)
    report = []
    for level in range(4):
        folder = hold/"data/cornerWindow"/f"even{level}"
        with np.load(folder/"start.npz") as original, np.load(hold/"data/coarse/01/start.npz") as parent:
            for name in original:
                assert np.array_equal(original[name], parent[name])
        times = np.loadtxt(folder/"targets.txt").tolist()
        if level == 0:
            path = root/"B/coarse/01"
            reference = trace(root/"A/coarse")
            anchor = reference["time"]
        else:
            assert np.array_equal(times, prev[0]["time"])
            path = root/"subdivide"/str(level)
            if not (path/"complete").exists():
                block(o, path, "B", start, times, (), old, Frozen(fixed))
        a, b = trace(folder), trace(path)
        assert np.array_equal(a["keys"], b["keys"])
        assert np.array_equal(a["keys"], np.flatnonzero(old.theta))
        assert np.array_equal(a["time"], b["time"][:len(a["time"])])
        if level == 0:
            for name in ("V", "f", "slip", "theta", "friction", "radiation"):
                assert np.array_equal(reference[name], a[name])
        for t in anchor:
            j = np.searchsorted(a["time"], t)
            assert a["time"][j] == t
            row = dict(level=level, pairs=len(times), seconds=t)
            for m, now in enumerate((a,b)):
                suffix = "AB"[m]
                row.update({k+"_"+suffix: v for k, v in measure(o, start, now, j).items()})
                if level:
                    i = np.searchsorted(prev[m]["time"], t)
                    assert prev[m]["time"][i] == t
                    for key in ("V", "f", "slip"):
                        row[key+"_gap_"+suffix] = peak(now[key][j]-prev[m][key][i])
            for key in ("mean_nm", "peak", "loss"):
                row[key+"_difference"] = row[key+"_A"]-row[key+"_B"]
            report.append(row)
        prev = (a, b)
        print(level, report[-1])
        write(root/"corner.csv", report)


if __name__ == "__main__":
    then, cpu = perf_counter(), process_time()
    check(ActivationPlane())
    print("Window", perf_counter()-then, process_time()-cpu, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
