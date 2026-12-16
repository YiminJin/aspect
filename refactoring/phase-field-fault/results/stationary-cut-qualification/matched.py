"""Measure errors only at coincident endpoints, including adaptive steps."""
from pathlib import Path
import sys
import numpy as np
from study import here, ref, Square, probes, run, D, serial, peak


def compare(base, fine, key, reference, data):
    index = np.searchsorted(fine[:, 0], base[:, 0])
    match = fine[index]
    assert np.array_equal(match[:, 0], base[:, 0])
    err = abs(base-match)
    data["time"].append(dict(**key, steps=len(base), reference=reference, substeps=len(fine),
                             final_work=base[-1, 1], fine_work=fine[-1, 1],
                             final_slip=base[-1, 2], fine_slip=fine[-1, 2],
                             final_age=base[-1, 3], fine_age=fine[-1, 3],
                             max_work=peak(err[:, 1]), max_slip=peak(err[:, 2]),
                             max_age=peak(err[:, 3]), max_rate=peak(err[:, 4]),
                             probe_slip=peak(err[:, 6:19]), probe_age=peak(err[:, 19:32]),
                             probe_rate=peak(err[:, 32:])))
    for row, other in zip(base, match):
        t = row[0]/D
        if t*4 == round(t*4) or abs(t-8) < .1 or not key["clock"].isdigit():
            data["trace"].append(dict(**key, t_D=t, work=row[1], slip_um=row[2], min_age_s=row[3],
                                      rate_um_s=row[4], ref_work=other[1], ref_slip_um=other[2],
                                      ref_age_s=other[3], ref_rate_um_s=other[4]))


def matched(root):
    data = {name: [] for name in ("runs", "probes", "phases", "time", "trace")}
    for n, order, limit in [(16, 8, 128), (32, 4, 64)]:
        folder = root/f"{n}q{order}"
        fine = np.load(folder/f"{limit}.npy")
        split = limit
        while (folder/f"{split}.npy").exists():
            key = dict(n=n, order=order, clock=str(split))
            compare(np.load(folder/f"{split}.npy"), fine, key, limit, data)
            split //= 2
    m = Square(16, 8, probes)
    for name in ("serial", "N16-D1", "N16-D4"):
        times = serial() if name == "serial" else np.loadtxt(root/name/"output-stationary-cuts/band.txt")[:, 1]
        key = dict(n=16, order=8, clock=name)
        if name == "serial":
            base = np.load(root/"16q8/serial.npy")
        else:
            base = run(m, times, key, data)
        # Subdivide every accepted interval independently. No interpolation
        # across a load knot and no further controller decisions.
        fine_times = np.concatenate([np.linspace(a, b, int(np.ceil(128*(b-a)/D))+1)[1:]
                                     for a, b in zip(np.r_[0, times[:-1]], times)])
        fine = run(m, fine_times, dict(key, clock=name+"-fine"), data)
        compare(base, fine, key, "nested128", data)
    for name, rows in data.items():
        ref.table(root/f"{name}.csv", rows)


if __name__ == "__main__":
    matched(Path(sys.argv[1]))
