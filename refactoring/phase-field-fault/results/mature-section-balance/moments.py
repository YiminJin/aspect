"""Apply the mixed-row checks to saved data, including a disposable damping error."""
import contextlib
import io
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

sys.path.insert(0, "benchmarks/fixed_fault/coupled_newton")
from check import check_bound_release
from check_prescribed import check_frames

root = Path(sys.argv[1])
mixed = root/"prescribed"
report = io.StringIO()
with contextlib.redirect_stdout(report):
    for case, ranks in (("newton", 1), ("newton-two", 2), ("log-age", 1), ("picard", 1), ("retried", 1)):
        check_frames(mixed/case/"output", ranks, [0, 1, 2], log_age=case=="log-age")
    check_frames(mixed/"continued/output", 1, [2], checkpoint=mixed/"newton/output")
    for ranks in (1, 2):
        check_bound_release(root/f"newton/bound-release-{ranks}/output", ranks)
lines = report.getvalue().splitlines()
for key, count in (("max defects", 3), ("h=1e-05", 2), ("h=3e-06", 2), ("h=1e-06", 2)):
    values = [[float(v) for v in line.split()[-count:]] for line in lines if key in line]
    print(key, len(values), np.max(values, axis=0))

with tempfile.TemporaryDirectory() as work:
    tmp = Path(work)/"double-damping"
    shutil.copytree(mixed/"newton/output", tmp)
    # Subtract eta V once more from the published shear. In the mixed
    # fixture eta = 1 Pa s/m, so the spurious Q1 field is exactly -V.
    file = tmp/"tractions-1.csv"
    rates = np.genfromtxt(tmp/"material-1-surface-0.csv", names=True, delimiter=",")["V_m_s"]
    data = np.genfromtxt(file, skip_header=1, delimiter=",")
    data[:, 3] -= rates
    np.savetxt(file, data, header=file.read_text().splitlines()[0], comments="", delimiter=",")
    try:
        with contextlib.redirect_stdout(report):
            check_frames(tmp, 1, [0, 1, 2])
    except AssertionError as error:
        assert "Mechanical shear moments (Pa m) at step 1" in str(error)
        print(error)
    else:
        raise RuntimeError("Double damping went undetected")
