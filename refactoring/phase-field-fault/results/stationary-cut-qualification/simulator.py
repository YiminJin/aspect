"""Run a few public-input cases, retaining every provisional state for replay."""
from pathlib import Path
import subprocess
import sys
import time

here = Path(__file__).resolve().parent
audit = here.parent/"stationary-cut-integration"
benchmark = here.parents[3]/"benchmarks/growing_fault/stationary_cuts"


def run(exe, library, root, n, split, percent=10):
    case = root/(f"N{n}-D{split}" + ("" if percent == 10 else f"-cap{percent}"))
    case.mkdir()
    dt = .5/512/split
    prm = (benchmark/"stationary.prm").read_text()
    for old, new in [("./libstationary_cuts.release.so", f"{library}, {root}/audit/libcut_audit.release.so"),
                     ("fault RSF, shear band loading", "fault RSF, shear band loading, cut audit"),
                     ("repetitions = 16", f"repetitions = {n}"),
                     ("0.0009765625", str(dt)), ("Maximum slip fraction = 0.25", f"Maximum slip fraction = {percent/100}"),
                     ("linear solver = direct", "linear solver = distributed Krylov")]:
        assert old in prm
        prm = prm.replace(old, new)
    (case/"stationary.prm").write_text(prm)
    with (case/"validation").open("w") as f:
        subprocess.run([exe, "--validate", "stationary.prm"], cwd=case, stdout=f, stderr=subprocess.STDOUT, check=True)
    start = time.monotonic()
    with (case/"log").open("w") as f:
        code = subprocess.run([sys.executable, audit/"run.py", "--measure", exe, "stationary.prm"],
                              cwd=case, stdout=f, stderr=subprocess.STDOUT, timeout=1050).returncode
    (case/"elapsed").write_text(str(time.monotonic()-start))
    print(case, code, time.monotonic()-start, flush=True)
    if code:
        raise RuntimeError(case)


if __name__ == "__main__":
    exe, library, root = map(lambda path: Path(path).resolve(), sys.argv[1:4])
    for spec in sys.argv[4:]:
        run(exe, library, root, *map(int, spec.split("/")))
