"""Run independent nominal-grid controls sequentially on one numerical worker."""
import itertools
import sys
import traceback

from fe_stream import ActivationPlane, base, root
from switch_pilot import pilot
from rollback import calculate
from time_paths import reference


def run(o, source, grid, method):
    n, place = int(grid[:-1]), grid[-1]
    if method == "old":
        name = source+"_old"+grid
        task = lambda: pilot(o, source, n, place)
    elif method == "fine":
        name = source+"_"+place+str(n)
        task = lambda: reference(o, source, place+str(n))
    else:
        name = "_".join([source, grid, method])
        task = lambda: calculate(o, name)
    if (base/name/"done.csv").exists():
        print("Finished earlier", name, flush=True)
        return True
    if (base/name).exists():
        print("Incomplete", name, flush=True)
        return False
    try:
        task()
        return True
    except Exception:
        traceback.print_exc()
        print("Failed", name, flush=True)
        (root/"logs"/(name+".failure")).write_text(traceback.format_exc())
        return False


if __name__ == "__main__":
    sources, grids, methods = sys.argv[1:]
    plane = ActivationPlane()
    failures = 0
    for g, m, s in itertools.product(grids.split(","), methods.split(","), sources.split(",")):
        failures += not run(plane, s, g, m)
    if failures:
        raise SystemExit(f"{failures} incomplete paths")
