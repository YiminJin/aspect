"""Higher resolution on complete influential intervals and a second selective check."""
import sys
import numpy as np

from fe_stream import ActivationPlane, load_ramp, read, root, write


def allocation(level):
    """Monitor the path on preceding independent levels, including the early switches."""
    full = np.full(100, level)
    full[:23] = 1
    if level <= 256:
        return full
    marked = np.zeros(100, bool)
    for name in ("r16-r32", "r32-r64"):
        for row in read(root/(name+"_samples.csv.gz")):
            i = int(row["knot"])-1
            if (float(row["mixed"]) > .5 or float(row["force"]) > 100
                    or float(row["speed"]) > 1.e-5 or int(row["status"])):
                marked[i] = True
    count = np.maximum(full//4, 1)
    count[marked] = level
    return np.maximum(count, np.r_[count[1:]//2, 0])


if __name__ == "__main__":
    level = int(sys.argv[1])
    name = f"i{level}"
    n = allocation(level)
    print("Pairs", sum(n), "pieces", n, flush=True)
    write(root/(name+"_grid.csv"), [dict(knot=k+1, count=x) for k, x in enumerate(n)])
    load_ramp(ActivationPlane(), name, n)
