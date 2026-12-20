"""Resolve all movement disagreements and large positive-margin ratios on the two best ramps."""
import numpy as np

from fe_stream import root, write
from signals import block, clocks


def compare(left, right):
    for knot in range(1, 101):
        a, b = block(left, knot, True), block(right, knot, True)
        p, q = clocks(a.t, b.t)
        common, u, v = np.intersect1d(a.indices, b.indices, return_indices=True)
        for i, j in zip(p, q):
            move, other = np.unpackbits(a.signs[i, 0]), np.unpackbits(b.signs[j, 0])
            mask = move != other
            assert np.all(np.isin(np.flatnonzero(mask), common))
            r, s = a.R[i, u], b.R[j, v]
            minimum = np.minimum(r, s)
            both = (move[common] == 0) & (other[common] == 0)
            fraction = np.divide(abs(r-s), minimum, out=np.zeros_like(r), where=both & (minimum > 0))
            for k in np.flatnonzero(mask[common] | (fraction >= .5)):
                row = common[k]
                yield dict(run=left, other=right, knot=knot, row=row, time=a.t[i], stage=i%2,
                           peer_stage=j%2, R=r[k], S=s[k], ratio=fraction[k],
                           move=move[row], other_move=other[row],
                           damage=a.d[i, u[k]], other_damage=b.d[j, v[k]],
                           change=abs(a.d[i, u[k]]-b.d[j, v[k]]))


if __name__ == "__main__":
    results = list(compare("i256", "i512"))
    for key in ("ratio", "change"):
        print(max(results, key=lambda r:r[key]))
    write(root/"loading_rows.csv.gz", results)
