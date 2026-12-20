"""Classify loading discrepancies locally and at the clock where a step is chosen."""

import numpy as np

from fe_stream import established, root, work, write
from signals import block, ceiling, clocks

pairs = ("grade-offset", "grade-r64", "offset-r64", "r16-r32", "r32-r64", "r64-i128",
         "i128-i256", "i128-i512", "i256-i512")


def category(speed, scale):
    value = np.zeros(speed.shape, int)
    value[speed > 1.e-8] = 1
    value[speed > 1.e-8+1.e-5*scale] = 2
    value[speed > 1.e-8+1.e-4*scale] = 3
    return value


def measure(pair):
    left, right = pair.split("-")
    result = []
    a_total = b_total = None
    for k in range(1, 101):
        a, b = block(left, k, True, a_total), block(right, k, True, b_total)
        a_total, b_total = a.ledger[-1], b.ledger[-1]
        p, q = clocks(a.t, b.t)
        x, y = a.x[p], b.x[q]
        old, new = x[:, 6], y[:, 6]
        scale = np.maximum(abs(old), abs(new))
        gap = abs(old-new)
        kinds = category(gap, scale)
        ledger = abs(a.ledger[p]-b.ledger[q])
        field = abs(x-y)
        vmax, wmax = abs(old).max(axis=1), abs(new).max(axis=1)
        idx, other = abs(old).argmax(axis=1), abs(new).argmax(axis=1)
        different = idx != other
        tied = np.isin(idx, (31, 32)) & np.isin(other, (31, 32))
        first = np.array([ceiling(v) for v in vmax])
        second = np.array([ceiling(v) for v in wmax])
        proposed = np.array([r["dt"] for r in a.rows])[p]
        for scope, used in (("point", kinds), ("clock", kinds.max(axis=1))):
            for tag in np.unique(used):
                where = used == tag
                mask = where if scope == "point" else np.broadcast_to(where[:, None], scale.shape)
                force = np.where(mask, field[:, 5], -1.)
                i, j = np.unravel_index(force.argmax(), force.shape)
                ids = mask.any(axis=1)
                r = dict(run=left, other=right, level=tag, scope=scope, knot=k,
                         observations=where.sum(), clocks=ids.sum(), slow=(scale[mask] <= 1.e-4).sum(),
                         reversal=(old[mask]*new[mask] < 0).sum(), force=force[i, j], time=a.t[p[i]],
                         key=established[j], excess=(force > 822).sum(), change=different[ids].sum(),
                         untied=(different & ~tied)[ids].sum(), ceiling=abs(first/second-1)[ids].max(),
                         veto=((proposed > first) != (proposed > second))[ids].sum(),
                         peak_gap=abs(vmax-wmax)[ids].max(), damage_sign=(
                             a.signs[p[ids], 0] != b.signs[q[ids], 0]).any(axis=1).sum(),
                         **dict(zip(work, ledger[ids].max(axis=0))))
                for index, label in ((2, "slip"), (3, "theta"), (4, "travel"), (6, "speed")):
                    r[label] = field[:, index][mask].max()
                result.append(r)
    return result


if __name__ == "__main__":
    output = []
    for pair in pairs:
        for r in measure(pair):
            output.append(r)
        print(pair, len(output), flush=True)
    write(root/"rate_budget.csv.gz", output)
