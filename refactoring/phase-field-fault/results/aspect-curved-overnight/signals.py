"""Shared physical-time, signal and ledger comparisons. No interpolation."""
from types import SimpleNamespace
import numpy as np

from fe_stream import (base, Dc, alpha, work, wide, read, established, fields, keys, peak)

all_keys = np.arange(1056, 1316)
new = np.isin(all_keys, keys)


def clocks(t, other):
    i = np.minimum(np.searchsorted(other, t), len(other)-1)
    j = np.maximum(0, i-1)
    q = np.where(abs(t-other[i]) < abs(t-other[j]), i, j)
    p = np.flatnonzero(abs(t-other[q]) <= 4*np.spacing(t))
    assert len(np.unique(q[p])) == len(p)
    return p, q[p]


def mismatch(a, b, indices=established):
    """Local thresholds use each section's own larger speed."""
    scores = {}
    absolute = abs(a-b)
    for key, delta in zip(fields, absolute):
        k = delta.argmax()
        scores[key] = delta[k]
        if key in ("speed", "theta", "force"):
            scores[key+"_key"] = indices[k]
    scale = np.maximum(abs(a[-1]), abs(b[-1]))
    old = (indices >= 1154) & (indices <= 1217)
    for label, eps in (("mixed", 1.e-4), ("tight", 1.e-5)):
        usage = absolute[-1]/(1.e-8+eps*scale*old)
        k = usage.argmax()
        scores[label] = usage[k]
        scores[label+"_key"] = indices[k]
        scores[label+"_scale"] = scale[k]
    slow = old & (scale <= 1.e-4)
    scores.update(slow=absolute[-1, slow].max(initial=0.), nslow=slow.sum(),
                  opposite=np.sum(a[-1]*b[-1] < 0),
                  new_V=absolute[-1, ~old].max(initial=0.), new_f=absolute[-2, ~old].max(initial=0.),
                  limiting=indices[abs(a[-1]).argmax()], peer=indices[abs(b[-1]).argmax()],
                  peak_change=abs(a[-1]).max()-abs(b[-1]).max())
    return scores


def ceiling(v):
    return float(.43*Dc/(alpha*v)) if v else np.inf


def ledger(rows, initial):
    # Both g and e are measured from n. Only e enters the next pair.
    values = np.array([[r[k] for k in work] for r in rows], wide)
    prior = np.r_[initial[None, :], initial+np.cumsum(values[1:-1:2], axis=0)]
    return values+np.repeat(prior, 2, axis=0)


def numbers(path):
    # The FE clock is binary64. Parsing its decimal through extended
    # precision can round twice and move a requested time by one ulp.
    return [{k:(float(v) if k == "time" else wide(v))
             for k, v in r.items() if v and k not in ("run", "kind", "source", "label")}
            for r in read(path)]


def block(name, n, ramp=False, initial=None):
    folder = base/name
    code = "obs" if ramp else "block"
    rows = numbers(folder/(("log" if ramp else "rows")+f"{n:03}.csv.gz"))
    with np.load(folder/f"{code}{n:03}.npz") as z:
        x = SimpleNamespace(**{k:z[k] for k in z.files})
    extra = folder.parent.parent/"rows"/name/f"bins{n:03}.npz"
    if not hasattr(x, "bins") and extra.is_file():
        with np.load(extra) as saved:
            x.bins = saved["bins"]
    x.rows = rows
    x.t = np.array([r["time"] for r in rows], float)
    x.ledger = ledger(rows, np.zeros(len(work), wide) if initial is None else initial)
    assert len(x.t) == len(x.x) == len(x.signs)
    if "probe" in rows[0]:
        assert np.all(np.diff(x.t[1::2]) > 0) and np.all(x.t[::2] < x.t[1::2])
    else:
        assert np.all(np.diff(x.t) > 0)
    return x


def phase_changes(r, previous, sample, name):
    out = []
    movement = sample.signs[:, 0]
    flags = np.r_[previous[None, :], movement[:-1]] ^ movement
    for i in np.flatnonzero(flags.any(axis=1)):
        for j in np.flatnonzero(np.unpackbits(flags[i])):
            loc = np.searchsorted(sample.indices, j)
            stored = loc < len(sample.indices) and sample.indices[loc] == j
            out.append(dict(run=name, knot=r, row=j, time=sample.t[i], stage=i%2,
                            move=np.unpackbits(movement[i])[j], step=sample.rows[i]["step"],
                            damage=sample.d[i, loc] if stored else 0.,
                            reaction=sample.R[i, loc] if stored else ""))
    return out


def peak_values(samples):
    return np.array([abs(samples[stage::2]).max(axis=0) for stage in (0, 1)])


def compare_rows(a, b, i, j):
    """All row masks and the intersection of retained near-active reaction stencils."""
    movement = np.unpackbits(a.signs[i, 0] ^ b.signs[j, 0])
    sign = np.unpackbits(a.signs[i, 1] ^ b.signs[j, 1])
    active = np.unpackbits(a.signs[i, 2] ^ b.signs[j, 2])
    common, p, q = np.intersect1d(a.indices, b.indices, return_indices=True)
    left = np.unpackbits(a.signs[i, 0])[common]
    right = np.unpackbits(b.signs[j, 0])[common]
    x, y = a.R[i, p], b.R[j, q]
    held = (left == 0) & (right == 0) & (np.minimum(x, y) > 0)
    R = abs(x-y)
    m = np.zeros(len(common))
    m[held] = R[held]/np.minimum(x[held], y[held])
    d = np.union1d(a.indices, b.indices)
    delta = np.zeros(len(d), wide)
    delta[np.searchsorted(d, a.indices)] = a.d[i]
    delta[np.searchsorted(d, b.indices)] -= b.d[j]
    return dict(status=movement.sum(), first_mismatch=movement.argmax() if movement.any() else -1,
                reaction_sign=sign.sum(), positive=active.sum(), damage=peak(delta), retained=len(common),
                reaction=peak(R), row=common[R.argmax()], ratio=m.max(), ratio_row=common[m.argmax()])
