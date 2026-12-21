"""Compare each native restart with continuation through the original permission."""

import numpy as np

from common import ActivationPlane, prior, gate, wide, read, write, native_read
from fixed import archived_states, compare_fields
from native import runs, prior_suffix
from native_audit import confirm_restart, costs


def verify(o, label, n):
    prefix = runs/("across"+n)
    resumed = runs/(label+"01")
    history = np.loadtxt(prefix/"accepted.txt",dtype=wide,ndmin=2)
    cut = len(prior_suffix(n))
    assert len(history)==cut+2
    incoming = native_read(prefix/"start.bin",o)
    assert len(incoming.pending) and len(incoming.ties)
    assert np.array_equal(incoming.ties,gate(o,incoming.end.s.theta>0,incoming.end.rows)[1])
    # Include the last low and first positive overlap. This comparison needs no FE evolution.
    frames = iter(f for f in archived_states(o,"python"+n)
                  if f[0]["time"][f[1],0]>=incoming.mid.s.time)
    prior_rows = [r for r in read(prior/"data/ledger.csv.gz") if r["run"]=="active"+n]
    old = incoming
    for j in range(cut+1):
        current = native_read(prefix/f"pair{j}.bin",o) if j else incoming
        for side in (current.mid,current.end):
            compare_fields(o,side.s,side.rows,next(frames),0,side.A)
        if j:
            assert np.array_equal(current.mid.lower,current.mid.s.d==old.end.s.d)
            assert np.array_equal(current.end.lower,current.end.s.d==current.mid.s.d)
            assert not len(current.pending) and not len(current.ties)
            new = np.flatnonzero((current.mid.s.theta>0)&(old.end.s.theta==0))
            assert np.array_equal(new,old.pending)
        last = prior_rows[len(prior_rows)-cut-1+j]
        expected = np.array([last["ledger_"+k] for k in ("wall","friction","radiation")],wide)
        measured = history[j-1,17:20] if j else np.loadtxt(prefix/"opening.txt",dtype=wide)
        assert np.array_equal(measured,expected)
        old = current
    assert next(frames,None) is None
    test = np.loadtxt(resumed/"accepted.txt",dtype=wide,ndmin=2)
    split = []
    for j in range(3):
        left = prefix/f"pair{cut+j}.bin"
        right = resumed/(f"pair{j}.bin" if j else "start.bin")
        size = confirm_restart(left,right)
        if j:
            assert np.array_equal(history[cut+j-1,8:],test[j-1,8:])
        else:
            assert np.array_equal(history[cut-1,17:20],np.loadtxt(resumed/"opening.txt",dtype=wide))
        split.append(dict(label=label,time=history[cut+j-1,2],step=j,values=size,exact=1,
                          work_difference=0,preceding=cut,initial_pending=len(incoming.pending)))
    write(prefix/"split.csv",split)
    write(prefix/"cost.csv",[costs(prefix)])
    print(n,cut,"pairs from the native permission, exact before and after split",flush=True)


if __name__=="__main__":
    o = ActivationPlane()
    for label,n in (("coarse","32"),("fine","64")):
        verify(o,label,n)
