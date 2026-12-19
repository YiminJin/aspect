"""Replay each online attempt to check all UMFPACK pivots without a second audit."""
from pathlib import Path
import sys
from time import process_time, perf_counter
from unittest.mock import patch
import numpy as np

from sections19d import Bulk, inputs, here
from material19d import restore
from growth19d import Growth
from challenges19d import same
from chart import table, save, columns
from evolve import MeasuredFactor
import mechanics


def replay(root,tag):
    dest = root/tag
    spec = inputs("3_f_0_split" if tag=="flat" else "3_p_0",2 if tag=="plus" else 0)
    wall,cpu = perf_counter(),process_time()
    bulk = Bulk(spec)
    solver = Growth(bulk,spec)
    rows = []
    pivots = MeasuredFactor.pivots
    pivots.clear()
    retry = None
    # Input fields come exclusively from this candidate's own checkpoints.
    # Compare the replay result only *after* each attempt has finished.
    with patch.object(mechanics,"Factor",MeasuredFactor):
        for r in table(dest/"attempts.csv"):
            n,step = int(r["attempt"]),int(r["step"])
            path = retry or dest/("start.npz" if step==1 else f"step{step-1:04d}.npz")
            parent = restore(path,spec,bulk)
            size = len(pivots)
            try:
                a,_,entries = solver.decide(parent,n)
            except (ArithmeticError,RuntimeError) as e:
                assert r["outcome"]=="retry" and "Newton cycle" in str(e)
                with np.load(dest/f"failed{n}.npz") as failed:
                    for k,v in solver.unconverged.items():
                        assert np.array_equal(v,failed[k])
                retry = dest/f"split{n}.npz"
                a = parent
            else:
                retry = None
                assert r["outcome"]==("entry" if entries else "regular")
                same(a,restore(dest/f"step{step:04d}.npz",spec,bulk))
            solver.registry.retain(columns(a.end.d,bulk),a.pending,"discard")
            assert len(solver.checks)==int(r["checks"])
            solver.checks.clear()
            assert len(pivots)-size==int(r["corrections"])
            if step%50==0:
                print(tag,step,len(pivots),flush=True)
    assert len(pivots)==solver.corrections
    assert not (spec.dose_MPa and solver.reduced)
    q = np.array(pivots)
    assert np.isfinite(q).all() and np.min(q[:,0])>0
    for j,key in enumerate(("rcond","min_pivot")):
        index = np.argmin(q[:,j])
        rows.append(dict(tag=tag,quantity=key,value=q[index,j],correction=index+1,
                         weak=sum(q[:,0]<1.e-12),factors=len(q),reduced=solver.reduced,
                         cpu=process_time()-cpu,wall=perf_counter()-wall))
    save(here/"data"/f"pivots-{tag}.csv",rows)
    print(rows[0],flush=True)


if __name__=="__main__":
    for tag in sys.argv[2:]:
        replay(Path(sys.argv[1]),tag)
