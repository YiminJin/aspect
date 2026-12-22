"""Discard a fully solved proposal, retry on the live parent, compare to a separate process."""
import argparse

import numpy as np

from hold_fe import (ActivationPlane, Observations, Continuation, checkpoint, read, trace, root,
                     recover, validate, check_pair, save, write)
from common import empty, same
from fields import pairs
from cycling import ObservedNewton
from trials import archive, requests, unchanged, run, failed
from phase_samples import store_phase


def problem(case):
    if case=="even0":
        return root/"origin/21",archive/"peakWindow/even0"
    return root/"retry"/case,archive/failed[case]


def schedule(o, case):
    source,times = problem(case)
    parent = checkpoint(o,source)
    left = parent[0][1].time
    target = next(x for x in requests(times) if x>left)
    return source,parent,target


def veto(o, case, repeat=False):
    if repeat:
        # Challenge the solver cache by discarding a fully recovered pair,
        # including every g and e guess, then repeating the original request.
        source = archive/failed[case]
        parent = checkpoint(o,source)
        target = next(t for t in requests(source) if t>parent[0][1].time)
        cold = root/("guarded" if case=="even2" else "retry")/case
        folder = root/"repeat"/case
    else:
        source,parent,target = schedule(o,case)
        cold = root/"cold"/case
        folder = root/"veto"/case
    old = parent[0][1]
    obs = Observations(o,old,parent)
    loop = Continuation(o,obs,folder)
    loop.solver = solver = ObservedNewton(o,"guard",folder)
    solver.incoming_stage = obs.pair[0]
    # Reject from outside the physical test, without publishing any field or loss.
    probe = target if repeat else old.time+(target-old.time)/2
    try:
        proposal = solver.trial(old,probe,obs.pending)
        validate(o,old,proposal)
        checked = list(check_pair(o,old,proposal,recover(o,old)))
        assert all(r["external"]==r["wall_rule"]==0 for r,*_ in checked)
        save(folder/"discard",proposal,empty)
        assert not obs.rows and not obs.stages and not obs.masks and not loop.steps
        unchanged((obs.pair,obs.pending,obs.totals,obs.areas),checkpoint(o,source))
        write(folder/"discard.csv",[dict(parent=old.time,probe=probe,accepted=0,
                                          unchanged=1,target=target,factors=solver.corrections,
                                          trial_loss=sum(checked[-1][0][k] for k in ("friction","radiation")))])
        loop.run([target])
    finally:
        solver.dump(folder)
    store_phase(folder)
    unchanged(parent,checkpoint(o,source))
    if repeat:
        same(proposal,next(pairs(o,cold)))
        same(proposal,checkpoint(o,folder)[0])
    if case!="even2":
        unchanged(checkpoint(o,folder),checkpoint(o,cold))
    # On the recovered longer path only its first pair belongs to this comparison.
    assert read(folder/"stages.csv.gz")==read(cold/"stages.csv.gz")[:2]
    a,b = trace(folder),trace(cold)
    assert a.keys()==b.keys() and all(np.array_equal(a[k],b[k] if k=="keys" else b[k][:2]) for k in a)
    with np.load(folder/"ledger.npz") as ledger:
        assert np.array_equal(ledger["areas"][:,a["keys"]],[b[k][1] for k in ("friction","radiation")])
        rows = read(cold/"stages.csv.gz")
        assert np.array_equal(ledger["totals"],[np.longdouble(rows[1][k+"_total"])
                                                for k in ("wall","friction","radiation")])
    write(folder/"cold.csv",[dict(time=target,fields=1,ledger=1,stages=1,history=1)])
    print("Exact cold and post-veto match",case,target,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("test",choices=("cold","veto","other","repeat"))
    p.add_argument("case",choices=("even0","early","mesh","nested","even2"))
    a = p.parse_args()
    o = ActivationPlane(n=4 if a.case in ("mesh","nested") else 3)
    assert (a.case!="even2" or a.test=="repeat") and (a.case!="even0" or a.test!="repeat")
    if a.test in ("veto","repeat"):
        veto(o,a.case,a.test=="repeat")
    else:
        path,_,time = schedule(o,a.case)
        run(o,a.test+"/"+a.case,path,[time],"guard" if a.test=="cold" else "incoming")
