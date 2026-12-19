"""Discard real trials, restore pending clocks, and reverse geometry insertion."""
from dataclasses import replace
from pathlib import Path
from time import process_time, perf_counter
import sys
from unittest.mock import patch
import numpy as np

from sections19d import Bulk, Branch, G, Layout, inputs, columns, here
from growth19d import Growth
from material19d import restore, proposed, gather
from campaign19d import record_decision
from auditor19d import FullSearch, accept
from chart import save, loading, peak, magnitude


def same(a,b):
    assert loading.same(a.mid,b.mid) and loading.same(a.end,b.end)
    for k in ("labels","pending","bound_mid","bound_end","targets"):
        assert np.array_equal(getattr(a,k),getattr(b,k)),k


def must_fail(operation,error):
    try:
        operation()
    except error as caught:
        return str(caught)
    raise AssertionError("missed negative control")


def expose(solver,parent):
    """Deliberately augment only a disposable quadrature view at fixed fields."""
    reg = solver.registry
    o = solver.o
    bulk = reg.bulk
    active = columns(parent.end.d,bulk)
    assert not parent.pending.any()
    mask = np.isin(np.arange(bulk.nx),list(reg.groups))
    larger = Layout(reg,mask)
    s = parent.end
    new = ~active[larger.x.cell]
    assert new.any()
    points = new[larger.station]
    state = gather(s,parent.labels,larger.labels)
    assert not np.isfinite(state.birth[new]).any()
    for k in ("theta","V","f","slip","travel"):
        assert not np.any(getattr(state,k)[new])
    assert not np.any(state.local[points])
    S,P = s.shear,solver.spec.amplitude(s.time)

    def fixed(view,fields):
        d = view.N@s.d
        H = magnitude*d*(1+d)/(1-d)**2
        Z = view.B@s.u+S/G*view.metric.cos2+P/G*view.modes.projected
        tau = (G*Z-fields.f[view.station]*view.R)/(1+H)
        A = H*tau/G
        inventory = view.integral(A)
        action = view.B.T@(view.w*A)
        probes = np.array([view.w@(A*mode) for mode in (view.metric.cos2,view.modes.projected)])
        energy = view.w@(H*tau**2)/(2*G)
        assert peak(inventory-fields.slip)<1.e-15
        return action,probes,energy,A,H,Z,inventory

    first,second = fixed(o,s),fixed(larger,state)
    for a,b in zip(first[:3],second[:3]):
        assert np.array_equal(a,b)
    A,H,Z,inventory = second[3:]
    assert not A[points].any() and not H[points].any() and not inventory[new].any()
    assert np.array_equal(A[~points],first[3])
    # Zero prescribed increment at first capacity. Test the directional
    # quotient with a nonuniform positive shape on the added normals.
    shape = (1+np.linspace(0,1,len(bulk.y.x))[:,None])*new
    shape = shape.ravel()
    def limit(factor):
        return G*larger.integral(factor*Z)[new]/larger.integral(factor*larger.R)[new]
    expected = limit(shape)
    errors = []
    for epsilon in (1.e-8,1.e-10,1.e-12):
        d = epsilon*shape
        H = magnitude*d*(1+d)/(1-d)**2
        errors.append(peak(limit(H/(1+H))-expected))
    assert errors[2]<.001*errors[0] and errors[1]<errors[0]
    assert peak(expected)>0
    return dict(added=int(sum(new)),clocks=int(sum(state.theta[new]>0)),inventory=peak(inventory[new]),
                action=peak(first[0]-second[0]),probes=peak(first[1]-second[1]),
                spring=abs(first[2]-second[2]),drive_Pa=peak(G*Z[points]),limit_Pa=peak(expected),
                error8=errors[0],error10=errors[1],error12=errors[2])


def window(root,dest,tag,start,last,width,reject=False,continuation=None):
    """The only inputs are an online restart and the physical problem."""
    name = f"{tag}-{start}"
    path = root/tag
    spec = inputs("3_f_0_split" if tag=="flat" else "3_p_0",2 if tag=="plus" else 0)
    wall,cpu = perf_counter(),process_time()
    with patch.object(Branch,"plane",side_effect=AssertionError("forbidden full plane")):
        bulk = Bulk(spec)
        solver = Growth(bulk,spec,width,width>1)
        reg = solver.registry
        def read(step):
            return restore(path/f"step{step:04d}.npz",spec,bulk)
        parent = read(start)
        reg.prepare(columns(parent.end.d,bulk),parent.pending)
        solver.bind(parent)
        guard = must_fail(lambda: reg.get(0),LookupError)
        plane = must_fail(spec.plane,AssertionError)
        switched = replace(parent,labels=parent.labels[::-1])
        negative = must_fail(lambda: switched.validate(bulk),AssertionError)
    auditor = FullSearch(spec)
    rows,controls,exposures = [],[],[]
    if width>1:
        initial = [e["column"] for e in reg.log if e["event"]=="restore"]
        assert initial==sorted(initial,reverse=True)
        exposures.append(dict(name=name,**expose(solver,parent)))
    attempt = 0
    for step in range(start+1,last+1):
        repeat = reject and step in (start+1,start+2)
        for discard in ([True,False] if repeat else [False]):
            attempt += 1
            before = solver.corrections
            t = process_time()
            with patch.object(Branch,"plane",side_effect=AssertionError("candidate used auditor")):
                trial,high,entries = solver.decide(parent,attempt)
            seconds = process_time()-t
            record_decision(solver,auditor)
            accept(auditor,spec,parent,trial,step)
            same(read(step-1),parent)
            same(read(step),trial)
            if high:
                with np.load(path/f"high{step}.npz") as reference:
                    assert np.array_equal(reference["labels"],trial.labels)
                    for p,state in zip(("mid","end"),high):
                        for k,v in vars(state).items():
                            assert np.array_equal(v,reference[p+"_"+k])
            added = ~np.isin(trial.labels,parent.labels)
            wrong = ""
            if np.any(added):
                birth = trial.mid.birth.copy()
                birth[added] = parent.mid.time
                wrong = must_fail(lambda: proposed(bulk,parent,trial.labels,
                    replace(trial.mid,birth=birth),trial.end,trial.pending,trial.targets),AssertionError)
                assert wrong=="premature birth"
            outcome = "accepted"
            if discard:
                outcome = "reject_activated" if added.any() else "reject_provisional"
                assert (step==start+1)==bool(entries)
                if entries:
                    assert any(e["event"]=="provisional" and trial.pending[e["column"]] for e in reg.log)
                trial.save(dest/f"{name}-{outcome}.npz",spec)
                reg.record(outcome,np.flatnonzero(parent.pending|trial.pending))
                reg.retain(columns(parent.end.d,bulk),parent.pending,"rollback")
                assert all(j in reg.groups for j in bulk.x.cell[parent.labels])
                same(parent,read(step-1))
            rows.append(dict(name=name,step=step,attempt=attempt,width=width,reverse=int(reg.reverse),
                        incoming=parent.end.time*1.e6,target=parent.targets[0]*1.e6,
                        outgoing=trial.end.time*1.e6,outcome=outcome,pending=int(sum(trial.pending)),
                        old=len(parent.labels),new=int(sum(added)),corrections=solver.corrections-before,
                        seconds=seconds,early_clock=wrong,equal=1))
            if not discard:
                parent = trial
                reg.retain(columns(trial.end.d,bulk),trial.pending,"discard")
    initial = read(start)
    origin = initial
    if continuation:
        # Resume a wider window at an accepted pair already proved equal.
        # The marker is used only to measure the outcome after the solves.
        from sections19 import station
        prior,x = continuation
        origin = read(prior)
        j = station(auditor.o,1,x)
        assert j not in origin.labels and j in initial.labels
        k = np.searchsorted(parent.labels,j)
        delta = (parent.end.slip[k]-initial.end.slip[np.searchsorted(initial.labels,j)])*1.e6
        assert delta>.01
        save(dest/f"{name}-motion.csv",[dict(name=name,label=j,entry_window=prior,
             last=last,us=parent.end.time*1.e6,delta_um=delta,slip_um=parent.end.slip[k]*1.e6,
             travel_um=parent.end.travel[k]*1.e6)])
    born = ~np.isin(parent.labels,origin.labels)
    slip = peak(parent.end.slip[born])*1.e6 if born.any() else 0
    if width>1:
        assert slip>0
    controls.append(dict(name=name,attempts=attempt,cold_pending=int(sum(initial.pending)),
                    unexposed=guard,plane=plane,identity=negative,new_slip_um=slip,
                    checks=len(auditor.results),corrections=solver.corrections,
                    discrepancies=max(r["discrepancy"] for r in auditor.results),
                    cpu=process_time()-cpu,wall=perf_counter()-wall))
    save(dest/f"{name}-geometry.csv",reg.log)
    save(dest/f"{name}-screen.csv",auditor.results)
    print(controls[0],flush=True)
    return rows,controls,exposures


if __name__=="__main__":
    root = Path(sys.argv[1])
    dest = root/sys.argv[2]
    dest.mkdir()
    suffix = ""
    if "--continue" in sys.argv:
        from chart import table
        checks = [window(root,dest,"rise",134,173,3,continuation=(128,2.25)),
                  window(root,dest,"plus",31,45,3,continuation=(27,8/3)),
                  window(root,dest,"flat",91,95,3,continuation=(87,1.5))]
        suffix = "-continued"
        save(here/"data"/"continued-motion.csv",
             [table(p)[0] for p in sorted(dest.glob("*-motion.csv"))])
    else:
        checks = [window(root,dest,"rise",108,110,1),
                  window(root,dest,"rise",128,134,3,True),
                  window(root,dest,"rise",129,131,1),
                  window(root,dest,"plus",27,31,3),
                  window(root,dest,"plus",28,30,1),
                  window(root,dest,"flat",87,91,3)]
    for label,groups in zip(("interruptions","controls","exposure"),zip(*checks)):
        save(here/"data"/(label+suffix+".csv"),sum(groups,[]))
