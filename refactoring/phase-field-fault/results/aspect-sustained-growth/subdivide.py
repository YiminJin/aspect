"""Independently re-solve the accepted pieces of a cutback or recovery window."""
from pathlib import Path
import sys
import numpy as np
from check20b import Review, read, ledger, recover, audit, bounds, section, external, storage, T
from early import match


def compare(raw,out,segment):
    start = {"A0":134,"C0":58,"A2":399,"B2":784,"C3":389,"C":389}[segment]
    run = segment[0]
    pilot = raw/segment
    review = Review(run,pilot,out,None)
    read_pair = lambda j: read(pilot/f"step{j:04d}.bin",review.o)
    restored = "pivot"+run if segment.endswith("0") else run
    match(raw/restored/"restored.bin",pilot/f"step{start:04d}.bin")
    times = {float(t):int(j) for j,t in np.loadtxt(raw/run/"sections.txt",dtype=np.longdouble,usecols=(0,1))}
    records = ledger(pilot)
    previous = read_pair(start)
    # Isolate the first correction requiring both forms of recovery in C.
    stop = start+1 if segment==run else max(records)
    for j in range(start+1,stop+1):
        pair = read_pair(j)
        old,mid,end = previous.end.state,pair.mid.state,pair.end.state
        assert not len(pair.pending) and pair.retry==0
        assert pair.target==previous.target+int(end.time==review.targets[previous.target])
        assert old.time < end.time <= review.targets[previous.target]
        assert pair.target==np.searchsorted(review.targets,float(end.time),side="right")
        release = np.isin(np.arange(review.o.nx),previous.pending)
        added = np.setdiff1d(pair.end.labels,previous.end.labels)
        assert np.array_equal(added,np.flatnonzero(release[review.o.x.cell]))
        rows,work,_ = audit(review.spec,review.solver,old,recover(review.solver,old),mid,end)
        if old.time>=T:
            assert work["wall"]==0 and records[j][0]==records[j-1][0]
        for i,key in enumerate(external):
            assert abs(records[j][i]-records[j-1][i]-work[key])<1.e-9
        for i,key in enumerate(storage):
            assert abs(records[j][3+i]-rows[1][key])<1.e-9
        # Re-solve both stages at the actual duration, including first release.
        trial = review.solver.trial(old,end.time,review.spec.shear(end.time),release)
        review.j = j
        for k,key in enumerate(("mid","end")):
            side = getattr(pair,key)
            review.time,review.stage = side.state.time,key
            fields = recover(review.solver,side.state)
            rows[k].update(work)
            rows[k].update(section(review.o,review.solver,old,side,fields,k==0))
            assert all(rows[k][q]<value for q,value in bounds.items())
            assert np.array_equal(side.lower,side.state.d==(old if k==0 else mid).d)
            review.record("gates",step=j,stage=key,**rows[k])
            review.compare("replay",side.state,trial[k],fields)
            if key=="end" and segment!=run and float(end.time) in times:
                nominal = read(raw/run/f"step{times[float(end.time)]:04d}.bin",review.o)
                assert end.time==nominal.end.state.time
                # These trajectories use different accepted intervals.
                # Record all differences without applying parity limits.
                for name in ("V","f","slip","travel","theta","d"):
                    delta = getattr(end,name)-getattr(nominal.end.state,name)
                    review.record("subdivision",step=j,seconds=end.time,quantity=name,
                                  maximum=max(abs(delta)),index=abs(delta).argmax())
        print(j,end.time,"replay discrepancies",len(review.flags))
        previous = pair
    review.write()
    assert not review.flags,review.flags[:3]


if __name__=="__main__":
    compare(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
