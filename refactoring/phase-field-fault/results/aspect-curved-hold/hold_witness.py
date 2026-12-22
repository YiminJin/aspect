"""Independent endpoint reassembly from the retained physical pair and its actual predecessor."""
from pathlib import Path
import argparse
import gzip
import tempfile

import numpy as np

from hold_fe import ActivationPlane, restore, read, same, check_pair, recover, validate, root, wide, write
from common import native_read, as_trial


def read_saved(path,o):
    with tempfile.TemporaryDirectory(dir=root) as scratch:
        unpacked = Path(scratch)/"state.bin"
        unpacked.write_bytes(gzip.decompress(path.read_bytes()))
        return native_read(unpacked,o)


def verify(o,folder):
    if (folder/"previous.bin.gz").exists():
        parent = read_saved(folder/"previous.bin.gz",o)
        previous = as_trial(parent),parent.pending
    else:
        previous = restore(folder/"previous.npz",o)
    final,pending = restore(folder/"end.npz",o)
    if (folder/"native.bin.gz").is_file():
        native = read_saved(folder/"native.bin.gz",o)
        same(final,as_trial(native))
        assert np.array_equal(native.pending,pending)
    return verify_pair(o,folder,previous,final,read(folder/"stages.csv.gz")[-2:])


def verify_pair(o,folder,previous,final,saved):
    old = previous[0][1]
    added = np.flatnonzero((old.theta==0)&(final[0].theta>0))
    assert np.array_equal(added,previous[1])
    validate(o,old,final)
    metrics = []
    for row,(r,state,C,D,f) in zip(saved,check_pair(o,old,final,recover(o,old)),strict=True):
        assert state.time==float(row["time"])
        assert str(state.shear)==row["shear_lift"],(folder,state.shear,row["shear_lift"])
        assert float(row["dt"])==final[1].time-old.time
        # Use the exact recorded precision of every reassembled physical check.
        for key,value in r.items():
            assert row[key]==str(value),(key,value,row[key],folder)
        for key in ("reaction","resultant"):
            assert row[key]==str(f[key])
        width = o.ds@((state.theta>0)&(state.birth!=0))
        assert str(width)==row["width"]
        metrics.append(dict(stage=r["stage"],time=state.time,momentum=r["momentum"],
                            kkt=r["ratio"],width=width,power=r["external"],
                            raw=r["raw"],identity=r["identity"],added=len(added)))
    return metrics


def check_failed_match(o,location,output):
    """Reassemble the tied virgin rows on both sides of the failed hold comparison."""
    from campaign import failed_match
    from common import permissions
    from comparison import Frame, differences

    cases = ("coarse/15",failed_match,"native/free-coarse15")
    ties = []
    frames = []
    records = []
    for label in cases:
        path = location/label
        event, = read(path/"events.csv")
        step = int(event["step"])
        old = f"pair{step-1}"
        if label.startswith("native/"):
            def load(name):
                return as_trial(read_saved(path/(name+".bin.gz"),o))
            parent = load(old)
            def trial(side):
                name, = path.glob(side+"*.bin.gz")
                return as_trial(read_saved(name,o))
        else:
            parent,_ = restore(path/(old+".npz"),o)
            def trial(side):
                return restore(path/(side+"1.npz"),o)[0]
        low,high = trial("low"),trial("high")
        grant,repeated = permissions(o,parent[1],low,high,float(event["proposal"]))
        for key in repeated:
            assert str(repeated[key])==event[key],(label,key,repeated[key],event[key])
        assert len(grant)==24
        rows = np.fromstring(event["ties"],int,sep=" ")
        ties.append(rows)
        for tag,pair in (("low",low),("high",high)):
            state = pair[1]
            fields = recover(o,state)
            if tag=="low":
                frames.append(Frame(state,pair[0],pair[3],fields,1))
            for row in rows:
                mass = o.mass[row]
                assert state.d[row]==pair[0].d[row]==parent[1].d[row]==0
                solved = pair[3][row]/mass
                rebuilt = fields["phase"][row]/mass
                surface = fields["surface"][row]/mass
                assert (solved>0 and rebuilt>0) if tag=="low" else (solved<0 and rebuilt<0)
                records.append(dict(path=label,bracket=tag,time=state.time,row=row,phase=state.d[row],
                                    solved=solved,rebuilt=rebuilt,solve_gap=solved-rebuilt,
                                    surface=surface,driving=surface-rebuilt,limit=o.tol[row]/mass,
                                    grant=len(grant),stage_kkt=event[tag+"1_kkt"]))
    assert all(np.array_equal(ties[0],tie) for tie in ties)
    right,left,other = frames
    result = differences(o,left,right,(left.previous,right.previous),left.state.birth==0,True)
    failed, = [r for r in read(location/failed_match/"comparison.csv.gz")
               if float(r["time"])==left.state.time]
    for key in ("actual","rebuilt","left_sub","right_sub","actual_row","rebuilt_row",
                "actual_held_signs","rebuilt_held_signs","force","speed","pressure"):
        assert str(result[key])==failed[key],key
    assert result["actual"]>=.5 and result["rebuilt"]>=.5
    print("Reproduced failed native comparison",left.state.time,result["actual_row"],
          result["actual"],result["rebuilt"],"independent time",other.state.time)
    write(output,records)


def check_peak(o,location,output):
    """Resolve the small section compliance by the contributing DG coefficients."""
    from campaign import peak_pairs
    from hold_fe import trace, G
    from stages import magnitude

    contributions = []
    for label,step in peak_pairs.items():
        folder = location/label
        history = trace(folder)
        previous = restore(folder/f"pair{step-1}.npz",o)
        pair = restore(folder/f"pair{step}.npz",o)
        j = 2*step-1
        stages = read(folder/"stages.csv.gz")[j-1:j+1]
        for r in verify_pair(o,folder,previous,pair[0],stages):
            yield dict(path=label+"/peak",**r)
        state = pair[0][1]
        assert state.time==history["time"][j]==40.5e-6
        for key in (287,o.ns-1-287):
            column, = np.flatnonzero(history["keys"]==key)
            section = slice(o.first[key],o.first[key+1])
            basis = o.N[section]
            d = basis@state.d
            # At each point, divide H/(1+H) by d analytically,
            # then attribute C in proportion to N_i d_i. This is an
            # additive decomposition at fixed state, not a derivative.
            ratio = magnitude*(1+d)/((1-d)**2+magnitude*d*(1+d))
            weights = o.rays.line[section]*o.R[section]*ratio/G
            parts = (basis.T@weights)*state.d
            compliance = history["C"][j,column]
            assert abs(parts.sum()/compliance-1)<1.e-12 and min(parts)>=0
            driving = history["D"][j,column]
            for i in np.flatnonzero(parts):
                contributions.append(dict(path=label,key=key,time=state.time,row=i,phase=state.d[i],
                                          increment=state.d[i]-pair[0][0].d[i],share=parts[i]/compliance,
                                          C=compliance,D=driving,slip=state.slip[key],
                                          implied_force=(driving-state.slip[key])/compliance,
                                          force=state.f[key],V=state.V[key]))
    write(output,contributions)


def audit(location,specimens,output):
    rows = []
    for (n,q),labels in specimens.items():
        o = ActivationPlane(q,q,n=n)
        for label in labels:
            path = location/label
            rows.extend(dict(path=label,**row) for row in verify(o,path))
        if (n,q)==(3,6) and (location/"native/free-coarse15").exists():
            check_failed_match(o,location,output.with_name("failed_rows.csv"))
            rows.extend(check_peak(o,location,output.with_name("peak_compliance.csv")))
        if (n,q)==(4,6):
            for name in ("mesh48","time48"):
                folder = location/name/"14"
                if not folder.exists():
                    continue
                previous = restore(location/name/"14a/end.npz",o)
                index = int(read(location/name/"14a/cost.csv")[0]["steps"])
                final,_ = restore(folder/f"retry{index+1}.npz",o)
                records = read(folder/"stages.csv.gz")[2*index:2*index+2]
                result = verify_pair(o,folder,previous,final,records)
                rows.extend(dict(path=name+"/14/retry",**row) for row in result)
        del o
    write(output,rows)
    print(len(rows),"independently reconstructed stages")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("location",type=Path)
    p.add_argument("n",type=int)
    p.add_argument("order",type=int)
    p.add_argument("cases",nargs="+")
    a = p.parse_args()
    audit(a.location,{(a.n,a.order):a.cases},root/"witness.csv")
