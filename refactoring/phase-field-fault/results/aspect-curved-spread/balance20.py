"""Resolve a failing held margin into the fracture derivative and the local drive."""
from copy import copy
import sys

import numpy as np

from common import ActivationPlane, root, read, write, restore, G, wide, trace
from forecast import terms
from comparison import frames
from stages import magnitude


def balance(o,path,rows,lo,hi):
    """Sum the drive over the quadrature points in each selected cell."""
    records = read(path/"stages.csv.gz")
    selected = {float(r["time"]) for r in records if lo<=float(r["time"])<=hi}
    assert selected
    for frame,_ in frames(o,path,selected):
        s,prev,f = frame.state,frame.previous,frame.fields
        for row in rows:
            q = np.flatnonzero(o.cell==row//9)
            phi = o.N[q,row].toarray().ravel()
            d = o.N[q]@s.d
            sensitivity = magnitude*(1+3*d)/(1-d)**3
            weights = phi*sensitivity*o.w[q]/(2*G*o.mass[row])
            drive = weights@np.square(f["tau"][q])
            surface = f["surface"][row]/o.mass[row]
            raw = frame.rows[row]/o.mass[row]
            rebuilt = f["phase"][row]/o.mass[row]
            assert abs(surface-drive-rebuilt)<1.e-13
            assert o.allowed[row] and s.d[row]>=prev.d[row]
            yield dict(label=path.parent.name,index=path.name,time=s.time,stage=frame.stage,
                       row=row,d=s.d[row],increment=s.d[row]-prev.d[row],
                       derivative=surface,drive=drive,solved=raw,rebuilt=rebuilt,
                       tolerance=o.tol[row]/o.mass[row],closure=surface-drive-rebuilt)


def failed_margins(base):
    """Find every FE comparison with a failed half-margin test, on the original clocks."""
    tests = ("actual","rebuilt","actual_span","rebuilt_span","left_sub","right_sub")
    for path in sorted((base/"comparisons").glob("*.csv.gz")):
        left,right,index = path.name.split(".")[0].split("_")
        if left.startswith("@") or right.startswith("@"):
            continue
        for row in read(path):
            if any(wide(row[key])>=.5 for key in tests):
                yield (left,right),index,row


def reassemble_margins(o,base):
    """Replace only post-seed tractions in a new evaluation of the full fracture drive."""
    for labels,index,record in failed_margins(base):
        time = float(record["time"])
        states,holds = [],[]
        for label in labels:
            h = trace(base/"blocks"/label/index)
            j, = np.flatnonzero(h["time"]==time)
            pair,_ = restore(base/"states"/label/index/f"pair{j//2+1}.npz",o)
            s = pair[j%2]
            assert s.time==time and np.array_equal(s.f[h["keys"]],h["f"][j])
            states.append(s)
            holds.append(o.allowed & ~np.unpackbits(h["masks"][j,0]).astype(bool))

        seed = states[0].birth==0
        assert np.array_equal(seed,states[1].birth==0)
        computed = []
        for k,side in enumerate(("left","right")):
            state = states[k]
            substitute = copy(state)
            substitute.f = np.where(seed,state.f,states[1-k].f)
            surface,drive = terms(o,state)
            _,changed = terms(o,substitute)
            margin = surface-drive
            swapped = surface-changed
            held = holds[k]
            assert min(margin[held])>0
            ratio = np.zeros_like(margin)
            ratio[held] = abs(changed[held]-drive[held])/margin[held]
            assert np.sum(held & (swapped<0))==int(record[side+"_opposed"])
            assert (max(ratio)>=.5)==(wide(record[side+"_sub"])>=.5)
            computed.append((surface,drive,margin,swapped,ratio))

        first,second = (q[2] for q in computed)
        joint = holds[0] & holds[1]
        gap = np.zeros_like(first)
        gap[joint] = abs(first[joint]-second[joint])/np.minimum(first[joint],second[joint])
        assert (max(gap)>=.5)==(wide(record["rebuilt"])>=.5)
        affected = (gap>=.5)|(computed[0][4]>=.5)|(computed[1][4]>=.5)
        assert np.any(affected)
        for row in np.flatnonzero(affected):
            result = dict(left=labels[0],right=labels[1],index=index,time=time,row=row,
                          joint_ratio=gap[row] if joint[row] else "")
            for k,name in enumerate(("left","right")):
                surface,drive,margin,swapped,ratio = computed[k]
                result[name+"_d"] = states[k].d[row]
                result[name+"_held"] = int(holds[k][row])
                result[name+"_surface"] = surface[row]
                result[name+"_drive"] = drive[row]
                result[name+"_margin"] = margin[row]
                result[name+"_swapped"] = swapped[row]
                result[name+"_ratio"] = ratio[row] if holds[k][row] else ""
            yield result


if __name__=="__main__":
    tag,labels,index,lo,hi,*ids = sys.argv[1:]
    o = ActivationPlane()
    records = []
    for label in labels.split(","):
        records.extend(balance(o,root/label/index,list(map(int,ids)),float(lo),float(hi)))
    write(root/(tag+".csv"),records)
    print(tag,len(records),"worst reaction closure",max(abs(r["closure"]) for r in records))
