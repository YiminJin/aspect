"""Resolve a failing held margin into the fracture derivative and the local drive."""
import sys

import numpy as np

from common import ActivationPlane, root, read, write, G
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


if __name__=="__main__":
    tag,labels,index,lo,hi,*ids = sys.argv[1:]
    o = ActivationPlane()
    records = []
    for label in labels.split(","):
        records.extend(balance(o,root/label/index,list(map(int,ids)),float(lo),float(hi)))
    write(root/(tag+".csv"),records)
    print(tag,len(records),"worst reaction closure",max(abs(r["closure"]) for r in records))
