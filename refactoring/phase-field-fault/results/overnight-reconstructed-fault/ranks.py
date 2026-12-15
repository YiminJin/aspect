"""Compare before normalization in first-Gauss-point, local-shape order.
The key is the physical cell plus shape, never the partition's DOF id.
"""
from pathlib import Path
import csv
import sys

import numpy as np

# Prefer the matching legacy inventory helper for the 4B transport reader.
sys.path.append(sys.path.pop(0))
from records import Pilot
from transport import differences, publication
from scalar_check import save

root=Path(sys.argv[1])
rows=[]


def order(table):
    return table[np.lexsort((table[:,1],table[:,0]))]


def physical(case):
    def joined(prefix):
        return np.vstack([np.loadtxt(f) for f in sorted(case.glob(prefix+"-*.txt"))])
    keys=joined("keys")
    loads=joined("load")
    loads=loads[loads[:,0].argsort()]
    np.testing.assert_array_equal(loads[:,0],np.arange(len(loads)))
    keys=keys[np.lexsort((keys[:,2],keys[:,4]))]
    solved=order(joined("solved"))
    recovered=order(joined("recovered"))
    for table in (solved,recovered):
        np.testing.assert_array_equal(keys[:,[4,2]],table[:,:2])
    ix=keys[:,3].astype(int)
    # Keep shared rows exactly once by first physical cell occurrence.
    distinct=np.sort(np.unique(ix,return_index=True)[1])
    assert len(distinct)==len(loads)
    np.testing.assert_array_equal(loads[ix,1],solved[:,2])
    np.testing.assert_array_equal(loads[ix,3],solved[:,4])
    data=np.column_stack((keys[:,[0,1,2,4]],loads[ix,1:],solved[:,3],solved[:,5],recovered[:,4]))
    return data[distinct]


def compare(label):
    a,b=[physical(root/f"{label}-{i}") for i in (1,2)]
    np.testing.assert_array_equal(a[:,:6],b[:,:6])
    for block in range(3):
        for column,quantity in enumerate(("residual","lift","product","load","initial","delta","recovered"),6):
            loc=np.flatnonzero(a[:,4]==block)
            diff=abs(a[loc,column]-b[loc,column])
            changed=np.flatnonzero(diff)
            first=loc[changed[0]] if len(changed) else loc[0]
            peak=loc[diff.argmax()]
            rows.append(dict(run=label,block=block,quantity=quantity,different=len(changed),
                             count=len(loc),peak=diff.max(),norm=np.linalg.norm(diff),
                             vector_norm=np.linalg.norm(a[loc,column]),
                             first_x=a[first,0],first_y=a[first,1],shape=int(a[first,2]),
                             cell=int(a[first,3]),fixed=int(a[first,5]),one=a[first,column],two=b[first,column],
                             peak_x=a[peak,0],peak_y=a[peak,1],peak_shape=int(a[peak,2])))
    pilots=[]
    for ranks in (1,2):
        folder=root/f"observe-{label}"
        folder.mkdir(exist_ok=True)
        link=folder/f"legs{ranks}"
        if not link.exists():
            link.symlink_to(root/f"{label}-{ranks}")
        pilot=Pilot(folder,ranks)
        publication(pilot)
        pilots.append(pilot)
    records=differences(*pilots)
    for record in records:
        key=int(record["cell"]*36+record["q"])
        record.update(run=label,x=pilots[0].x[key],y=pilots[0].y[key])
    with (root/f"{label}-2/checks/rank-comparison.csv").open() as stream:
        published={r["column"]:int(r["violations"]) for r in csv.DictReader(stream)
                   if r["records"].startswith("points-0001")}
    for k in ("zz","xy"):
        print(label,k,published["tau"+k])
    return records


tensors=[]
for label in ("ov64","common","rhs","pressure","local"):
    records=compare(label)
    if label!="ov64":
        assert all(not row["count"] for row in records), label
    tensors+=records
    if label in ("rhs","pressure","local"):
        assert all((root/f"{label}-{k}.exit").read_text().strip()=="0" for k in (1,2))
pressure=next(r for r in rows if (r["run"],r["block"],r["quantity"])==("pressure",1,"load"))
assert pressure["different"]==0
save(root/"measure/load.csv",rows)
save(root/"measure/tensors.csv",tensors)
