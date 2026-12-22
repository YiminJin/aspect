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


def audit(location,specimens,output):
    rows = []
    for (n,q),labels in specimens.items():
        o = ActivationPlane(q,q,n=n)
        for label in labels:
            path = location/label
            rows.extend(dict(path=label,**row) for row in verify(o,path))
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
