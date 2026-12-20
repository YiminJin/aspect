"""Durations in seconds. A partition proposes clocks only. It never grants a key."""
from pathlib import Path
import os
import sys
import numpy as np

base = Path(__file__).resolve().parent
entry = base.parent/"aspect-curved-entry"
sys.path.insert(0,str(entry))
from evolution import window
from plane import Plane, read, wide

root = Path(os.environ["t"])
prior = Path(os.environ["old"])
seed = prior/"rising/stage"
keys = np.r_[1056:1154,1218:1316]
tips = [3689,4007,4086,3768]


def partition(name,start):
    if name.startswith("mpi"):
        name = name[3:]
    family,n = name[0],int(name[1:])
    if family in "uv":
        return [x for x in window(n,family=="v") if start<x<=5.75e-6]
    assert family in "eslg"
    stop = start+7.8125e-9 if family in "es" else 5.75e-6
    if family in "sg":
        return np.r_[start+(stop-start)*(np.arange(n)+.5)/n,stop]
    return np.linspace(start,stop,n+1)[1:]


def validate(o,j):
    parent = read(seed/f"step{j:04}.bin",o)
    cp = seed/"restart"/f"{j%12+1:02}"
    metadata = (cp/"metadata.txt").read_text()
    assert f"timestep_number {j+1}\n" in metadata
    assert parent.retry==0 and np.array_equal(parent.end.keys,np.arange(1154,1218))
    assert np.array_equal(parent.mid.keys,parent.end.keys)
    assert np.array_equal(parent.pending,keys if j==102 else [])
    assert np.array_equal(parent.ties,[3689,4086] if j==102 else [])
    assert parent.end.s.time==(5.737624577641653e-6 if j==102 else 5.71875e-6)
    # Check actual physical state using the previously restored payload.
    reference = prior/("serial" if j==102 else "parallel")/"stage/restored.bin"
    assert np.array_equal(np.fromfile(reference,wide),np.fromfile(seed/f"step{j:04}.bin",wide))
    return parent.end.s


if __name__=="__main__":
    o = Plane()
    output = root/"partitions"
    output.mkdir(exist_ok=True)
    for j,families in ((102,"eslg"),(100,"uv")):
        parent = validate(o,j)
        print(j,parent.time,len(parent.theta[parent.theta>0]),"restored and checked")
        for family in families:
            for n in (1,2,4,8,16,32,64):
                name = family+str(n)
                (output/name).write_text("".join(repr(float(v))+"\n" for v in partition(name,parent.time)))
