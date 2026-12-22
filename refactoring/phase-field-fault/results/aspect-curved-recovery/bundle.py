"""Retain accepted fields and one complete restart per block, including failed prefixes."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from hold_fe import read, root, trace, wide
from evidence import retain_history


def encode(values):
    """Transpose x87 value bytes, predicting by the preceding frame without rounding."""
    assert np.little_endian and np.finfo(wide).nmant==63 and np.dtype(wide).itemsize==16
    bits = np.ascontiguousarray(values,dtype=wide).view(np.uint8).reshape(*values.shape,16)
    packed = bits[...,:10].copy()
    packed[1:] ^= bits[:-1,:,:10]
    return np.moveaxis(packed,-1,0)


def decode(packed):
    n,m = packed.shape[1:]
    bits = np.zeros((n,m,16),np.uint8)
    bits[:,:,:10] = np.moveaxis(np.bitwise_xor.accumulate(packed,axis=1),0,-1)
    return bits.view(wide)[...,0]


def equal(a,b):
    assert np.array_equal(a,b) and np.array_equal(np.signbit(a),np.signbit(b))


def reduce_block(folder, plane):
    """Only a closed scratch block. The last accepted pair and both ledgers remain intact."""
    assert root.is_absolute() and folder.resolve().is_relative_to(root.resolve())
    assert (folder/"complete").exists() != (folder/"failure.txt").exists()
    if (folder/"fields.npz").exists() and not (folder/"pair1.npz").exists():
        return
    steps = int(read(folder/"cost.csv")[0]["steps"])
    if not steps:
        return
    inputs = [folder/f"pair{j}.npz" for j in range(1,steps+1)]
    with np.load(folder/"end.npz") as end,np.load(inputs[-1]) as last:
        for key in end.files:
            equal(last[key],end[key])
        active = np.flatnonzero(end["ed"])
        nphase = end["ed"].shape
    h = trace(folder)
    keys = h["keys"]
    values = {field:[] for field in ("u","rows","d")}
    for j,p in enumerate(inputs):
        with np.load(p) as pair:
            for k,prefix in enumerate(("m","e"),2*j):
                for key in ("theta","slip","V","travel","birth","f"):
                    a = pair[prefix+key]
                    equal(h[key][k],a[keys])
                    if key!="birth":
                        assert np.count_nonzero(a)==np.count_nonzero(h[key][k])
                    else:
                        assert np.count_nonzero(np.isfinite(a))==np.count_nonzero(np.isfinite(h[key][k]))
                assert float(pair[prefix+"time"])==h["time"][k]
                for key in ("u","rows"):
                    values[key].append(pair[prefix+key])
                d = pair[prefix+"d"]
                assert np.count_nonzero(d)==np.count_nonzero(d[active])
                values["d"].append(d[active])
    fields = {key:np.asarray(arr) for key,arr in values.items()}
    with TemporaryDirectory(dir=folder) as scratch:
        dest = Path(scratch)
        np.savez_compressed(dest/"fields",**{k:encode(fields[k]) for k in ("u","rows")})
        with np.load(dest/"fields.npz") as check:
            for key in check.files:
                equal(fields[key],decode(check[key]))
        if not (folder/"phase.npz").exists():
            np.savez_compressed(dest/"phase",rows=active,phase=fields["d"],shape=nphase)
            (dest/"phase.npz").replace(folder/"phase.npz")
        with np.load(folder/"phase.npz") as check:
            equal(check["phase"],fields["d"])
            assert np.array_equal(active,check["rows"])
        retain_history(folder,dest)
        for name in ("fields.npz","history.npz"):
            (dest/name).replace(folder/name)

    # Only the cumulative local point diagnostic between full checkpoints
    # needs reconstruction. The exact station histories, rates, phase,
    # mixed fields, reactions and all formation witnesses are retained.
    print("Verified",folder.relative_to(root),steps,"steps",sum(p.stat().st_size for p in inputs),
          "bytes of temporary pair files",flush=True)
    if plane is not None:
        from fields import test_roundtrip
        test_roundtrip(plane,folder)
        for p in inputs:
            p.unlink()


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("labels",nargs="+")
    parser.add_argument("--reduce",type=int,choices=(3,4),help="Check every field again with this mesh before removing temporary pairs")
    args = parser.parse_args()
    from hold_fe import ActivationPlane
    plane = ActivationPlane(n=args.reduce) if args.reduce else None
    for label in args.labels:
        reduce_block(root/label,plane)
