"""Reversibly group the disposable per-pair npz files of a completed FE block."""
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import sys

import numpy as np


def transform(name,x):
    if not x.ndim or x.size<2:
        return x
    bits = x.ravel().view(np.uint8).reshape(x.size,-1)
    # Reflect each free velocity component separately on the 36 × 24 Q2 grid.
    # This predictor only changes compressibility. There is no equality assumption.
    chunks = np.split(bits,[71*47,2*71*47]) if name in ("eu","mu") else [bits]
    for raw in chunks:
        k = len(raw)//2
        raw[:k] ^= raw[::-1][:k]
    return x


def collect(paths,archive):
    layout,parts,shapes = {},{},{}
    for path in paths:
        with np.load(path) as z:
            for name,x in z.items():
                assert x.flags.c_contiguous and x.dtype.kind in "fiu"
                assert layout.setdefault(name,x.dtype.str)==x.dtype.str
                parts.setdefault(name,[]).append(transform(name,x).tobytes())
                shapes.setdefault(name,[]).append(x.shape)
            assert z.files==list(layout)
    signature = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    description = json.dumps((signature,layout,shapes))
    arrays = {}
    for name,dtype in layout.items():
        n = np.dtype(dtype).itemsize
        x = np.frombuffer(b"".join(parts[name]),np.uint8).reshape(-1,n)
        arrays[name] = x.T.copy()
    np.savez_compressed(archive,description=description,**arrays)


def reconstruct(archive):
    with np.load(archive) as z:
        signature,layout,shapes = json.loads(z["description"].item())
        fields = {name:z[name].T.copy().view(dtype).ravel() for name,dtype in layout.items()}
    index = dict.fromkeys(layout,0)
    for i,(name,sha) in enumerate(signature.items()):
        assert name==f"pair{i+1}.npz"
        arrays = {}
        for key,value in fields.items():
            shape = shapes[key][i]
            n = int(np.prod(shape,dtype=int))
            a = index[key]
            arrays[key] = transform(key,value[a:a+n].reshape(shape))
            index[key] += n
        stream = io.BytesIO()
        np.savez_compressed(stream,**arrays)
        raw = stream.getvalue()
        assert hashlib.sha256(raw).hexdigest()==sha
        yield archive.parent/name,raw


def pack(folder,mode):
    assert mode in ("test","compact","expand")
    assert (folder/"complete").is_file() and folder.resolve().parent.parent==Path(os.environ["t"])
    assert (folder/"attempts.csv").is_file() and (folder/"end.npz").is_file()
    archive = folder/"intermediate.npz"
    if mode=="expand":
        for path,raw in reconstruct(archive):
            if not path.exists():
                with path.open("xb") as output:
                    output.write(raw)
            assert path.read_bytes()==raw
        return
    with (folder/"cost.csv").open() as stream:
        count = int(next(csv.DictReader(stream))["steps"])
    paths = [folder/f"pair{i}.npz" for i in range(1,count+1)]
    if not archive.exists():
        collect(paths,archive)
    total = 0
    for path,(stored,raw) in zip(paths,reconstruct(archive),strict=True):
        assert path==stored and path.read_bytes()==raw
        total += len(raw)
    print(folder,total,archive.stat().st_size,"exact byte reconstruction",flush=True)
    if mode=="compact" and archive.stat().st_size<total:
        for path in paths:
            path.unlink()


if __name__=="__main__":
    for item in sys.argv[2:]:
        pack(Path(os.environ["t"])/item,sys.argv[1])
