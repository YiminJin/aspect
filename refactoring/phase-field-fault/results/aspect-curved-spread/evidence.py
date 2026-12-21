"""Collect an explicit list of audited intervals. Never infer success from directory names."""
from pathlib import Path
import gzip
import os
import shutil
import sys

import numpy as np

from common import ActivationPlane, root, read, write, wide, trace, mirror_bits
from balance20 import failed_margins, reassemble_margins
from reach20 import Guide, folder

destination = Path(os.environ.get("export20",root/"evidence"))


def copy(path,target):
    target.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(path,target)
    assert path.read_bytes()==target.read_bytes()


def compress(path,target):
    target.parent.mkdir(parents=True,exist_ok=True)
    raw = path.read_bytes()
    target.write_bytes(gzip.compress(raw,compresslevel=6,mtime=0))
    assert gzip.decompress(target.read_bytes())==raw


def retain_history(path,dest):
    """Keep all ten x87 value bytes, arranging equal-significance bytes together."""
    observed = trace(path)
    archive = {}
    for name,x in observed.items():
        if x.dtype==wide:
            assert x.itemsize==16 and np.finfo(wide).nmant==63 and np.little_endian
            if name=="travel" and np.array_equal(x,observed["slip"]) and np.array_equal(
                    np.signbit(x),np.signbit(observed["slip"])):
                archive["identical_travel"] = True
                continue
            bits = x.copy(order="C").view(np.uint8).reshape(*x.shape,16)
            mirror_bits(bits)
            archive[name+"_paired80"] = np.moveaxis(bits[...,:10],-1,0)
        else:
            archive[name] = x
    np.savez_compressed(dest/"history",**archive)
    restored = trace(dest)
    assert restored.keys()==observed.keys()
    for key,x in observed.items():
        assert np.array_equal(x,restored[key])
        assert np.array_equal(np.signbit(x),np.signbit(restored[key]))


def snapshot(path,target,step):
    file = f"pair{step}.npz"
    if (path/file).is_file():
        copy(path/file,target/file)
    else:
        from pack_pairs import reconstruct
        raw = next(raw for frame,raw in reconstruct(path/"intermediate.npz") if frame==path/file)
        target.mkdir(exist_ok=True,parents=True)
        (target/file).write_bytes(raw)
        assert (target/file).read_bytes()==raw


def collect(label,first,last):
    native = label.startswith("@")
    free = label.startswith("@free-")
    output = destination/"blocks"/label
    checkpoints = destination/"states"/label
    for i in range(first,last+1):
        path = folder(label,i)
        assert (path/"complete").exists(),path
        dest = output/f"{i:02}"
        context = checkpoints/f"{i:02}"
        for name in ("stages.csv.gz","cost.csv","levels.csv.gz","regions.csv.gz","ledger.npz"):
            copy(path/name,dest/name)
        retain_history(path,dest)
        if native:
            diagnostics = "clocks.csv" if free else "comparison.csv.gz"
            if free and (path/"overlap.csv").is_file():
                copy(path/"overlap.csv",dest/"overlap.csv")
            for name in (diagnostics,"replay.in","opening.txt"):
                copy(path/name,dest/name)
            for name in ("accepted.txt","run.log"):
                compress(path/name,dest/(name+".gz"))
        else:
            for name in ("targets.txt","attempts.csv"):
                copy(path/name,dest/name)
        if i==first:
            copy(path/"start.npz",dest/"start.npz")
        if i in (1,3,5,11,12,13,last) or (path/"events.csv").exists():
            copy(path/"end.npz",context/"end.npz")
            if native:
                compress(path/"committed.bin",context/"committed.bin.gz")
        if (path/"events.csv").exists():
            copy(path/"events.csv",dest/"events.csv")
            for j,event in enumerate(read(path/"events.csv"),1):
                k = int(event["step"])
                if native:
                    compress(path/f"permission{k}.bin",context/f"permission{k}.bin.gz")
                    # A full accepted parent, candidate and first positive successor make
                    # the uncondensed sign and incidence checks independent of scratch.
                    for step in (k-1,k,k+1):
                        name = f"pair{step}.bin" if step else "start.bin"
                        target = context/(name+".gz")
                        if (path/name).exists():
                            compress(path/name,target)
                        else:
                            copy(path/(name+".gz"),target)
                    if free:
                        name = f"rejected{k-1}.bin"
                        compress(path/name,context/(name+".gz"))
                        # If localization changed either clock, keep the complete
                        # native suffix so the FE solver can take those times too.
                        clocks = read(path/"clocks.csv")
                        if any(float(c["deviation"]) for c in clocks):
                            for step in range(k+2,len(clocks)//2+1):
                                name = f"pair{step}.bin"
                                dump = path/name
                                if dump.exists():
                                    compress(dump,context/(name+".gz"))
                                else:
                                    copy(path/(name+".gz"),context/(name+".gz"))
                    suffix = int(np.loadtxt(path/"accepted.txt",dtype=wide,ndmin=2)[k-1,3])
                    name = f"formation{suffix}.txt"
                    copy(path/name,context/name)
                    for label2 in ("low","high"):
                        f = f"{label2}{suffix}.bin"
                        compress(path/f,context/(f+".gz"))
                else:
                    copy(path/"cold.csv",dest/"cold.csv")
                    for test in ("low","high","rejected"):
                        f = f"{test}{j}.npz"
                        copy(path/f,context/f)
                    if k==1:
                        copy(path/"start.npz",context/"start.npz")
                    for index in range(max(1,k-1),k+2):
                        snapshot(path,context,index)
        # Retain the parent and both stages at the large force gaps,
        # travel crossings and loss and recovery of phase motion.
        instants = {3:(5.869665291308792e-6,5.8875e-6),6:(6.00625e-6,),
                    12:(6.328125e-6,),17:(6.5921875e-6,),22:(6.8181027913087914e-6,),
                    33:(7.358727791308792e-6,),
                    45:(7.98723e-6,7.997790291308792e-6)}
        if not native and i in instants:
            with np.load(path/"history.npz") as h:
                times = h["time"]
            for instant in instants[i]:
                k = int(np.searchsorted(times,instant))//2+1
                for index in (k-1,k):
                    snapshot(path,context,index)


def retain_pause(name):
    """Keep the first common observation of a brief hold missed on the coarser clock."""
    rows = read(root/name)
    holds = {r["time"] for r in rows if r["label"]=="fine" and wide(r["increment"])==0}
    moves = {r["time"] for r in rows if r["label"]=="coarse" and wide(r["increment"])>0}
    first = min(holds & moves,key=float)
    index = rows[0]["index"]
    for label in sorted({r["label"] for r in rows}):
        path = root/label/index
        with np.load(path/"history.npz") as h:
            j, = np.flatnonzero(h["time"]==float(first))
        for step in (j//2,j//2+1):
            snapshot(path,destination/"states"/label/index,step)


def controls():
    write(destination/"sections.csv",Guide().describe())
    for name in ("python32","python64","history64"):
        path = root/(name+"_cross")
        for filename in ("cost.csv","split.csv","formation.csv"):
            copy(path/filename,destination/"split"/name/filename)
    for name in ("across32","across64"):
        path = root/"native"/name
        for filename in ("cost.csv","split.csv","opening.txt","replay.in"):
            copy(path/filename,destination/"split"/name/filename)
        for filename in ("accepted.txt","run.log"):
            compress(path/filename,destination/"split"/name/(filename+".gz"))
    for path in sorted((root/"native").glob("*-permission*")):
        for filename in ("split.csv","replay.in","opening.txt","accepted.txt"):
            copy(path/filename,destination/"split"/path.name/filename)
    for name in ("release.csv","arrest.csv","offset.csv","pause37.csv","pause41.csv"):
        if (root/name).is_file():
            copy(root/name,destination/"balance"/name)
            if name.startswith("pause"):
                retain_pause(name)
    for path in sorted((root/"comparisons").glob("*.csv.gz")):
        copy(path,destination/"comparisons"/path.name)
    for labels,index,record in failed_margins(destination):
        for label in labels:
            path = root/label/index
            with np.load(path/"history.npz") as h:
                j, = np.flatnonzero(h["time"]==float(record["time"]))
            snapshot(path,destination/"states"/label/index,j//2+1)
    write(destination/"reactions.csv",list(reassemble_margins(ActivationPlane(),destination)))


if __name__=="__main__":
    destination.mkdir(exist_ok=True)
    for item in sys.argv[1:]:
        if item=="controls":
            controls()
        else:
            label,first,last = item.split(":")
            collect(label,int(first),int(last))
