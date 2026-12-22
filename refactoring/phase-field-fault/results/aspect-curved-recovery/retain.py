"""Retain closed local records. Never infer acceptance from the presence of a binary dump."""
import argparse
from compression import zstd
import gzip
import hashlib
import os
from pathlib import Path
import re
from shutil import copyfile

import numpy as np

from hold_fe import root, read


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def link(path, dest):
    assert path.is_file() and not path.is_symlink()
    dest.parent.mkdir(parents=True,exist_ok=True)
    if not dest.exists():
        if dest.parent.stat().st_dev==path.stat().st_dev:
            os.link(path,dest)
        else:
            copyfile(path,dest)
    assert path.samefile(dest) or digest(path)==digest(dest),dest


def raw_bytes(path):
    """Decode either kind of compressed dump or a live uncompressed copy."""
    if path.exists():
        return path.read_bytes()
    if (path.parent/(path.name+".gz")).exists():
        return gzip.decompress((path.parent/(path.name+".gz")).read_bytes())
    data = zstd.decompress((path.parent/(path.name+".zst")).read_bytes())
    return np.frombuffer(data,np.uint8).reshape(16,-1).T.copy().tobytes()


def pack_native(source, target):
    """Preserve all bytes, including x87 padding and the native restart headers."""
    raw = source.read_bytes()
    target.mkdir(exist_ok=True,parents=True)
    if len(raw)%16:
        dest = target/(source.name+".gz")
        if not dest.exists():
            with dest.open("xb") as f:
                f.write(gzip.compress(raw,compresslevel=5,mtime=0))
        assert gzip.decompress(dest.read_bytes())==raw
    else:
        dest = target/(source.name+".zst")
        if not dest.exists():
            with dest.open("xb") as f:
                bits = np.frombuffer(raw,np.uint8).reshape(-1,16)
                f.write(zstd.compress(bits.T.copy(),level=5))
        data = np.frombuffer(zstd.decompress(dest.read_bytes()),np.uint8)
        assert data.reshape(16,-1).T.copy().tobytes()==raw


def compact_stage(folder):
    """Retain ASPECT's setup record, including repeated geometry dumps, in closed scratch only."""
    assert folder.parent==root/"native"
    assert (folder/"complete").is_file() != (folder/"failure.txt").is_file()
    stage = folder/"stage"
    for source in sorted(stage.iterdir()):
        if source.suffix in (".zst",".gz") or source.stat().st_size<500_000:
            continue
        destination = source.with_name(source.name+".gz")
        raw = source.read_bytes()
        if not destination.exists():
            with destination.open("xb") as f:
                f.write(gzip.compress(raw,compresslevel=3,mtime=0))
        assert gzip.decompress(destination.read_bytes())==raw
        source.unlink()


def seal(folder, destination):
    """Save the generated records only. The private executable and plugin stay external."""
    target = destination/folder.relative_to(root)
    if (folder/"cost.csv").exists():
        assert (folder/"complete").exists()!=(folder/"failure.txt").exists()
        entries = read(folder/"cost.csv")
        assert len(entries)==1
        n = int(entries[0]["steps"])
        if folder.parent.name!="native":
            assert not list(folder.glob("pair*.npz"))
            assert not n or (folder/"fields.npz").is_file()
        else:
            assert len(raw_bytes(folder/"committed.bin"))>0
            count = sum(1 for p in folder.iterdir() if re.fullmatch(r"pair\d+\.bin(\.zst|\.gz)?",p.name))
            assert count==n
        for k in ("start.npz","end.npz","ledger.npz"):
            assert (folder/k).is_file()
    if folder.parent.name=="native" and (folder/"stage").exists():
        for path in sorted((folder/"stage").iterdir()):
            link(path,target/"stage"/path.name)
    for source in sorted(folder.iterdir()):
        if source.is_dir() or source.name=="libfinite_seed.release.so":
            continue
        if source.suffix==".bin":
            pack_native(source,target)
        else:
            link(source,target/source.name)


def record(root,dest,groups):
    for name in groups:
        directory = root/name
        assert directory.is_dir() and not directory.is_symlink()
        for child in sorted(directory.iterdir()):
            if child.is_dir():
                if name=="native" and child.name=="coarse16":
                    continue
                assert (child/"complete").exists() or (child/"failure.txt").exists(),child
                seal(child,dest)
            elif name=="guarded" and child.suffix==".csv":
                link(child,dest/name/child.name)
        print("Retained",name,flush=True)
    if "guarded" in groups:
        link(root/"prefix.csv",dest/"prefix.csv")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--compact-stage",action="store_true",help="Compress only closed native setup records")
    p.add_argument("destination",type=Path)
    p.add_argument("groups",nargs="+")
    a = p.parse_args()
    if a.compact_stage:
        assert a.destination==root/"native"
        for name in a.groups:
            compact_stage(a.destination/name)
    else:
        record(root,a.destination,a.groups)
