"""Losslessly compress closed native diagnostics after audit. Leave restart files in place."""
from pathlib import Path
import gzip
import os
import sys


def replace_with_compressed(path):
    binary = path.read_bytes()
    target = path.with_suffix(path.suffix+".gz")
    if not target.exists():
        with target.open("xb") as stream:
            stream.write(gzip.compress(binary,compresslevel=1))
    assert gzip.decompress(target.read_bytes())==binary
    path.unlink()
    return len(binary),target.stat().st_size


def compact(root,name):
    folder = root/"native"/name
    assert root.is_absolute() and folder.parent==root/"native"
    assert (folder/"committed.bin").is_file() and not folder.is_symlink()
    if name.startswith("cold"):
        assert (folder/"start.bin").exists()
    else:
        assert (folder/"complete").exists() or (folder/"split.csv").exists()
    stage = folder/"stage"
    paths = [stage/p for p in ("geometry0.txt","parameters.json","parameters.prm","step0000.bin","step0001.bin")]
    # Keep both sides of the split and the last step available for an immediate restart.
    if (folder/"accepted.txt").stat().st_size:
        n = len((folder/"accepted.txt").read_text().splitlines())
        keep = {int(f.stem.removeprefix("permission"))+j
                for f in folder.glob("permission*.bin") for j in (0,1,2)}
        if name.startswith("across"):
            keep.update((n-2,n-1))
        if name.endswith("01"):
            keep.update((1,2))
        paths += [folder/f"pair{i}.bin" for i in range(1,n) if i not in keep]
    size = [replace_with_compressed(p) for p in paths if p.exists()]
    # A closed process has no further writers. Store identical geometry
    # dumps from these private cases only once, after comparing every byte.
    common = root/"native/cold32/stage/geometry0.txt.gz"
    current = stage/"geometry0.txt.gz"
    if common.is_file() and current.is_file() and not current.samefile(common):
        if current.read_bytes()==common.read_bytes():
            duplicate = current.with_suffix(".link")
            os.link(common,duplicate)
            os.replace(duplicate,current)
    print(name,len(size),*(sum(col) for col in zip(*size)),flush=True)


def expand(root,name):
    folder = root/"native"/name
    assert root.is_absolute() and folder.parent==root/"native"
    for path in [*folder.glob("pair*.bin.gz"),*(folder/"stage").glob("*.gz")]:
        original = path.with_suffix("")
        binary = gzip.decompress(path.read_bytes())
        if not original.exists():
            with original.open("xb") as stream:
                stream.write(binary)
        assert original.read_bytes()==binary


if __name__=="__main__":
    command = expand if "--expand" in sys.argv else compact
    for run in sys.argv[1:]:
        if run!="--expand":
            command(Path(os.environ["t"]),run)
