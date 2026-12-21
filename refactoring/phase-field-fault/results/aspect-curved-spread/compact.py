"""Losslessly compress closed native diagnostics after audit. Leave restart files in place."""
from pathlib import Path
import gzip
import os
import re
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


def share_exact(reference,current):
    """Only closed dumps in this scratch tree can share storage. Preserve every padding byte."""
    if reference.is_file() and current.is_file() and not current.samefile(reference):
        if current.read_bytes()==reference.read_bytes():
            duplicate = current.with_suffix(".link")
            os.link(reference,duplicate)
            os.replace(duplicate,current)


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
    share_exact(root/"native/cold32/stage/geometry0.txt.gz",stage/"geometry0.txt.gz")
    index = re.fullmatch(r"(?:free-)?(coarse|fine)([0-9]+)",name)
    if index and int(index[2])>1:
        previous = folder.parent/f"{index[1]}{int(index[2])-1:02}"
        share_exact(previous/"committed.bin",folder/"restart.bin")
    print(name,len(size),*(sum(col) for col in zip(*size)),flush=True)


def unpack_dump(archive):
    """Restore all 16 bytes of each native long double, including storage padding."""
    from compression import zstd
    import numpy as np
    bits = np.frombuffer(zstd.decompress(archive.read_bytes()),np.uint8)
    return bits.reshape(16,-1).T.copy().tobytes()


def pack_closed(root,name):
    """For long runs, store closed intermediate pairs by byte plane after comparisons."""
    from compression import zstd
    import numpy as np
    folder = root/"native"/name
    assert root.is_absolute() and folder.parent==root/"native" and not folder.is_symlink()
    assert (folder/"complete").is_file() or (folder/"split.csv").is_file()
    assert (folder/"committed.bin").is_file()
    saved = 0
    for path in sorted(folder.glob("pair*.bin.gz")):
        archive = path.with_suffix(".zst")
        source = path.read_bytes()
        binary = gzip.decompress(source)
        if not archive.exists():
            bits = np.frombuffer(binary,np.uint8).reshape(-1,16)
            with archive.open("xb") as stream:
                stream.write(zstd.compress(bits.T.copy(),level=3))
        assert unpack_dump(archive)==binary
        assert gzip.compress(binary,compresslevel=1)==source
        saved += len(source)-archive.stat().st_size
        path.unlink()
    print(name,"closed pair bytes saved",saved,flush=True)


def expand(root,name):
    folder = root/"native"/name
    assert root.is_absolute() and folder.parent==root/"native"
    for path in [*folder.glob("pair*.bin.zst"),*folder.glob("pair*.bin.gz"),*(folder/"stage").glob("*.gz")]:
        original = path.with_suffix("")
        binary = unpack_dump(path) if path.suffix==".zst" else gzip.decompress(path.read_bytes())
        if not original.exists():
            with original.open("xb") as stream:
                stream.write(binary)
        assert original.read_bytes()==binary


if __name__=="__main__":
    commands = {"--expand":expand,"--pack-closed":pack_closed}
    args = sys.argv[1:]
    command = commands[args.pop(0)] if args and args[0] in commands else compact
    for run in args:
        command(Path(os.environ["t"]),run)
