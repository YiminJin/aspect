"""Read the local Release checkpoint format without changing a single byte."""
import argparse
from hashlib import sha256
from pathlib import Path
import shutil
import struct
import time
import zlib

import numpy as np

from integrate import configuration, prior, wide


def header(path):
    """The native dump uses 16-byte x87 values. Skip unneeded components."""
    with path.open("rb") as stream:
        def take(n=1):
            a = np.fromfile(stream, wide, count=n)
            assert len(a) == n and np.isfinite(a).all()
            return a

        cursor, retry, n = take(3)
        pending = take(int(n)).astype(int)
        ties = take(int(take()[0])).astype(int)
        mid, sm, size = take(3)
        stream.seek((8079+3*7776+int(size)*200)*16, 1)
        end, se, count = take(3)
        assert size == count and retry == 0
        assert stream.tell() + (8079+3*7776+int(size)*200)*16 == path.stat().st_size
    return int(cursor), pending, ties, int(size), float(mid), float(end), float(sm), float(se)


def confirm(directory, native, targets, step, nominal=True):
    """Verify metadata, mesh, ASPECT zlib frame, v2 signature and growth payload."""
    info = (directory/"metadata.txt").read_text().split()
    assert info[:4:2] == ["time", "timestep_number"] and int(info[3]) == step+1
    assert info[4:6] == ["composition_bases", "4"] and "Bernstein" in info[-1]
    assert (directory/"mesh.info").read_text().split()[-5:] == ["5", "1", "1", "0", "864"]
    assert (directory/"mesh").stat().st_size == 69568
    assert (directory/"mesh_fixed.data").stat().st_size == 1392776
    packed = (directory/"resume.z").read_bytes()
    blocks, length, last, compressed = struct.unpack_from("<4I", packed)
    assert blocks == 1 and length == last and compressed == len(packed)-16
    payload = zlib.decompress(packed[16:])
    assert len(payload) == length

    signature = b"stationary growth v2"
    assert payload.count(signature) == 1
    offset = payload.index(signature)+len(signature)
    assert struct.unpack_from("<Q4dQ", payload, offset) == (4, -.25, -.09375, .09375, .25, len(targets))
    assert np.array_equal(np.frombuffer(payload, "<f8", len(targets), offset+48), targets)
    assert struct.unpack_from("<2d", payload, offset+48+8*len(targets)) == (82.e6/8.e-6, 8.e-6)

    cursor, pending, ties, size, mid, end, sm, se = header(native)
    assert cursor == np.searchsorted(targets, end, side="right")
    if nominal and cursor < len(targets):
        assert float(info[1]) == targets[cursor], (info, targets[cursor])
    assert struct.pack("<Id", step, end) in payload
    # Walk both Boost binary stage records. Compare stored numbers, not
    # arbitrary padding bytes in the extended-precision representations.
    values = np.fromfile(native, wide)
    i = 4+len(pending)+len(ties)
    for t, shear, first in ((mid, sm, True), (end, se, False)):
        # Boost emits class metadata on the first Values vector only.
        marker = struct.pack("<dd", t, shear)+(bytes(5) if first else b"")
        position = payload.index(marker+struct.pack("<Q", 8079), offset)+len(marker)
        offset = position+8
        i += 3
        stations = i+8079+3*7776
        for n, dtype in ((8079, wide), (7776, wide), (7776, wide), (7776, "u1"),
                         (96*size, wide), (96*size, wide)):
            count, = struct.unpack_from("<Q", payload, position)
            assert count == n
            field = np.frombuffer(payload, dtype, n, position+8)
            assert np.array_equal(field, values[i:i+n])
            position += 8+field.nbytes
            i += n
            if dtype == "u1":
                i += 8*size
        assert struct.unpack_from("<I", payload, position)[0] == size
        position += 4
        for address in values[stations:stations+8*size].reshape(-1, 8):
            assert struct.unpack_from("<I", payload, position)[0] == address[0]
            assert np.array_equal(np.frombuffer(payload, wide, 7, position+4), address[1:])
            position += 116
    assert i == len(values)
    assert struct.unpack_from("<I", payload, position)[0] == cursor
    position += 4
    for ids in (pending, ties):
        assert struct.unpack_from("<Q", payload, position)[0] == len(ids)
        assert np.array_equal(np.frombuffer(payload, "<u4", len(ids), position+8), ids)
        position += 8+4*len(ids)
    return dict(step=step, time=end, target=cursor, proposal=info[1], size=size,
                pending=" ".join(map(str, pending)), ties=" ".join(map(str, ties)),
                sha256=sha256(packed).hexdigest())


def preserve(root, name, step, targets):
    source = root/name
    native = source/f"step{step:04d}.bin"
    destination = root/"parents"/name/str(step)
    if not destination.exists():
        slot = source/"restart"/f"{step%64+1:02d}"
        copy = destination.with_suffix(".copy")
        if not copy.exists():
            shutil.copytree(slot, copy)
        for file in slot.iterdir():
            assert file.read_bytes() == (copy/file.name).read_bytes()
        info = confirm(copy, native, targets, step)
        copy.rename(destination)
    else:
        info = confirm(destination, native, targets, step)
    print(name, "saved", info, flush=True)
    return info


def watch(root, name, available=False):
    spec = configuration(name)
    targets = list(spec.targets())
    folder = root/name
    corner = targets.index(spec.T)+1
    j, previous, outstanding, selected = 0, 0., False, set()
    records = []
    while True:
        # Snapshot i is complete when i+1 has published its own stage dump.
        if not (folder/f"step{j+1:04d}.bin").exists():
            log = (root/"logs"/name).read_text(errors="replace")
            if "Process 0 seconds" not in log:
                if available:
                    return
                time.sleep(12)
                continue
        cursor, pending, ties, size, mid, end, sm, se = header(folder/f"step{j:04d}.bin")
        assert cursor == np.searchsorted(targets, end, side="right")
        assert not j or previous < end <= targets[index]
        assert abs(mid-(previous+end)/2) <= np.spacing(end)
        assert abs(sm-spec.shear(mid)) < 1.e-6 and abs(se-spec.shear(end)) < 1.e-6
        if cursor in (corner, corner+1) and end == targets[cursor-1]:
            work = np.loadtxt(folder/"work.txt", max_rows=j, dtype=wide)
            if cursor == corner+1:
                assert previous == spec.T and work[-1, 1] == work[-2, 1]
            print(name, "corner check", j, cursor, previous, end, sm, se, work[-1, 1:], flush=True)
        if len(pending):
            print(name, "grant", j, end, cursor, pending, ties, flush=True)
            assert not outstanding and size == prior_size and index == cursor
            assert np.array_equal(np.unique(ties//9 % 36), pending)
            if end >= 36.9e-6:
                selected.update(range(j-2, j+2))
        if outstanding:
            assert size > prior_size and not len(pending)
        for k in sorted(i for i in selected if i <= j):
            records.append(preserve(root, name, k, targets))
            selected.remove(k)
            prior.save(root/"logs"/(name+"-parents.csv"), records)
        if cursor == len(targets):
            assert not selected and not len(pending)
            print(name, "complete", j, end, flush=True)
            return
        previous, index, prior_size, outstanding = end, cursor, size, bool(len(pending))
        j += 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("run", choices=["A", "D"])
    parser.add_argument("--step", type=int)
    parser.add_argument("--available", action="store_true", help="inspect only completed records, then return")
    args = parser.parse_args()
    if args.step is None:
        watch(args.root, args.run, args.available)
    else:
        preserve(args.root, args.run, args.step, list(configuration(args.run).targets()))
