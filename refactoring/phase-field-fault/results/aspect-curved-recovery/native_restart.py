"""Verify a private ASPECT restart chain from its binary records, optionally extracting one parent."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from shutil import copyfile

import numpy as np

from hold_fe import root, write, wide
from retain import raw_bytes
from trials import archive, requests


def replay(data,last):
    start = archive/"native/coarse16"
    previous = raw_bytes(start/"native.bin")
    committed = raw_bytes(start/"committed.bin")
    for j in range(17,last+1):
        path = data/"native"/("prefix18" if j==18 else f"coarse{j}")
        assert (path/"complete").exists()
        flags,*times = (path/"replay.in").read_text().splitlines()
        assert tuple(map(float,flags.split()))==(1,1,0,1,0)
        assert list(map(float,times))==requests(archive/"coarse"/str(j))
        assert committed==raw_bytes(path/"restart.bin")
        a = np.frombuffer(previous,wide)
        b = np.frombuffer(raw_bytes(path/"start.bin"),wide)
        assert np.isfinite(a).all() and np.array_equal(a,b)
        assert np.array_equal(np.signbit(a),np.signbit(b))
        steps = np.loadtxt(path/"accepted.txt",dtype=wide,ndmin=2)
        opening = np.loadtxt(path/"opening.txt",dtype=wide)
        assert np.all(steps[:,[8,11,14]]==0) and np.all(steps[:,17]==opening[0])
        if j>17:
            assert np.array_equal(opening,totals)
        with np.load(path/"ledger.npz") as carried:
            totals = steps[-1,17:20]
            assert max(abs(totals-carried["totals"]))<1.e-9
        previous = raw_bytes(path/f"pair{len(steps)}.bin")
        committed = raw_bytes(path/"committed.bin")
        if j==18:
            stopped = data/"native/coarse18"
            assert not (stopped/"complete").exists()
            assert committed==raw_bytes(stopped/"permission14.bin")
            assert previous==raw_bytes(stopped/"pair14.bin")
            assert len(steps)==14 and steps[-1,2]<float(times[-1])
            refused = data/"native/refused15"
            assert (refused/"failure.txt").exists() and not (refused/"complete").exists()
            assert committed==raw_bytes(refused/"restart.bin")
            for source,destination in ((previous,"start.bin"),(raw_bytes(stopped/"pair15.bin"),"pair1.bin")):
                x = np.frombuffer(source,wide)
                y = np.frombuffer(raw_bytes(refused/destination),wide)
                assert np.array_equal(x,y) and np.array_equal(np.signbit(x),np.signbit(y))
            all_steps = np.loadtxt(stopped/"accepted.txt",dtype=wide)
            repeat = np.loadtxt(refused/"accepted.txt",dtype=wide)
            assert np.array_equal(all_steps[:14],steps) and np.array_equal(all_steps[14,8:],repeat[8:])
            assert np.array_equal(steps[-1,17:20],np.loadtxt(refused/"opening.txt",dtype=wide))
        yield dict(block=j,checked=len(a),time=float(steps[-1,2]),steps=len(steps),
                   binary=sha256(committed).hexdigest(),pair=sha256(previous).hexdigest(),
                   external=steps[-1,17]-opening[0])


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("last",type=int,choices=(17,18))
    p.add_argument("--data",type=Path,default=root)
    p.add_argument("--extract",type=Path,help="Fresh directory for one native parent and both ledgers")
    a = p.parse_args()
    rows = list(replay(a.data,a.last))
    write(root/"native_restart.csv",rows)
    if a.extract:
        source = a.data/"native"/("prefix18" if a.last==18 else "coarse17")
        a.extract.mkdir(parents=True)
        for f in ("committed.bin",f'pair{rows[-1]["steps"]}.bin'):
            (a.extract/f).write_bytes(raw_bytes(source/f))
        for f in ("end.npz","ledger.npz","accepted.txt","complete"):
            copyfile(source/f,a.extract/f)
    print(len(rows),"cold restarts",sum(r["checked"] for r in rows),"matching physical values and signs")
