"""Reduce closed scratch blocks only. Keep bitwise restarts and independently readable data."""
import argparse
import gzip
from pathlib import Path
import shutil

import numpy as np

from hold_fe import root, read
from evidence import retain_history
from campaign import plan, histories, series, witnesses, failed_match, peak_pairs


def copy(source,target):
    target.parent.mkdir(exist_ok=True,parents=True)
    if not target.exists():
        shutil.copyfile(source,target)
    assert target.read_bytes()==source.read_bytes(),source


def compress(source,target):
    target.parent.mkdir(exist_ok=True,parents=True)
    raw = source.read_bytes()
    if not target.exists():
        target.write_bytes(gzip.compress(raw,compresslevel=6,mtime=0))
    assert gzip.decompress(target.read_bytes())==raw


def start_record(source,dest):
    # Retain just the read-only opening fields used to rescore this block.
    # Every complete restart instead uses end.npz and ledger.npz together.
    names = ("md","ed","etime","eshear","eslip","etravel","ebirth","etheta","eV","ef","pending")
    with np.load(source) as f:
        if not dest.exists():
            np.savez_compressed(dest,**{k:f[k] for k in names})
        with np.load(dest) as check:
            for k in names:
                assert np.array_equal(f[k],check[k])


def retain(label,out):
    folder,dest = root/label,out/label
    native = folder.parent==root/"native"
    if label==failed_match:
        assert not (folder/"complete").exists()
        assert (folder/"comparison.csv.gz").exists() and (folder/"committed.bin").exists()
    else:
        assert (folder/"complete").is_file()!=(folder/"failure.txt").is_file(),folder
    dest.mkdir(parents=True,exist_ok=True)
    has_stages = (folder/"stages.csv.gz").exists()
    for filename in ("stages.csv.gz" if has_stages else "start.npz","cost.csv","ledger.npz","end.npz"):
        copy(folder/filename,dest/filename)
    for name in ("events.csv","attempts.csv","targets.txt","restart.csv","replay.in","opening.txt",
                 "comparison.csv.gz","common_stages.csv.gz","clocks.csv","overlap.csv","failure.txt","permission_test.csv",
                 "unaccepted.npz","cold.csv","iterations.csv","shorter.csv","initial_guess.csv"):
        if (folder/name).exists():
            copy(folder/name,dest/name)
    if (folder/"history.npz").exists():
        if not (dest/"history.npz").exists():
            retain_history(folder,dest)
        start_record(folder/"start.npz",dest/"start.npz")
    for pattern in ("low*.npz","high*.npz","rejected*.npz","formation*.txt"):
        for path in folder.glob(pattern):
            copy(path,dest/path.name)
    if native:
        for name in ("accepted.txt","run.log","committed.bin"):
            compress(folder/name,dest/(name+".gz"))
        for pattern in ("permission*.bin","low*.bin","high*.bin","rejected*.bin"):
            for path in folder.glob(pattern):
                compress(path,dest/(path.name+".gz"))
        if folder.name.startswith("free-"):
            event, = read(folder/"events.csv")
            step = int(event["step"])
            clocks = read(folder/"clocks.csv")
            different = any(float(row["deviation"])!=0 for row in clocks)
            final = len(clocks)//2 if different else step-1
            for j in range(step-1,final+1):
                keep_dump(folder/f"pair{j}.bin",dest/f"pair{j}.bin.gz")
    if (folder/"initial_guess.csv").exists():
        for retry in read(folder/"initial_guess.csv"):
            if int(retry["recovered"]):
                stages = read(folder/"stages.csv.gz")
                j, = [j for j,r in enumerate(stages[1::2],1) if float(r["time"])==float(retry["end"])]
                copy(folder/f"pair{j}.npz",dest/f"retry{j}.npz")
    if (folder/"phase.npz").exists():
        copy(folder/"phase.npz",dest/"phase.npz")
    print("Retained",label,flush=True)


def keep_dump(path,target):
    """Read the same native value array before or after scratch compression."""
    if path.exists():
        compress(path,target)
        return
    if path.with_suffix(".bin.gz").exists():
        raw = gzip.decompress(path.with_suffix(".bin.gz").read_bytes())
    else:
        from compact import unpack_dump
        raw = unpack_dump(path.with_suffix(".bin.zst"))
    if not target.exists():
        target.write_bytes(gzip.compress(raw,mtime=0))
    assert gzip.decompress(target.read_bytes())==raw


def retain_previous(label,out):
    folder = root/label
    n = int(read(folder/"cost.csv")[0]["steps"])
    if folder.parent==root/"native":
        for step,tag in ((n-1,"previous"),(n,"native")):
            source = folder/(f"pair{step}.bin" if step else "start.bin")
            target = out/label/(tag+".bin.gz")
            keep_dump(source,target)
    else:
        source = folder/(f"pair{n-1}.npz" if n>1 else "start.npz")
        if source.is_file():
            copy(source,out/label/"previous.npz")
        else:
            from pack_pairs import reconstruct
            raw = next(raw for pair,raw in reconstruct(folder/"intermediate.npz") if pair==source)
            (out/label/"previous.npz").write_bytes(raw)


def record_case(path,out):
    for name in ("split.csv","opening.txt","replay.in"):
        if (path/name).exists():
            copy(path/name,out/path.name/name)
    for name in ("accepted.txt","run.log"):
        compress(path/name,out/path.name/(name+".gz"))


def compliance_sample(out):
    """Keep the native rule used by the tightest relative C check."""
    folder = root/"native/coarse10"
    destination = out/"native/coarse10"
    keep_dump(folder/"pair14.bin",destination/"pair14.bin.gz")
    geometry = folder/"stage/geometry0.txt"
    source = geometry.open("rb") if geometry.exists() else gzip.open(geometry.with_suffix(".txt.gz"))
    with source:
        rows = [row for row in source if row.split(None,2)[1]==b"726"]
    assert len(rows)==156
    payload = b"".join(sorted(rows,key=lambda s:int(s.split()[0])))
    sample = destination/"section726.txt"
    if not sample.exists():
        sample.write_bytes(payload)
    assert sample.read_bytes()==payload


def collect(out):
    paths,loading,tests = plan()
    for name in ("coarse","fine"):
        copy(root/name/"corner.csv",out/name/"corner.csv")
    for key in loading:
        for name in ("seed.csv","grid.npz"):
            copy(root/key/name,out/key/name)
    for label in histories():
        retain(label,out)
    for label in histories():
        case = root/label
        if case.parent==root/"native" and not case.name.startswith("free-"):
            for path in case.parent.glob(case.name+"-permission*"):
                record_case(path,out/"native")
    if (root/"native/corner.csv").exists():
        copy(root/"native/corner.csv",out/"native/corner.csv")
        for name in ("across","rollback"):
            path = root/"native"/name
            dest = out/"native"/name
            record_case(path,out/"native")
            count = int(read(path/"split.csv")[0]["steps"])
            for j in (1,2):
                keep_dump(path/f"pair{count-2+j}.bin",dest/f"hold{j}.bin.gz")
                keep_dump(root/"native/coarse01"/f"pair{j}.bin",out/"native/coarse01"/f"hold{j}.bin.gz")
        for key in ("start","after","rejected"):
            keep_dump(root/"native/rollback"/(key+".bin"),out/"native/rollback"/(key+".bin.gz"))
    # Preserve the full incoming pair on both sides of the failed
    # comparison. The low and high states are already retained.
    event, = read(root/failed_match/"events.csv")
    pair = "pair"+str(int(event["step"])-1)
    keep_dump(root/failed_match/(pair+".bin"),out/failed_match/(pair+".bin.gz"))
    copy(root/"coarse/15"/(pair+".npz"),out/"coarse/15"/(pair+".npz"))
    for label,step in peak_pairs.items():
        for index in (step-1,step):
            pair = f"pair{index}.npz"
            copy(root/label/pair,out/label/pair)
    compliance_sample(out)
    for label in witnesses():
        retain_previous(label,out)
    for name,_,_,_ in tests:
        p = Path("comparisons")/(name+".csv.gz")
        copy(root/p,out/p)
    for path in (root/"tmp").glob("aspect-spread-check.*/logs/*"):
        copy(path,out/"preflight"/path.name)
    for name in ("corner.csv","ramp/reproduction.csv","private.sha256"):
        copy(root/name,out/name)
    for label in series("ramp",34,45):
        source = root/label
        for name in ("cost.csv","cold.csv","events.csv","attempts.csv","targets.txt"):
            if (source/name).exists():
                copy(source/name,out/label/name)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("labels",nargs="*")
    parser.add_argument("--output",type=Path,default=root/"reduced")
    args = parser.parse_args()
    if args.labels:
        for label in args.labels:
            retain(label,args.output)
    else:
        collect(args.output)
