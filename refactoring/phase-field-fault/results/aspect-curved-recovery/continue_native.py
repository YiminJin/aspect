"""Replay unsplit hold targets in the frozen one-rank ASPECT binary on its own restart."""
import argparse
import gzip
from hashlib import sha256
from pathlib import Path
from shutil import copyfile, disk_usage
from time import perf_counter

import numpy as np

from native_hold import (ActivationPlane, cases, costs, hold_audit, incoming, peak, root, runs,
                         store_phase, wide, write)
from common import as_trial, native_read, recover, save, gate, check_pair
from native_audit import permission, audit_stage
from trials import archive, requests
from evidence import retain_history
from retain import pack_native
from hold_fe import trace, read
from comparison import frames
from full_compare import match


def opening():
    """The 31 µs native pair, its ledger and the unmodified private program."""
    for line in (archive/"private.sha256").read_text().splitlines():
        digest,relative = line.split()
        if relative.startswith("seed/") or relative=="fixed/replay/aspect":
            path = root/relative if relative.startswith("fixed/") else root/"fixed"/relative
            assert sha256(path.read_bytes()).hexdigest()==digest
    source = archive/"native/coarse16"
    folder = runs/"coarse16"
    folder.mkdir(parents=True,exist_ok=True)
    for name in ("end.npz","ledger.npz"):
        if not (folder/name).exists():
            copyfile(source/name,folder/name)
        assert (folder/name).read_bytes()==(source/name).read_bytes()
    for name in ("committed.bin","accepted.txt","native.bin"):
        content = gzip.decompress((source/(name+".gz")).read_bytes())
        if name=="native.bin":
            name = f'pair{len((folder/"accepted.txt").read_text().splitlines())}.bin'
        if not (folder/name).exists():
            with (folder/name).open("xb") as stream:
                stream.write(content)
        assert (folder/name).read_bytes()==content


def compress(filename):
    """Retain the entire native long double dump, including padding."""
    pack_native(filename,filename.parent)
    filename.unlink()


def close(folder):
    """Only compact closed scratch data. Preserve the last native pair for the next run."""
    assert folder.parent==runs and (folder/"complete").is_file()
    with (folder/"accepted.txt").open() as stream:
        n = len(stream.readlines())
    for f in folder.glob("*.bin"):
        if f.name not in ("committed.bin",f"pair{n}.bin"):
            compress(f)
    for f in (folder/"stage").glob("*.bin"):
        compress(f)
    target = folder/"dense"
    target.mkdir()
    retain_history(folder,target)
    (target/"history.npz").replace(folder/"history.npz")
    target.rmdir()


def compare_scratch(o, prior, folder):
    """Only after the solver exits, compare the two independently localized continuations."""
    index = folder.name.removeprefix("coarse").removeprefix("prefix")
    saved = archive/"coarse"/index
    for name in ("stages.csv.gz","targets.txt"):
        if name.endswith(".gz"):
            assert read(prior/name)==read(saved/name)
        else:
            assert (prior/name).read_bytes()==(saved/name).read_bytes()
    a,b = trace(prior),trace(saved)
    assert a.keys()==b.keys() and all(np.array_equal(a[k],b[k]) for k in a)
    # The 20C.10 frame reader checks byte hashes when unbundling the archived mixed solutions.
    match(o,prior,folder,root/"comparisons"/f"native-{index}.csv.gz",
          reader=frames,verified_prefix=folder.name=="prefix18")


def audit(o, folder, previous, target, prior=None, stopped=None):
    """Form the uncondensed equations even at both sides of a local veto."""
    start = perf_counter()
    stream = incoming(o,folder,previous)
    save(folder/"start",stream.pair,stream.pending)
    times = np.loadtxt(folder/"accepted.txt",dtype=wide,ndmin=2)
    before = np.loadtxt(folder/"opening.txt",dtype=wide)
    events = []
    for step,ledger in enumerate(times,1):
        native = native_read(folder/f"pair{step}.bin",o)
        trial = as_trial(native)
        old = stream.pair[1]
        event = permission(o,folder,old,native,ledger)
        if event:
            denied = as_trial(native_read(folder/f"rejected{step-1}.bin",o))
            records = list(check_pair(o,old,denied,recover(o,old),restricted=True))
            assert gate(o,old.theta>0,denied[3])[0]<0 and records[-1][0]["minimum"]<0
            event["veto"] = records[-1][0]["minimum"]
            events.append(event)

        def inspect(k,row,s,fields,capacity,prior,totals,held):
            audit_stage(o,folder.name,step,k,native,prior,s,fields,capacity,row,ledger,before)
            row["accumulated"] = peak(totals-ledger[17:20]) if k else 0.
            assert row["accumulated"]<1.e-9

        stream.accept(trial,native.pending,step,inspect)
        before = ledger[17:20]
    expected = sorted([*target,*[float(e["low"]) for e in events]])
    assert np.array_equal(expected,times[:,2].astype(float))
    assert len(events)==len(list(folder.glob("formation*.txt")))
    if events:
        write(folder/"events.csv",events)
    stream.store(folder)
    hold_audit(folder)
    if stopped is None:
        cost = costs(folder)
    else:
        # Charge the entire process once, including all rows beyond the verified prefix.
        cost = costs(stopped)
        assert len(times)<cost["steps"] and len(stream.pending)>0
        cost.update(reported_steps=cost["steps"],reported_time=cost["time"],prefix_factors=int(times[-1,5]),
                    prefix_pairs=int(times[-1,3]),steps=len(times),time=times[-1,2],run=folder.name)
    cost["audit"] = perf_counter()-start
    write(folder/"cost.csv",[cost])
    print("Native audit",cost,flush=True)
    if prior:
        compare_scratch(o,prior,folder)
    (folder/"complete").touch()
    store_phase(folder,o)
    close(folder)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("first",type=int)
    p.add_argument("last",type=int)
    p.add_argument("--prior-scratch",type=Path,help="Optional 20C.10 mixed fields for post-solve comparisons")
    a = p.parse_args()
    assert 17<=a.first<=a.last<=18  # No reuse of the independently failed block.
    opening()
    for j in range(a.first,a.last+1):
        previous = f"coarse{j-1}"
        assert j==17 or (runs/previous/"complete").is_file()
        name = f"coarse{j}"
        folder = runs/name
        assert disk_usage(root).free>950_000_000 and not (folder/"complete").exists()
        times = requests(archive/"coarse"/str(j))
        if not folder.exists():
            print("Starting",name,len(times),times[-1],flush=True)
            cases.aspect(name,"handoff",times,restart=runs/previous/"committed.bin",free=True)
        assert "Private TR-BDF2 replay complete" in (folder/"run.log").read_text()
        prior = a.prior_scratch/"coarse"/str(j) if a.prior_scratch else None
        audit(ActivationPlane(),folder,previous,times,prior)
        # Only after confirming the next cold restart is it safe to close
        # the two raw scratch copies from the preceding completed run.
        if j>17:
            for path in (runs/previous).glob("*.bin"):
                compress(path)
