"""Recheck restarts, time proposals and native agreement from the retained, reduced records."""
import numpy as np

from hold_fe import corner, data, peak, read, trace, wide, write
from inspect_records import read_text
from native_audit import confirm_restart
from campaign import native_blocks, failed_match


def ledger(folder):
    return np.loadtxt(read_text(folder,"accepted.txt").splitlines(),dtype=wide,ndmin=2)


def beginning(folder,previous):
    """Each restart must reproduce the incoming clocks, fields and grant exactly."""
    with np.load(folder/"start.npz") as now,np.load(previous/"end.npz") as old:
        for k in now.files:
            assert np.array_equal(now[k],old[k]),(folder,previous,k)
            assert np.array_equal(np.signbit(now[k]),np.signbit(old[k])),(folder,k)


def permission_restarts(folder):
    if not (folder/"events.csv").is_file():
        return
    before = ledger(folder)
    for record in read(folder/"events.csv"):
        j = int(record["step"])
        path = folder.with_name(folder.name+"-permission"+str(j))
        if not path.exists():
            assert j==len(before)
            continue
        results = ledger(path)
        assert np.array_equal(results[:,8:],before[j:j+len(results),8:])
        assert np.array_equal(np.loadtxt(path/"opening.txt",dtype=wide),before[j-1,17:20])
        row, = read(path/"split.csv")
        assert int(row["grants"])==len(record["keys"].split()) and int(row["equal_values"])>0
        assert int(row["steps"])==len(results) and wide(row["work_difference"])==0


def cross_corner(native):
    first,stop = (ledger(native/k) for k in ("coarse01","ramp45"))
    assert stop[-1,2]==corner and first[0,1]>corner and np.all(first[:,[8,11,14]]==0)
    for name in ("across","rollback"):
        path = native/name
        result = ledger(path)
        split, = read(path/"split.csv")
        assert int(split["equal"])>0
        assert np.array_equal(result[-2:,8:],first[:2,8:])
        if name=="across":
            assert np.array_equal(result[:-2,8:],stop[:,8:])
        else:
            assert float(split["veto"])==first[2,2]
            confirm_restart(path/"start.bin",path/"after.bin")
        for k in ("hold1.bin","hold2.bin"):
            confirm_restart(path/k,native/"coarse01"/k)


def contrast(folder,reference):
    left,right = trace(folder),trace(reference)
    for k in ("time","keys"):
        assert np.array_equal(left[k],right[k])
    assert np.array_equal(left["masks"][:,:2],right["masks"][:,:2])
    assert np.array_equal(np.isfinite(left["birth"]),np.isfinite(right["birth"]))
    both = np.isfinite(left["birth"])
    if (folder/"common_stages.csv.gz").exists():
        errors = read(folder/"common_stages.csv.gz")
        for j,row in enumerate(errors):
            live = both[j]
            gap = peak(left["birth"][j,live]-right["birth"][j,live])
            assert gap==wide(row["origins"])>0
    else:
        assert np.array_equal(left["birth"][both],right["birth"][both])
    return {k:peak(left[k]-right[k]) for k in
            ("slip","travel","theta","V","f","friction","radiation","C","D")}


def free_search(folder):
    fixed = folder.with_name(folder.name.removeprefix("free-"))
    ref = trace(fixed)["time"]
    trial = trace(folder)["time"]
    assert len(trial)==len(ref)
    clocks = read(folder/"clocks.csv")
    assert np.array_equal(trial,[float(r["time"]) for r in clocks])
    assert np.array_equal(ref,[float(r["recorded"]) for r in clocks])
    overlap = read(folder/"overlap.csv")
    count = sum(int(r["equal"]) for r in overlap)
    assert count>0
    matches = read(fixed/"events.csv")
    for r,f in zip(read(folder/"events.csv"),matches,strict=True):
        assert r["keys"]==f["keys"] and r["ties"]==f["ties"]
        low,high = [float(r[k])-float(f[k]) for k in ("low","high")]
        yield dict(run=folder.name,low=r["low"],high=r["high"],keys=len(r["keys"].split()),
                   ties=r["ties"],n_times=len(ref),differences=np.count_nonzero(ref!=trial),
                   max_dt=peak(trial-ref),fixed_low=f["low"],
                   fixed_high=f["high"],low_gap=low,high_gap=high,equal=count)


def retry_checks(location,paths,output):
    """Identify the common accepted history before changing a clock or an initial guess."""
    cases = [("fine/06a","fine/06"),("mesh48/14a","mesh48/14"),("time48/14a","time48/14")]
    findings = []
    for source,replay in cases:
        if replay not in paths[replay.split("/")[0]]:
            continue
        first,second = location/source,location/replay
        rows = read(first/"stages.csv.gz")
        assert read(second/"stages.csv.gz")[:len(rows)]==rows
        assert "ArithmeticError: ('Newton'" in (first/"failure.txt").read_text()
        prefix = len(rows)
        full = trace(second)
        partial = trace(first)
        columns = np.searchsorted(full["keys"],partial["keys"])
        assert np.array_equal(full["keys"][columns],partial["keys"])
        for key,value in partial.items():
            if key!="keys":
                repeated = full[key][:prefix]
                if key not in ("masks","time"):
                    repeated = repeated[:,columns]
                assert np.array_equal(value,repeated),key
        if (second/"initial_guess.csv").exists():
            assert (first/"targets.txt").read_bytes()==(second/"targets.txt").read_bytes()
            for entry in read(second/"initial_guess.csv"):
                assert int(entry["recovered"]) and 0<float(entry["fraction"])<1
                assert float(entry["first"])*float(entry["second"])<0
                findings.append(dict(source=source,replay=replay,prefix=prefix,**entry))
        else:
            findings.append(dict(source=source,replay=replay,prefix=prefix))
    if "mesh48/14" in paths["mesh48"]:
        for name in ("midpoint","secant","root"):
            trial = location/"probes"/name
            beginning(trial,location/"mesh48/14a")
            entry = read(trial/"initial_guess.csv")[0]
            assert int(entry["recovered"])==int(name=="root")
        # The restarted suffix and the complete repeat must have the
        # same trajectory. The change-from-opening diagnostic uses a
        # different time origin on these two runs.
        restarted = trace(location/"probes/root")
        repeat = trace(location/"mesh48/14")
        n = len(restarted["time"])
        for k,x in restarted.items():
            if k!="change":
                assert np.array_equal(x,repeat[k] if k=="keys" else repeat[k][-n:]),k
    write(output/"retry.csv",findings)


def verify(location,paths,output):
    retry_checks(location,paths,output)
    for name,blocks in paths.items():
        if name=="native":
            continue
        parent = data/"states"/name/"45" if name in ("coarse","fine") else location/name/"09"
        for block in blocks:
            beginning(location/block,parent)
            parent = location/block
    native = location/"native"
    if (native/"corner.csv").exists():
        cross_corner(native)
    comparisons,search = [],[]
    previous = data/"states/@coarse/33"
    for path in native_blocks()+paths.get("native",[]):
        folder = location/path
        if folder.name.startswith("free-"):
            search.extend(free_search(folder))
            if path in paths["native"]:
                # The cross-code test on the prescribed clock failed.
                # Both continuations start at the same accepted instant.
                fixed = location/failed_match
                for trial in (folder,fixed):
                    beginning(trial,previous)
                    opening = np.loadtxt(trial/"opening.txt",dtype=wide)
                    assert np.array_equal(opening,ledger(previous)[-1,17:20])
                permission_restarts(fixed)
                failed, = read(fixed/"restart.csv")
                assert int(failed["equal"])>0 and failed["previous"]==previous.name
                assert wide(failed["work"])<1.e-9
                write(output/"failed_native_match.csv",
                      [dict(path=failed_match,**contrast(fixed,location/"coarse/15"))])
                previous = folder
            continue
        beginning(folder,previous)
        restart, = read(folder/"restart.csv")
        if folder.name=="ramp34":
            incoming = data/"blocks/@coarse/33"
        else:
            incoming = previous
            assert int(restart["equal"])>0 and restart["previous"]==incoming.name
        assert np.array_equal(np.loadtxt(folder/"opening.txt",dtype=wide),ledger(incoming)[-1,17:20])
        assert wide(restart["work"])<1.e-9
        reference = (data/"blocks/coarse" if folder.name.startswith("ramp") else location/"coarse")
        reference /= folder.name[-2:]
        permission_restarts(folder)
        common = int((folder/"common_stages.csv.gz").exists())
        comparisons.append(dict(path=path,restart=restart["equal"],independent_birth=common,
                                **contrast(folder,reference)))
        previous = folder
    write(output/"native_histories.csv",comparisons)
    write(output/"native_search.csv",search)
