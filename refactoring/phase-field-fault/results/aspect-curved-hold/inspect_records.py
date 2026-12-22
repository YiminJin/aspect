"""Re-read the stored histories, tolerances, signs, origins, attempts and solver costs."""
from collections import defaultdict
import gzip

import numpy as np

from hold_fe import read, write, trace, wide, gamma, corner, peak
from common import checks
from campaign import failed_match
from entry_limits import limits


def numbers(row):
    return {k:wide(r) for k,r in row.items() if k in limits and r!=""}


def read_text(folder,name):
    if (folder/name).exists():
        return (folder/name).read_text()
    return gzip.decompress((folder/(name+".gz")).read_bytes()).decode()


def raw_clock(folder):
    if (folder/"targets.txt").exists():
        return np.loadtxt(folder/"targets.txt",ndmin=1)
    lines = (folder/"replay.in").read_text().splitlines()
    return np.array([float(line) for line in lines[1:]])


def inspect(folder,expected_mismatch=False):
    cost, = read(folder/"cost.csv")
    if not int(cost["steps"]):
        # A failed first Newton solve has no accepted stages. Check the full
        # incoming pair and charge its cost without inventing a timestep.
        assert "ArithmeticError: ('Newton'" in (folder/"failure.txt").read_text()
        assert not (folder/"stages.csv.gz").exists()
        with np.load(folder/"start.npz") as start, np.load(folder/"end.npz") as end:
            assert sorted(start.files)==sorted(end.files)
            assert all(np.array_equal(start[k],end[k]) for k in start.files)
            t = float(end["etime"])
        assert t==float(cost["time"])<min(raw_clock(folder))
        return dict(start=t,end=t,steps=0,pairs=int(cost["pairs"]),factors=int(cost["factors"]),
                    rejected=0,formations=0,failed=1,elapsed=float(cost["elapsed"]),
                    KiB=int(cost["KiB"]),audit=float(cost["audit"]),native=0)
    stages = read(folder/"stages.csv.gz")
    assert len(stages)==2*int(cost["steps"]) and stages
    h = trace(folder)
    times = np.array([float(r["time"]) for r in stages])
    assert np.array_equal(times,h["time"]) and np.all(np.diff(times)>0)
    ids = h["keys"]
    with np.load(folder/"start.npz") as f:
        t = float(f["etime"])
        started = t
        prior = f["etheta"][ids]>0
        births = f["ebirth"][ids]
        pending = f["pending"]
        movement = f["ed"]>f["md"]
        opening = f["etravel"][ids]
    if (folder/"phase.npz").exists():
        from phase_samples import phases
        with np.load(folder/"start.npz") as f:
            previous = f["ed"]
        for value,masks in zip(phases(folder),h["masks"],strict=True):
            assert np.all(value>=previous) and np.all(value<1)
            assert np.array_equal(masks[0],np.packbits(value>previous))
            assert np.array_equal(masks[1],np.packbits(value>0))
            previous = value
        with np.load(folder/"end.npz") as f:
            assert np.array_equal(previous,f["ed"])
    assert np.all(h["travel"][0]>=opening) and np.all(np.diff(h["travel"],axis=0)>=0)
    assert np.all(h["travel"]>=abs(h["slip"])-1.e-15)
    assert np.all(h["V"]*h["f"]>=0)
    assert np.array_equal(h["C"]>0,h["theta"]>0)
    assert np.array_equal(np.isfinite(h["birth"]),h["theta"]>0)
    granted = {}
    if (folder/"events.csv").exists():
        for event in read(folder/"events.csv"):
            granted[int(event["step"])] = np.fromstring(event["keys"],int,sep=" ")
            assert 0<wide(event["width"])<2.e-6
            for part in ("solved","rebuilt"):
                assert wide(event["low0_"+part])>=0 and wide(event["high0_"+part])>=0
                assert 0<=wide(event["spread"])<wide(event["low1_"+part])<2.e-9
                assert wide(event["high1_"+part])<0
    with np.load(folder/"end.npz") as f:
        for i,prefix in enumerate(("m","e")):
            for name in ("theta","travel","slip","birth","V","f"):
                assert np.array_equal(h[name][i-2],f[prefix+name][ids])
        assert np.array_equal(np.flatnonzero(f["etheta"]>0),ids)
        final_pending = f["pending"]
    with np.load(folder/"ledger.npz") as ledger:
        assert np.array_equal(ledger["areas"][:,ids],[h[k][-1] for k in ("friction","radiation")])
        assert np.array_equal(ledger["totals"],[wide(stages[-1][key+"_total"])
                                                for key in ("wall","friction","radiation")])
    for j,r in enumerate(stages):
        checks(numbers(r))
        k = int(r["stage"])
        assert int(r["step"])==1+j//2 and k==j%2
        live = h["theta"][j]>0
        if not k:
            end = times[j+1]
            assert t<end and (t>=corner or end<=corner)
            dt = end-t
            assert times[j]==float(t+gamma*dt)
        assert float(r["dt"])==dt
        assert np.array_equal(ids[live&~prior],pending)
        assert np.array_equal(h["birth"][j,prior],births[prior])
        assert np.all(h["birth"][j,live&~prior]==t)
        assert not np.any(prior&~live)
        assert int(r["count"])==np.count_nonzero(live)
        assert int(r["added"])==len(pending)
        assert wide(r["virgin"])>=0 and wide(r["minimum"])>=0
        assert wide(r["raw_ratio"])<1 and wide(r["excursion"])<=.43 and wide(r["slope"])>0
        assert min(wide(r[s]) for s in ("friction","radiation"))>=0
        if t>=corner:
            assert wide(r["external"])==wide(r["wall_rule"])==0 and wide(r["shear_lift"])==82.e6
            assert r["wall_total"]==stages[0]["wall_total"]
        motion = np.unpackbits(h["masks"][j,0]).astype(bool)
        assert motion.sum()==int(r["moves"]) and (motion!=movement).sum()==int(r["switches"])
        movement = motion
        if k:
            pending = granted.get(1+j//2,np.array([],int))
            assert len(pending)==int(r["grant"])
            t,prior,births = end,live,h["birth"][j]
    assert np.array_equal(pending,final_pending)
    clocks = raw_clock(folder)
    target = times[1::2]
    assert t==float(cost["time"])
    failed = int((folder/"failure.txt").is_file())
    assert np.isin(clocks[clocks<=t],target).all()
    if not failed:
        assert t==clocks[-1]
    else:
        assert t<clocks[-1]
    comparison = []
    failed_margins = []
    scores = "common_stages.csv.gz" if (folder/"common_stages.csv.gz").exists() else "comparison.csv.gz"
    if (folder/scores).exists():
        comparison = read(folder/scores)
        if scores=="common_stages.csv.gz":
            assert all(wide(r["clock"])==wide(r["origins"])>0 for r in comparison)
        assert len(comparison)==len(stages)
        assert np.array_equal(times,[float(r["time"]) for r in comparison])
        for r in comparison:
            checks(numbers(r))
            assert all(int(r[k])==0 for k in ("support","move","net","mask_difference",
                                              "signed_reversals","actual_held_signs","rebuilt_held_signs"))
            assert max(wide(r[k]) for k in ("left_sub","right_sub"))<.5
            if max(wide(r[k]) for k in ("actual","rebuilt"))>=.5:
                failed_margins.append(r)
    if expected_mismatch:
        # This negative control must still fail on the recorded row.
        mismatch, = failed_margins
        event, = read(folder/"events.csv")
        assert mismatch["time"]==event["low"]
        assert mismatch["actual_row"]==mismatch["rebuilt_row"]=="4761"
        assert min(wide(mismatch[k]) for k in ("actual","rebuilt"))>=.5
    else:
        assert not failed_margins,folder
    native = (folder/"accepted.txt").exists() or (folder/"accepted.txt.gz").exists()
    if native:
        native_rows = np.loadtxt(read_text(folder,"accepted.txt").splitlines(),dtype=wide,ndmin=2)
        assert np.array_equal(times,native_rows[:,1:3].astype(float).ravel())
        if started>=corner:
            assert np.all(native_rows[:,[8,11,14]]==0)
            assert np.all(native_rows[:,17]==np.loadtxt(folder/"opening.txt",dtype=wide)[0])
        assert wide(cost["true_residual"])<8.e-13
    dt = np.diff(np.r_[started,target])
    rejected = 0
    if (folder/"attempts.csv").exists():
        attempts = read(folder/"attempts.csv")
        rejected = sum(not int(r["accepted"]) for r in attempts)
    elif folder.name.startswith("free-"):
        rejected = len(granted)
    record = dict(start=started,end=t,steps=len(dt),min_dt=min(dt),max_dt=max(dt),
                  pairs=int(cost["pairs"]),factors=int(cost["factors"]),rejected=rejected,
                  failed=failed,formations=len(granted),elapsed=float(cost["elapsed"]),
                  audit=float(cost.get("audit",0)),KiB=int(cost["KiB"]),native=int(native))
    for k in ("corrections","cpu","true_residual"):
        if k in cost:
            record[k] = cost[k]
    for k in (*limits,"raw_ratio","excursion","wall_probe","final_bulk","final_phase","accumulated"):
        samples = [wide(r[k]) for r in stages if k in r and r[k]!=""]
        if samples:
            record["max_"+k] = max(samples)
    for k in ("min_C","slope","virgin","minimum","min_held","min_rebuilt"):
        record["least_"+k] = min(wide(r[k]) for r in stages)
    if comparison:
        record["margin_failures"] = len(failed_margins)
        for k in (*limits,"original","actual","rebuilt","left_sub","right_sub"):
            samples = [wide(r[k]) for r in comparison if k in r and r[k]!=""]
            if samples:
                record["match_"+k] = max(samples)
    return record


def collect(location,labels,output):
    blocks = []
    for label in labels:
        row = inspect(location/label,expected_mismatch=label==failed_match)
        blocks.append(dict(path=label,**row))
    output.mkdir(exist_ok=True,parents=True)
    write(output/"blocks.csv",blocks)
    print("Audited",len(blocks),"blocks,",sum(r["steps"]*2 for r in blocks),"accepted stages")


if __name__=="__main__":
    import sys
    from hold_fe import root
    collect(root,sys.argv[1:],root/"measure")
