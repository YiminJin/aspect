"""Compare exact common observations without manufacturing intermediate states."""
from dataclasses import dataclass
from io import BytesIO
import gzip
from pathlib import Path
import tempfile
from time import perf_counter
import sys

import numpy as np

from common import (ActivationPlane, root, restore, recover, read, write, peak,
                    rates, compare, G, native_read, as_trial)
from reach20 import folder
from stages import magnitude

scores = (("original",0.),("mixed",1.e-4),("tight",1.e-5))


@dataclass
class Frame:
    state: object
    previous: object
    rows: np.ndarray
    fields: dict
    stage: int


def margin_ratio(delta, margin, selected):
    """Keep zero or negative tested margins as failures, including exact cancellations."""
    ratio = np.zeros_like(margin)
    positive = selected & (margin>0)
    ratio[selected & ~positive] = np.inf
    ratio[positive] = abs(delta[positive])/margin[positive]
    return np.max(ratio), np.argmax(ratio)


def substitution(o, stage, other, indices):
    """Change the post-seed section forces alone, in normalized reaction units."""
    s, f = stage.state, stage.fields
    d = (o.N@s.d)[indices]
    Hp = magnitude*(1+3*d)/(1-d)**3
    tau = f["tau"][indices]
    increment = o.R[indices]*(s.f-other.f)[o.station[indices]]/(1+f["H"][indices])
    return -(o.N[indices].T@(o.w[indices]*Hp*increment*(2*tau+increment)/(2*G)))/o.mass


def differences(o, left, right, base, seed, same_clock=False):
    """Examine instantaneous stage motion and net growth since the previous shared time."""
    s, r = left.state, right.state
    assert s.time==r.time and base[0].time==base[1].time<s.time
    u, v = left.previous, right.previous
    live, other = s.theta>0, r.theta>0
    shared = live & other
    fs, fr = left.fields, right.fields
    if same_clock:
        assert left.stage==right.stage and u.time==v.time and np.array_equal(s.birth,r.birth)
    row = dict(time=s.time, start=base[0].time, left_stage=left.stage, right_stage=right.stage,
               support=np.count_nonzero(live!=other), origins=peak(s.birth[shared]-r.birth[shared]),
               slip_m=peak(s.slip-r.slip),travel_m=peak(s.travel-r.travel),
               theta_s=peak(s.theta[shared]-r.theta[shared]),
               speed=peak(s.V-r.V),force=peak(s.f-r.f),signed_reversals=np.sum(s.V*r.V<0),
               power=peak(rates(o,s,fs)-rates(o,r,fr)),new_V=peak((s.V-r.V)[~seed]),
               new_f=peak((s.f-r.f)[~seed]),speed_key=np.argmax(abs(s.V-r.V)),
               force_key=np.argmax(abs(s.f-r.f)),seed_force=peak((s.f-r.f)[seed]),
               seed_rate=peak((s.V-r.V)[seed]),damage=peak(s.d-r.d),
               mask_difference=np.count_nonzero((s.d>0)!=(r.d>0)))
    if same_clock:
        row.update(compare(o,s,r,fs,fr))
    for label,eps in scores:
        allowance = 1.e-8+eps*np.where(seed,np.maximum(abs(s.V),abs(r.V)),0)
        ratio = abs(s.V-r.V)/allowance
        row[label] = np.max(ratio)
        row[label+"_key"] = np.argmax(ratio)

    moving = (s.d>u.d, r.d>v.d)
    growth = (s.d>base[0].d, r.d>base[1].d)
    held = o.allowed & ~moving[0] & ~moving[1]
    stayed = o.allowed & ~growth[0] & ~growth[1]
    row.update(move=np.sum(moving[0]!=moving[1]),net=np.sum(growth[0]!=growth[1]),
               move_ids=" ".join(map(str,np.flatnonzero(moving[0]!=moving[1]))),
               net_ids=" ".join(map(str,np.flatnonzero(growth[0]!=growth[1]))),
               growth=peak((s.d-base[0].d)-(r.d-base[1].d)),
               reaction=peak(left.rows-right.rows),normalized=peak((left.rows-right.rows)/o.mass))
    for name,x,y in (("actual",left.rows/o.mass,right.rows/o.mass),
                     ("rebuilt",fs["phase"]/o.mass,fr["phase"]/o.mass)):
        minimum = np.minimum(x,y)
        row[name],row[name+"_row"] = margin_ratio(x-y,minimum,held)
        row[name+"_span"],row[name+"_span_row"] = margin_ratio(x-y,minimum,stayed)
        signs = (x<0)!=(y<0)
        row[name+"_signs"] = signs.sum()
        row[name+"_opposed"] = np.max(np.maximum(abs(x),abs(y))[signs],initial=0.)
        row[name+"_held_signs"] = np.count_nonzero(signs & held)
        row[name+"_near"] = np.count_nonzero(held & (minimum<=o.tol/o.mass))
        row[name+"_nonpositive"] = np.count_nonzero(held & (minimum<=0))

    samples = np.flatnonzero(((live|other)&~seed)[o.station])
    for name,stage,alternative,motion in (("left",left,r,moving[0]),("right",right,s,moving[1])):
        margin = stage.fields["phase"]/o.mass
        delta = substitution(o,stage,alternative,samples)
        evaluate = o.allowed & ~motion & (delta!=0)
        row[name+"_sub"],row[name+"_row"] = margin_ratio(delta,margin,evaluate)
        row[name+"_opposed"] = np.count_nonzero(evaluate & (margin+delta<0))
    return row


def read_pair(o,path,step,packed):
    if path.parent.name!="native":
        file = path/f"pair{step}.npz"
        return restore(BytesIO(packed[file]) if packed else file,o)[0]
    material = path/f"pair{step}.bin"
    if material.exists():
        return as_trial(native_read(material,o))
    with tempfile.NamedTemporaryFile(dir=root) as stream:
        stream.write(gzip.decompress(material.with_suffix(".bin.gz").read_bytes()))
        stream.flush()
        return as_trial(native_read(Path(stream.name),o))


def frames(o, path, common):
    """Read only the steps needed at exact shared times. Retain intervening switches."""
    packed = {}
    if (path/"intermediate.npz").exists() and not (path/"pair1.npz").exists():
        # Every reconstructed npz must match its original byte hash.
        from pack_pairs import reconstruct
        packed = dict(reconstruct(path/"intermediate.npz"))
    records = read(path/"stages.csv.gz")
    previous = restore(path/"start.npz",o)[0][1]
    last_pair = 0
    switches = 0
    for i in range(len(records)//2):
        pair = None
        for k in (0,1):
            rec = records[2*i+k]
            switches += int(rec["switches"])
            if float(rec["time"]) not in common:
                continue
            if pair is None:
                pair = read_pair(o,path,i+1,packed)
            if k==0 and last_pair!=i:
                # Read any skipped preceding endpoint directly, without clock arithmetic.
                previous = read_pair(o,path,i,packed)[1]
            before = pair[0] if k else previous
            s = pair[k]
            assert s.time==float(rec["time"]) and before.time<s.time
            yield Frame(s,before,pair[k+2],recover(o,s),k),switches
            switches = 0
        if pair:
            previous = pair[1]
            last_pair = i+1


def compare_paths(o, a, b, output):
    then = perf_counter()
    states = [restore(path/"start.npz",o)[0][1] for path in (a,b)]
    seed = states[0].birth==0
    assert np.array_equal(seed,states[1].birth==0) and states[0].time==states[1].time
    times = [np.load(path/"history.npz")["time"] for path in (a,b)]
    common = set(np.intersect1d(*times))
    assert len(common)>0 and times[0][-1]==times[1][-1]
    before = states
    rows = []
    for (x,nx),(y,ny) in zip(frames(o,a,common),frames(o,b,common),strict=True):
        row = differences(o,x,y,before,seed)
        row.update(left_switch=nx,right_switch=ny,smooth=int(nx+ny==0))
        for k in (1154,1217):
            dx,dy = (e.state.slip[k]-s.slip[k] for e,s in zip((x,y),states))
            row[f"left_slip{k}"],row[f"right_slip{k}"] = dx,dy
            row[f"transfer{k}"] = abs(dx/dy-1) if dy else (np.inf if dx else 0.)
        rows.append(row)
        before = x.state,y.state
    assert len(rows)==len(common)
    output.parent.mkdir(parents=True,exist_ok=True)
    write(output,rows)
    print(output.name,len(rows),{k:float(max(r[k] for r in rows)) for k in
          ("force","original","mixed","tight","actual","left_sub","right_sub","move","net")},
          "elapsed",round(perf_counter()-then,1),flush=True)


if __name__=="__main__":
    left,right,first,last = sys.argv[1:]
    o = ActivationPlane()
    for i in range(int(first),int(last)+1):
        compare_paths(o,folder(left,i),folder(right,i),
                      root/"comparisons"/f"{left}_{right}_{i:02}.csv.gz")
