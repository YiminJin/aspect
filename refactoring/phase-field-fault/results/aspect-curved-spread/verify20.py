"""Reintegrate raw station histories and check all recorded motion and reaction masks."""
from pathlib import Path
import sys

import numpy as np

from common import (ActivationPlane, data, read, wide, peak, checks, Dc, a, b, eta, compression,
                    first_time, start)
from reach20 import Guide, levels

gamma = 2-np.sqrt(wide(2))


def mirror_bits(bits):
    """Reversible XOR across the two halves. No symmetry or equality is assumed."""
    half = bits.shape[1]//2
    bits[:,:half] ^= bits[:,::-1][:,:half]


def trace(path):
    """Read native NumPy arrays or their packed ten-byte extended-precision archive."""
    result = {}
    with np.load(path/"history.npz") as z:
        for name,x in z.items():
            if name.endswith("_x87") or name.endswith("_paired80"):
                assert sys.byteorder=="little" and np.finfo(wide).nmant==63
                bits = np.zeros((*x.shape[1:],16),np.uint8)
                bits[...,:10] = np.moveaxis(x,0,-1)
                if name.endswith("_paired80"):
                    mirror_bits(bits)
                result[name.rsplit("_",1)[0]] = bits.view(wide)[...,0]
            else:
                result[name] = x
    if result.pop("identical_travel",False):
        result["travel"] = result["slip"].copy()
    return result


def initial(path,o):
    with np.load(path) as z:
        fields = {k:z["e"+k] for k in ("birth","f","V","theta","travel","slip")}
        fields.update(time=float(z["etime"]),positive=z["ed"]>0,motion=z["ed"]>z["md"],
                      keys=np.arange(o.ns),friction=np.zeros(o.ns,wide),radiation=np.zeros(o.ns,wide))
        return fields


def selected(history,k,o):
    result = dict(time=history["time"][k],keys=history["keys"])
    for name in ("birth","f","V","theta","travel","slip","friction","radiation"):
        x = np.zeros(o.ns,wide)
        if name=="birth":
            x.fill(np.inf)
        x[result["keys"]] = history[name][k]
        result[name] = x
    result["motion"],result["positive"] = np.unpackbits(history["masks"][k,:2],axis=1).astype(bool)
    return result


def audit_rows(o,path,h,rows,before):
    assert h["masks"].shape==(len(rows),5,len(o.mass)//8)
    motion,positive = before["motion"],before["positive"]
    switch_count = 0
    for k,(r,masks) in enumerate(zip(rows,h["masks"],strict=True)):
        checks({key:wide(v) for key,v in r.items()
                if key not in ("near_held","run") and v!=""})
        assert int(r["stage"])==k%2 and int(r["step"])==k//2+1
        assert float(r["time"])==h["time"][k]
        assert max(wide(r["raw_ratio"]),wide(r["ratio"]))<1 and wide(r["weak"])<1
        assert wide(r["slope"])>0 and wide(r["excursion"])<=.43
        assert wide(r["wall_probe"])<1.e-9
        assert min(wide(r["minimum"]),wide(r["virgin"]))>=0 and wide(r["wall_margin"])>0
        move,touched,negative,recomputed,near = np.unpackbits(masks,axis=1).astype(bool)
        live = np.zeros(o.ns,bool)
        live[h["keys"]] = h["C"][k]>0
        assert np.array_equal(o.live(touched),live)
        assert np.array_equal(positive|move,touched)
        assert not np.any(move & ~o.eligible(live))
        held = o.allowed & ~move
        assert not np.any(near & ~held)
        assert not np.any((negative|recomputed)&~o.eligible(live))
        assert np.array_equal(np.flatnonzero(near),np.array(r["near_held"].split(),int))
        assert np.count_nonzero(held & (negative!=recomputed))==int(r["opposed"])
        assert move.sum()==int(r["moves"]) and live.sum()==int(r["count"])
        flips = np.count_nonzero(move!=motion)
        assert flips==int(r["switches"])
        switch_count += flips
        motion,positive = move,touched
        if "final_bulk" in r:
            assert wide(r["final_bulk"])<2.e-18 and wide(r["final_phase"])<.96
            assert wide(r["storage"])<1.e-9 and wide(r["accumulated"])<1.e-9
    return switch_count


def integrate(o,h,rows,before):
    """Vectorized insertion of observed rates, including newly occupied columns."""
    t = h["time"]
    keys = h["keys"]
    assert np.all(np.diff(keys)>0) and len(t)%2==0 and np.all(np.diff(t)>0)
    n = np.r_[before["time"],t[1:-1:2]]
    dt = t[1::2]-n
    assert min(dt)>0
    clocks = np.array([float(x+gamma*y) for x,y in zip(n,dt)])
    assert np.array_equal(t[::2],clocks)
    assert np.array_equal(np.repeat(dt,2),[float(r["dt"]) for r in rows])
    values = {k:np.vstack([before[k][keys],h[k]]) for k in
              ("f","V","theta","birth","slip","travel","friction","radiation")}
    v,f,theta = (values[k] for k in ("V","f","theta"))
    live = theta>0
    assert np.array_equal(live,np.isfinite(values["birth"]))
    assert not np.any(live[:-1]&~live[1:]) and np.all(live[-1])
    assert np.array_equal(live[1:],h["C"]>0)
    assert np.all(h["C"]>=0) and not np.any((v[~live]!=0)|(f[~live]!=0))
    assert np.all(v*f>=0)
    births = values["birth"]
    assert np.array_equal(births[1::2],births[2::2])
    assert np.array_equal(births[1:][live[:-1]],births[:-1][live[:-1]])
    new = ~live[:-1:2]&live[2::2]
    assert np.array_equal(births[2::2][new],np.broadcast_to(n[:,None],new.shape)[new])
    assert np.array_equal(np.repeat(new.sum(axis=1),2),[int(r["added"]) for r in rows])
    assert np.all(np.diff(values["travel"],axis=0)>=0)
    assert np.all(values["travel"]>=abs(values["slip"])-1.e-15)
    assert np.all(h["change"]>=0) and np.all(np.diff(h["change"],axis=0)>=0)
    expected = eta*v[live]+a*compression*np.arcsinh(v[live]*.5e6*
                   np.exp((.75+b*np.log(theta[live]*1.e-6/Dc))/a))
    errors = dict(law=peak(expected-f[live]))
    assert errors["law"]<1.e-4
    denominator = abs(h["D"])+abs(h["C"]*h["f"])+abs(h["slip"])
    residual = h["D"]-h["C"]*h["f"]-h["slip"]
    errors["section"] = peak(residual[denominator>0]/denominator[denominator>0])
    assert errors["section"]<1.e-11
    theta_n = np.where(live,theta,1.)
    for name,rates,threshold in (("travel",abs(v),1.e-15),("slip",v,1.e-15),
              ("theta",1-abs(v)*theta_n/Dc,1.e-13),("friction",(f-eta*v)*v,1.e-9),
              ("radiation",eta*v*v,1.e-9)):
        # Use trapezoidal and BDF2 identities, not the implementation's endpoint weights.
        x = theta_n if name=="theta" else values[name]
        substep = gamma/2*dt[:,None]
        g = x[:-1:2]+substep*(rates[:-1:2]+rates[1::2])
        scale = 1/(gamma*(2-gamma))
        e = x[1::2]+(scale-1)*(x[1::2]-x[:-1:2])+substep*rates[2::2]
        mask = live[2::2]
        errors[name] = max(peak((g-x[1::2])[mask]),peak((e-x[2::2])[mask]))
        assert errors[name]<threshold,(name,errors[name])
        if name in ("friction","radiation"):
            increments = x[1:]-np.repeat(x[:-1:2],2,axis=0)
            assert peak(increments@o.ds[keys]-np.array([r[name] for r in rows],wide))<1.e-9
    return errors


def audit_lengths(g,h,path,reference):
    """Use a second prefix calculation, avoiding thresholds from the stored level table."""
    probes = read(path/"levels.csv.gz")
    assert len(probes)==6*len(h["time"])
    travel = np.zeros((len(h["time"]),len(g.keys)),wide)
    travel[:,h["keys"]] = (h["travel"]-reference["travel"][h["keys"]])/Dc
    assert np.min(travel)>=0
    for j,sign in enumerate((-1,1)):
        ids = np.flatnonzero(np.sign(g.x)==sign)[::sign]
        for m,level in enumerate(levels):
            rows = probes[3*j+m::6]
            assert all(float(r["time"])==t and float(r["level"])==level and int(r["sign"])==sign
                       for r,t in zip(rows,h["time"],strict=True))
            active = travel[:,ids]>=level
            connected = np.logical_and.accumulate(active,axis=1)
            bend = (abs(g.x[ids])>.09375)&(abs(g.x[ids])<.25)
            for key,mask in (("length",active),("bend",active & bend),
                             ("prefix",connected),("prefix_bend",connected & bend)):
                assert peak(mask@g.ds[ids]-np.array([r[key] for r in rows],float))<2.e-15
            indices = connected.sum(axis=1)-1
            assert np.array_equal(np.where(indices<0,-1,ids[indices]),[int(r["front_key"]) for r in rows])
    summaries = read(path/"regions.csv.gz")
    for sign in (-1,1):
        for group in ("seed","flat","bend","outer"):
            keys = h["keys"]
            mask = (g.zone[keys]==group)&(np.sign(g.x[keys])==sign)
            rows = [r for r in summaries if int(r["sign"])==sign and r["region"]==group]
            if not np.any(mask):
                assert not rows
                continue
            live = h["C"][:,mask]>0
            obs = np.flatnonzero(live.any(axis=1))
            assert len(rows)==len(obs)
            for key,calculated,tol in (
                    ("time",h["time"],1.e-21),("length",live@g.ds[keys[mask]],2.e-15),
                    ("travel_Dc",travel[:,keys[mask]].max(axis=1),1.e-14),
                    ("speed",abs(h["V"][:,mask]).max(axis=1),1.e-14),
                    ("friction",h["friction"][:,mask]@g.ds[keys[mask]],1.e-13)):
                gap = peak(calculated[obs]-np.array([r[key] for r in rows],wide))
                assert gap<tol,(path,sign,group,key,gap)


def verify(o,g,directory,source,first,last):
    reference = initial(source/"01"/"start.npz",o)
    assert reference["time"]==first_time
    parent = reference if first==1 else selected(trace(source/f"{first-1:02}"),-1,o)
    maximum = {}
    count = flips = 0
    for i in range(first,last+1):
        path = directory/f"{i:02}"
        h = trace(path)
        rows = read(path/"stages.csv.gz")
        flips += audit_rows(o,path,h,rows,parent)
        for name,value in integrate(o,h,rows,parent).items():
            maximum[name] = max(maximum.get(name,0.),value)
        audit_lengths(g,h,path,reference)
        parent = selected(h,-1,o)
        assert parent["time"]==(5750+50*i)/1.e9
        with np.load(path/"ledger.npz") as ledger:
            assert np.array_equal(ledger["areas"],[parent["friction"],parent["radiation"]])
            assert np.array_equal(ledger["totals"],[wide(rows[-1][k+"_total"])
                                  for k in ("wall","friction","radiation")])
        events = read(path/"events.csv") if (path/"events.csv").exists() else []
        assert sum(int(r["added"]) for r in rows)==2*sum(len(r["keys"].split()) for r in events)
        for event in events:
            j = 2*int(event["step"])-1
            assert float(event["low"])==h["time"][j]
            assert wide(event["width"])<2.e-6
            assert int(rows[j]["grant"])==int(rows[j+1]["added"])
            assert np.array_equal(h["keys"][h["birth"][j+1]==float(event["low"])],
                                  np.array(event["keys"].split(),int))
            for label in ("solved","rebuilt"):
                assert wide(event["spread"])<wide(event["low1_"+label])<2.e-9
                assert wide(event["high1_"+label])<0
                assert min(wide(event[k+"0_"+label]) for k in ("low","high"))>=0
        if (path/"comparison.csv.gz").exists():
            comparisons = read(path/"comparison.csv.gz")
            assert len(comparisons)==len(rows)
            for row in comparisons:
                checks({k:wide(v) for k,v in row.items() if k not in ("move_ids","net_ids") and v})
                assert not any(int(row[k]) for k in ("move","net","mask_difference","signed_reversals",
                                                      "actual_held_signs","rebuilt_held_signs"))
                assert all(wide(row[k])<.5 for k in ("actual","rebuilt","left_sub","right_sub"))
        count += len(rows)
    print(directory.name,count,"verified stages",flips,"changes of phase motion",
          {k:"%.3g"%v for k,v in maximum.items()},flush=True)


def inspect(o,g,base,label,source,first,last):
    verify(o,g,base/label,base/source,first,last)


if __name__=="__main__":
    o = ActivationPlane()
    g = Guide()
    assert len(g.ds)==o.ns and peak(g.ds-o.ds)<1.e-15
    if len(sys.argv)>1:
        base = Path(sys.argv[1])
        for item in sys.argv[2:]:
            label,source,first,last = item.split(":")
            inspect(o,g,base,label,source,int(first),int(last))
    else:
        for row in read(data/"campaign.csv"):
            inspect(o,g,data/"blocks",row["label"],row["source"],int(row["first"]),int(row["last"]))
