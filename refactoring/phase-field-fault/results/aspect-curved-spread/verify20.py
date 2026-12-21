"""Reintegrate raw station histories and check all recorded motion and reaction masks."""
from pathlib import Path
import gzip
import sys
import tempfile

import numpy as np

from common import (ActivationPlane, data, read, wide, peak, checks, Dc, a, b, eta, compression,
                    first_time, start, loading, as_trial, native_read, restore, same,
                    permissions, check_pair, recover, gate, validate, trace)
from balance20 import reassemble_margins
from reach20 import Guide, levels

gamma = 2-np.sqrt(wide(2))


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
            # These reductions test the absolute state as well as the observation
            # interval. Newly permitted stations still have zero incoming slip.
            assert np.all(np.isfinite(h["birth"][:,mask])==live)
            slip = h["slip"][:,mask]
            relative_slip = slip-reference["slip"][keys[mask]]
            for field,values in (("C",h["C"][:,mask]),("force",h["f"][:,mask]),
                                 ("theta",h["theta"][:,mask]),("slip",slip),("delta_slip",relative_slip)):
                low = np.min(values,where=live,axis=1,initial=np.inf)
                high = np.max(values,where=live,axis=1,initial=-np.inf)
                for suffix,x in (("_min",low),("_max",high)):
                    assert np.array_equal(x[obs],[wide(r[field+suffix]) for r in rows]),field
            phase = np.max(h["change"][:,mask],where=live,axis=1,initial=wide(0))
            assert np.array_equal(phase[obs],[wide(r["phase"]) for r in rows])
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
                assert wide(row["original"])<1 and wide(row["tight"])<=1 and wide(row["force"])<822
                assert wide(row["new_V"])<1.e-8 and wide(row["origins"])==0
        count += len(rows)
    print(directory.name,count,"verified stages",flips,"changes of phase motion",
          {k:"%.3g"%v for k,v in maximum.items()},flush=True)


def inputs(directory):
    """Keep proposed clocks, prescribed clocks and stage equations distinct."""
    original = read(loading/"data/stage.csv.gz")
    regenerated = 0
    prescribed = 0
    for label,name in (("python32","iAll_32a_c4"),("python64","iAll_64a_c4"),
                       ("history64","iShift_64a_c4")):
        archived = [r for r in original if r["run"]==name]
        observed = read(directory/"inputs"/(label+"_stages.csv.gz"))
        totals = np.zeros(3,wide)
        assert len(observed)>0
        for row,ref in zip(observed,archived,strict=True):
            # Age and slip in the physical audit are residuals. Only compare
            # the matched stage observables with the archived loading series.
            for field in ("time","dt","stage","ratio","count","external","friction","radiation",
                          "bulk","fracture","spring","obstacle","raw","numerical",
                          "r3689","r3768","r4007","r4086"):
                assert wide(row[field])==wide(ref[field]),(label,field,row[field],ref[field])
            assert wide(row["max_rate"])==wide(ref["peak"])
            if int(row["stage"]):
                totals += np.array([row[k] for k in ("external","friction","radiation")],wide)
            prescribed += 1
        assert np.array_equal(totals,np.loadtxt(directory/"inputs"/(label+"_work.txt"),dtype=wide))
        with np.load(directory/"start"/(label+".npz")) as parent:
            assert float(parent["etime"])==first_time and not len(parent["pending"])
        if label!="history64":
            proposals = read(directory/"inputs"/(label+"_proposals.csv"))
            for r,ref in zip(proposals,archived,strict=True):
                assert float(r["recorded"])==float(ref["time"])
                assert float(r["proposal"])==float(r["recorded"]) and float(r["delta"])==0.
                regenerated += 1
    print(prescribed,"fixed and",regenerated,"independently proposed clock observations checked")


def restarts(directory):
    """Cross the original split and revisit every subsequent unconsumed permission."""
    blocks,split = directory/"blocks",directory/"split"
    for label,name in (("python32","coarse"),("python64","fine"),("history64","shifted")):
        history = trace(blocks/name/"01")
        rows = read(split/label/"split.csv")
        assert len(rows)==2
        assert read(split/label/"formation.csv")==read(directory/"inputs"/(label+"_formation.csv"))
        for j,r in enumerate(rows):
            assert int(r["equal"]) and wide(r["work"])==0
            assert float(r["time"])==history["time"][2*j+1]
        if name=="shifted":
            continue
        native = trace(blocks/("@"+name)/"01")
        rows = read(split/("across"+label[-2:])/"split.csv")
        assert len(rows)==3
        for r,time in zip(rows,[first_time,*native["time"][1:4:2]],strict=True):
            assert int(r["initial_pending"])==196 and int(r["exact"]) and float(r["time"])==time
            assert int(r["values"])>0 and wide(r["work_difference"])==0
        for file in sorted((blocks/("@"+name)).glob("*/events.csv")):
            for event in read(file):
                j = int(event["step"])
                record, = read(split/(name+file.parent.name+"-permission"+str(j))/"split.csv")
                assert int(record["grants"])==len(event["keys"].split())
                assert int(record["equal_values"])>0 and wide(record["work_difference"])==0
                assert 1<=int(record["steps"])<=2


def proposals(path,matched):
    """Test numerical proposals separately, including their zero or nonzero deviations."""
    clocks = read(path/"clocks.csv")
    fixed,free = trace(matched),trace(path)
    deviations = np.array([float(r["deviation"]) for r in clocks])
    assert np.array_equal(free["time"],[float(r["time"]) for r in clocks])
    assert np.array_equal(fixed["time"],[float(r["recorded"]) for r in clocks])
    assert np.array_equal(free["time"]-fixed["time"],deviations)
    prefix = int(np.flatnonzero(deviations)[0])//2 if np.any(deviations) else len(clocks)//2
    records = read(path/"overlap.csv")
    assert [int(r["step"]) for r in records]==list(range(prefix+1))
    assert all(int(r["equal"])>0 for r in records)
    if np.all(deviations==0):
        assert fixed.keys()==free.keys()
        for name,x in fixed.items():
            assert np.array_equal(x,free[name]) and np.array_equal(np.signbit(x),np.signbit(free[name]))
    print(path.parent.name,path.name,"nonzero proposals",np.count_nonzero(deviations),
          "max seconds",max(abs(deviations)))


def archived_trial(o,folder,name,native):
    if not native:
        return restore(folder/(name+".npz"),o)
    with tempfile.NamedTemporaryFile() as stream:
        stream.write(gzip.decompress((folder/(name+".bin.gz")).read_bytes()))
        stream.flush()
        dump = native_read(Path(stream.name),o)
        return as_trial(dump),dump.pending


def verify_entries(o,base,label):
    """Reassemble the archived bracket, refused proposal and first new stages."""
    native = label.startswith("@")
    for file in sorted((base/label).glob("*/events.csv")):
        folder = base.parent/"states"/label/file.parent.name
        for event_number,event in enumerate(read(file),1):
            step = int(event["step"])
            def pair(name):
                return archived_trial(o,folder,name,native)
            previous,pending = pair(f"pair{step-1}" if step>1 else "start")
            assert not len(pending)
            old = previous[1]
            suffix = event_number
            if native:
                with gzip.open(file.parent/"accepted.txt.gz","rt") as stream:
                    suffix = int(np.loadtxt(stream,dtype=wide,ndmin=2)[step-1,3])
            low,high = (pair(name+str(suffix))[0] for name in ("low","high"))
            keys,report = permissions(o,old,low,high,float(event["proposal"]))
            for name,value in report.items():
                assert event[name]==str(value),(file,name,event[name],value)
            accepted,grant = pair(f"pair{step}")
            same(accepted,low)
            assert np.array_equal(grant,keys)
            if not native or label.startswith("@free-"):
                rejected,_ = pair("rejected"+str(step-1 if native else event_number))
                checks = list(check_pair(o,old,rejected,recover(o,old),restricted=True))
                assert rejected[1].time==float(event["proposal"])
                raw = np.array([gate(o,old.theta>0,r)[0] for r in rejected[2:]])
                rebuilt = np.array([trial[0]["minimum"] for trial in checks])
                assert raw[1]<0 and np.array_equal(np.sign(raw),np.sign(rebuilt))
                if not native:
                    attempts = read(file.parent/"attempts.csv")
                    refused = [r for r in attempts if int(r["accepted"])==0]
                    proposal = refused[event_number-1]
                    assert np.array_equal(raw,[wide(proposal[k]) for k in ("internal","endpoint")])
                else:
                    assert rebuilt[1]==wide(event["veto"])
                # A single veto can overshoot more than one future formation.
                # Only the low/high intersection is permitted to supply keys.
                virgin = o.allowed & ~o.eligible(old.theta>0)
                print(label,"at",event["proposal"],"virgin rows",int(virgin.sum()))
                for stage,trial in enumerate(checks):
                    solved = rejected[2+stage]/o.mass
                    assembled = trial[-1]["phase"]/o.mass
                    negative = np.flatnonzero(virgin & (solved<0))
                    assert np.array_equal(negative,np.flatnonzero(virgin & (assembled<0)))
                    print("veto",stage,"minimum",rebuilt[stage],"negative rows",
                          " ".join(f"{i}={assembled[i]:.11g}" for i in negative) or "none")
            after,pending = pair(f"pair{step+1}")
            assert not len(pending)
            validate(o,accepted[1],after)
            for record,s,C,_,_ in check_pair(o,accepted[1],after,recover(o,accepted[1])):
                assert np.array_equal(np.flatnonzero((s.theta>0)&(old.theta==0)),keys)
                assert np.all(s.birth[keys]==accepted[1].time) and np.all(C[keys]>0)
                print("successor",record["stage"],"virgin minimum",record["minimum"],
                      "least new C",C[keys].min(),"peak new speed",peak(s.V[keys]))
            print(label,"verified permission",event["low"],"ties",report["ties"],"keys",len(keys))


def verify_balances(o,directory):
    """Check all targeted row histories and reassemble their retained field witnesses."""
    reference = read(directory/"reactions.csv")
    for r,raw in zip(reassemble_margins(o,directory),reference,strict=True):
        assert {k:str(value) for k,value in r.items()}==raw
    print(len(reference),"failed row comparisons independently reassembled")
    for table in sorted((directory/"balance").glob("*.csv")):
        rows = read(table)
        observed = checked = 0
        for label in sorted({r["label"] for r in rows}):
            records = [r for r in rows if r["label"]==label]
            index, = {r["index"] for r in records}
            fields = directory/"states"/label/index
            h = trace(directory/"blocks"/label/index)
            masks = np.unpackbits(h["masks"],axis=2).astype(bool)
            # A single field dump contains both TR-BDF2 stages.
            for j,t in enumerate(h["time"]):
                hits = [r for r in records if float(r["time"])==t]
                if not hits:
                    continue
                k = j%2
                source = fields/f"pair{j//2+1}.npz"
                available = source.exists()
                if available:
                    pair,_ = restore(source,o)
                    state = pair[k]
                    assert state.time==t
                    assembled = recover(o,state)
                for r in hits:
                    row = int(r["row"])
                    assert int(r["stage"])==k and o.allowed[row]
                    derivative,drive = wide(r["derivative"]),wide(r["drive"])
                    solved,rebuilt = wide(r["solved"]),wide(r["rebuilt"])
                    assert abs(derivative-drive-rebuilt)<1.e-13
                    assert masks[j,0,row]==(wide(r["increment"])>0)
                    assert masks[j,2,row]==(solved<0) and masks[j,3,row]==(rebuilt<0)
                    observed += 1
                    if available:
                        assert state.d[row]==wide(r["d"]) and solved==pair[k+2][row]/o.mass[row]
                        assert rebuilt==assembled["phase"][row]/o.mass[row]
                        assert derivative==assembled["surface"][row]/o.mass[row]
                        checked += 1
        assert observed==len(rows) and checked>0
        print(table.stem,len(rows),"row observations,",checked,"reassembled from saved fields")


def inspect(o,g,base,label,source,first,last):
    verify(o,g,base/label,base/source,first,last)
    if label.startswith("@free-"):
        for i in range(first,last+1):
            proposals(base/label/f"{i:02}",base/source/f"{i:02}")
    if (base.parent/"states").is_dir():
        verify_entries(o,base,label)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    o = ActivationPlane()
    g = Guide()
    assert len(g.ds)==o.ns and peak(g.ds-o.ds)<1.e-15
    if len(sys.argv)>2:
        base = Path(sys.argv[1])
        for item in sys.argv[2:]:
            label,source,first,last = item.split(":")
            inspect(o,g,base,label,source,int(first),int(last))
    else:
        directory = Path(sys.argv[1]) if len(sys.argv)>1 else data
        inputs(directory)
        restarts(directory)
        verify_balances(o,directory)
        for row in read(directory/"campaign.csv"):
            inspect(o,g,directory/"blocks",row["label"],row["source"],int(row["first"]),int(row["last"]))
