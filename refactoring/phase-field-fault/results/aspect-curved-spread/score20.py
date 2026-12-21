"""Re-score physical observations and temporal contrasts from a portable evidence directory."""
from collections import defaultdict
import csv
from pathlib import Path
import sys

import numpy as np

from common import data, read, write, wide, Dc, trace
from verify20 import initial, selected
from timing20 import force_diagnostic, movement, releases, established_transfer, endpoint_sums
from reach20 import Guide, levels, probe, section_values

bounds = dict(force=822.,original=1.,mixed=1.,tight=1.,origins=1.e-9,
              actual=.5,rebuilt=.5,left_sub=.5,right_sub=.5,actual_span=.5,rebuilt_span=.5)


def outside(name,value):
    bound = bounds[name]
    return wide(value)>bound if name in ("mixed","tight") else wide(value)>=bound


def record_set(directory,name):
    return [r for block in sorted(directory.iterdir()) for r in read(block/name)]


def scores(left,right,rows,guide):
    """Independent key-aligned calculation, even over windows of different support."""
    t,j,k = np.intersect1d(left["time"],right["time"],return_indices=True)
    assert np.array_equal(t,[float(r["time"]) for r in rows])
    keys = np.union1d(left["keys"],right["keys"])

    def values(h,indices,field):
        matrix = np.zeros((len(indices),len(keys)),wide)
        matrix[:,np.searchsorted(keys,h["keys"])] = h[field][indices]
        return matrix
    v,w = values(left,j,"V"),values(right,k,"V")
    delta = abs(v-w)
    scale = np.maximum(abs(v),abs(w))*guide.seed[keys]
    bend = guide.zone[keys]=="bend"
    recomputed = dict(original=delta/1.e-8,mixed=delta/(1.e-8+1.e-4*scale),
                      tight=delta/(1.e-8+1.e-5*scale),speed=delta)
    for raw,score in (("f","force"),("slip","slip_m"),("travel","travel_m")):
        recomputed[score] = abs(values(left,j,raw)-values(right,k,raw))
    for name,matrix in recomputed.items():
        assert np.array_equal(matrix.max(axis=1),[wide(r[name]) for r in rows]),name
        if name+"_key" in rows[0]:
            biggest = matrix.max(axis=1)>0
            observed = np.array([int(r[name+"_key"]) for r in rows])
            assert np.array_equal(keys[matrix.argmax(axis=1)][biggest],observed[biggest])
    for field in ("travel_m","speed","force"):
        m = recomputed[field][:,bend]
        pos = m.argmax(axis=1)
        for i,r in enumerate(rows):
            r["bend_"+field] = m[i,pos[i]]
            r["bend_"+field+"_key"] = keys[bend][pos[i]]
    # The compact traces retain every sign bit, even on moving phase rows.
    # Compare the masks directly, independently of the force substitutions.
    def check_counts(name,mask):
        assert np.array_equal(mask.sum(axis=1),[int(r[name]) for r in rows]),name

    check_counts("support",(values(left,j,"theta")>0)!=(values(right,k,"theta")>0))
    check_counts("signed_reversals",v*w<0)
    net = []
    motion = []
    for h,times in ((left,j),(right,k)):
        move = np.unpackbits(h["masks"][:,0],axis=1).astype(bool)
        motion.append(move[times])
        # OR across all the stages in a shared span is the support of net growth.
        net.append(np.logical_or.reduceat(move,np.r_[0,times[:-1]+1]))
    for name,masks in (("net",net),("move",motion)):
        difference = masks[0]!=masks[1]
        check_counts(name,difference)
        for i in np.flatnonzero(difference.any(axis=1)):
            assert np.array_equal(np.flatnonzero(difference[i]),np.array(rows[i][name+"_ids"].split(),int))
    held = ~(motion[0]|motion[1])
    for index,source in ((1,"mask_difference"),(2,"actual"),(3,"rebuilt")):
        differing = np.unpackbits(left["masks"][j,index]^right["masks"][k,index],axis=1).astype(bool)
        if index==1:
            check_counts(source,differing)
        else:
            check_counts(source+"_signs",differing)
            check_counts(source+"_held_signs",differing & held)


def comparison_runs(base):
    """Native rows compare identical clocks. FE contrasts use the exact intersection."""
    for f in sorted((base/"comparisons").glob("*.csv.gz")):
        left,right,index = f.name.split(".")[0].split("_")
        yield left,right,index,f
    for directory in sorted((base/"blocks").glob("@*")):
        for f in sorted(directory.glob("*/comparison.csv.gz")):
            yield directory.name,directory.name[1:],f.parent.name,f


def probe_agreement(g,name,other,index,left,right,initial_travel):
    """Compare every occupied sample by identity, separately recording each curved part."""
    times,j,k = np.intersect1d(left["time"],right["time"],return_indices=True)
    for sign in (-1,1):
        side = g.keys[sign*g.x>0]
        curved = g.zone[side]=="bend"
        keys = side[curved]
        observations = []
        for label,path,obs in ((name,left,j),(other,right,k)):
            travel = np.zeros((len(times),g.ns),wide)
            ids = path["keys"]
            travel[:,ids] = (path["travel"][obs]-initial_travel[label][ids])/Dc
            observations.append(travel[:,side])
        first,second = (v[:,curved] for v in observations)
        error = abs(first-second)
        i,key = np.unravel_index(error.argmax(),error.shape)
        for level in levels:
            a,b = first>=level,second>=level
            # Compare the observed change with the nearer distance to the travel level.
            # An exact hit has no positive margin, even when the other history agrees.
            distance = np.minimum(abs(first-level),abs(second-level))
            share = np.full_like(error,np.inf)
            np.divide(error,distance,out=share,where=distance>0)
            step,col = np.unravel_index(share.argmax(),share.shape)
            mismatch = a!=b
            different = np.flatnonzero(mismatch.any(axis=1))
            measure = mismatch@g.ds[keys]
            whole = (observations[0]>=level)!=(observations[1]>=level)
            changed = np.flatnonzero(whole.any(axis=1))
            yield dict(left=name,right=other,index=index,sign=sign,level=level,times=len(times),
                       all_different=len(changed),all_first=times[changed[0]] if len(changed) else "",
                       all_length=max(whole@g.ds[side]),
                       fraction=share[step,col],fraction_time=times[step],fraction_key=keys[col],
                       fraction_difference=error[step,col],distance=distance[step,col],
                       maximum=error[i,key],time=times[i],key=keys[key],different=len(different),
                       first=times[different[0]] if len(different) else "",length=max(measure),
                       common_hits=np.count_nonzero(np.any(a&b,axis=1)))


def step_clocks(start,history):
    """Compare exact triples of parent, internal and end times, including remainders after a low."""
    times = history["time"]
    return set(zip(np.r_[start,times[1:-1:2]],times[::2],times[1::2],strict=True))


def rescore(base,g,out):
    failures,maximum,relative = [],[],[]
    groups = defaultdict(list)
    gaps,events,transfer,probes = [],[],[],[]
    initial_travel,expected = {},{}
    coverage = []
    for entry in read(base/"campaign.csv"):
        expected[entry["label"]] = set(range(int(entry["first"]),int(entry["last"])+1))
        with np.load(base/"blocks"/entry["source"]/"01"/"start.npz") as parent:
            initial_travel[entry["label"]] = parent["etravel"]
    for left,right,index,f in comparison_runs(base):
        a,b = (base/"blocks"/label/index for label in (left,right))
        rows = read(f)
        x,y = trace(a),trace(b)
        scores(x,y,rows,g)
        start = float(rows[0]["start"])
        matched = step_clocks(start,x)&step_clocks(start,y)
        aligned = {t for _,internal,end in matched for t in (internal,end)}
        assert len(aligned)==2*len(matched)
        coverage.append(dict(left=left,right=right,index=index,shared=len(rows),paired=len(aligned),
                             left_only=len(x["time"])-len(rows),right_only=len(y["time"])-len(rows),
                             smooth=sum(int(r.get("smooth",0)) for r in rows) if "smooth" in rows[0] else ""))
        probes.extend(probe_agreement(g,left,right,index,x,y,initial_travel))
        gaps.extend(force_diagnostic(left,right,index,x,y,rows,g))
        stages = [{float(r["time"]):r for r in read(p/"stages.csv.gz")} for p in (a,b)]
        for r in rows:
            r["index"] = index
            r["paired"] = float(r["time"]) in aligned
            # The historical substitution test acts only on nonzero perturbations.
            # Also require a positive denominator on every held row in each direction.
            for label,records in zip(("left","right"),stages):
                physical = records[float(r["time"])]
                r[label+"_minimum"] = min(wide(physical[k]) for k in ("min_held","min_rebuilt"))
            if min(r["left_minimum"],r["right_minimum"])<=0:
                relative.append(dict(left=left,right=right,time=r["time"],index=index,
                                     minimum=min(r["left_minimum"],r["right_minimum"])))
            if not (left.startswith("@") and left[1:]==right):
                failed = [k for k in bounds if outside(k,r[k])]
                failed += [k for k in ("net","move","support","signed_reversals") if int(r[k])]
                if failed:
                    failures.append(dict(left=left,right=right,block=index,time=r["time"],
                                         stage=r["left_stage"],other=r["right_stage"],
                                         smooth=r["smooth"],failed=" ".join(failed)))
        groups[(left,right)].extend(rows)
    assert {label for pair in groups for label in pair}==set(expected)
    for (left,right),rows in groups.items():
        native = left.startswith("@") and left[1:]==right
        paired = [r for r in rows if r["paired"]]
        if native:
            assert len(paired)==len(rows)
        blocks = sorted({r["index"] for r in rows})
        assert set(map(int,blocks))==expected[left]&expected[right],(left,right,blocks)
        origins,changes,ends,permissions = [],[],[],[]
        for side in (left,right):
            directory = base/"blocks"/side
            start = directory/blocks[0]/"start.npz"
            if start.exists():
                parent = initial(start,g)
            else:
                parent = selected(trace(directory/f"{int(blocks[0])-1:02}"),-1,g)
            origins.append(parent)
            changes.append(movement([directory/i for i in blocks],parent))
            ends.append(trace(directory/blocks[-1]))
            lows = {}
            for i in blocks:
                file = directory/i/"events.csv"
                if file.exists():
                    path = trace(file.parent)
                    for event in read(file):
                        j = 2*int(event["step"])-1
                        assert path["time"][j]==float(event["low"])
                        lows[event["keys"]] = selected(path,j,g)
            permissions.append(lows)
        events.extend(releases(left,right,*changes))
        transfer.extend(established_transfer(left,right,*ends,*origins))
        for keys in sorted(set(permissions[0]) & set(permissions[1])):
            transfer.extend(established_transfer(left,right,*ends,permissions[0][keys],
                                                  permissions[1][keys],"permission "+keys))
        metrics = [*bounds,"speed","new_V","new_f","slip_m","travel_m","bend_speed","bend_travel_m",
                   "bend_force","growth","net","move","mask_difference","support","signed_reversals",
                   "actual_signs","actual_held_signs","actual_near","rebuilt_held_signs","damage",
                   "normalized","power","theta_s"]
        if native:
            metrics += ["displacement","pressure","normal","shear","energy","point_history",
                        "external_gap","friction_gap","radiation_gap","raw_gap"]
        for key in metrics:
            worst = max(rows,key=lambda r:wide(r[key]))
            failed = [r for r in rows if key in bounds and outside(key,r[key])]
            source = key+"_key"
            if key.endswith("_sub"):
                source = key.replace("_sub","_row")
            elif key+"_row" in worst:
                source = key+"_row"
            maximum.append(dict(left=left,right=right,metric=key,observations=len(rows),
                                worst=worst[key],time=worst["time"],station_or_row=worst.get(source,""),
                                paired_observations=len(paired),
                                paired_worst=max((wide(r[key]) for r in paired),default=""),
                                paired_outside=sum(r["paired"] for r in failed) if paired else "",
                                positive=sum(wide(r[key])>0 for r in rows),
                                scale=bounds.get(key,""),outside=len(failed),
                                first_outside=failed[0]["time"] if failed else "",
                                outside_smooth=sum(int(r.get("smooth",0)) for r in failed)))
    write(out/"coverage.csv",coverage)
    write(out/"agreement.csv",probes)
    write(out/"switches.csv",events)
    write(out/"transfer.csv",transfer)
    write(out/"traction.csv",gaps)
    write(out/"scores.csv",maximum)
    write(out/"failures.csv.gz",failures)
    with (out/"nonpositive.csv").open("w") as file:
        table = csv.DictWriter(file,["left","right","time","index","minimum"],lineterminator="\n")
        table.writeheader()
        table.writerows(relative)
    print("Scored",sum(map(len,groups.values())),"shared times,",
          sum(row["paired"] for row in coverage),"with identical step clocks,",
          len(relative),"nonpositive held comparisons")


def first_passages(label,series):
    """Summarize both tips on every level, including observed gaps and the enclosing brackets."""
    summary = []
    for sign in (-1,1):
        for level in levels:
            rows = [r for r in series if int(r["sign"])==sign and float(r["level"])==level]
            high = -1
            for j,r in enumerate(rows):
                occupied = int(r["count"])
                if occupied==high:
                    continue
                assert occupied>high
                high = occupied
                previous = rows[j-1] if j else None
                summary.append(dict(label=label,sign=sign,level=level,
                    before=previous["time"] if previous else "",observed=r["time"],stage=r["stage"],
                    front_key=r["front_key"],front_s=r["front_s"],next_s=r["front_next_s"],
                    at_least=occupied,connected=r["prefix"],bend=r["bend"],last_s=r["last_s"],
                    prefix_bend=r["prefix_bend"],islands=r["islands"],observations_left=len(rows)-j))
    return summary


def profile_edges(g,h,parent):
    """Keep the boundary samples of every region, cohort and measured front at block ends."""
    keys = h["keys"]
    travel = (h["travel"][-1]-parent["travel"][keys])/Dc
    slip = h["slip"][-1]-parent["slip"][keys]
    age = h["theta"][-1]
    resistance = probe(age)
    assert np.all(age>0)
    chosen = np.zeros(len(keys),bool)
    for group in (g.zone[keys],h["birth"][-1],np.sign(g.x[keys]),*[travel>=level for level in levels]):
        edge = group[1:]!=group[:-1]
        chosen |= np.r_[True,edge] | np.r_[edge,True]
    for i in np.flatnonzero(chosen):
        key = keys[i]
        yield dict(time=h["time"][-1],key=key,x_m=g.x[key],s_m=g.s[key],ds_m=g.ds[key],
                   zone=g.zone[key],birth=h["birth"][-1,i],delta_slip_m=slip[i],travel_Dc=travel[i],
                   probe_Pa=resistance[i],deficit_Pa=resistance[i]-h["f"][-1,i],
                   **{k:h[k][-1,i] for k in ("C","D","V","f","theta","change","friction")})


def cohort_motion(g,h,parent):
    """Distinguish geometric permission from measured motion on each cohort, even across panels."""
    keys = h["keys"]
    travelled = (h["travel"][-1]-parent["travel"][keys])/Dc
    birth = h["birth"][-1]
    for sign in (-1,1):
        for time in np.unique(birth):
            use = (g.x[keys]*sign>0)&(birth==time)
            if not np.any(use):
                continue
            stats = section_values(g,h,-1,use,(parent["slip"],parent["travel"]))
            for level in levels:
                stats[f"length_{level:g}"] = g.ds[keys[use&(travelled>=level)]].sum()
            yield dict(time=h["time"][-1],sign=sign,birth=time,
                       innermost=sign*min(abs(g.s[keys[use]])),outermost=sign*max(abs(g.s[keys[use]])),
                       **stats)


def path_stats(base,g,out):
    physical,controls,passages,costs,near,origins = [],[],[],[],[],[]
    regions,lengths,profiles,cohorts,rectangles = [],[],[],[],[]
    for entry in read(base/"campaign.csv"):
        label = entry["label"]
        directory = base/"blocks"/label
        reference = initial(base/"blocks"/entry["source"]/"01"/"start.npz",g)
        if int(entry["first"])<=43 and int(entry["last"])==45:
            rectangles.extend(endpoint_sums(label,directory,g))
        rows = record_set(directory,"stages.csv.gz")
        stages = record_set(directory,"levels.csv.gz")
        passages.extend(first_passages(label,stages))
        for index in range(int(entry["first"]),int(entry["last"])+1):
            block = directory/f"{index:02}"
            cost, = read(block/"cost.csv")
            h = trace(block)
            profiles.extend(dict(label=label,index=index,**r) for r in profile_edges(g,h,reference))
            cohorts.extend(dict(label=label,index=index,**r) for r in cohort_motion(g,h,reference))
            steps = int(cost["steps"])
            attempts = int(cost["pairs"])
            records = read(block/"stages.csv.gz")
            times = [float(r["dt"]) for r in records[1::2]]
            gates = read(block/"events.csv") if (block/"events.csv").exists() else []
            assert len(records)==2*steps and attempts>=steps
            if (block/"attempts.csv").exists():
                proposals = read(block/"attempts.csv")
                vetoes = sum(int(r["accepted"])==0 for r in proposals)
                assert vetoes==len(gates)
                assert attempts==len(proposals)+sum(int(r["probes"]) for r in proposals)
            else:
                vetoes = len(gates) if label.startswith("@free-") else 0
            costs.append(dict(label=label,index=index,uncommitted=attempts-steps,
                              permissions=len(gates),vetoes=vetoes,dt_min=min(times),dt_max=max(times),**cost))
            for filename,output in (("regions",regions),("levels",lengths)):
                observed = read(block/(filename+".csv.gz"))
                output.extend(dict(label=label,index=index,**r) for r in observed if r["time"]==observed[-1]["time"])
            if (block/"events.csv").exists():
                for e in read(block/"events.csv"):
                    origins.append(dict(label=label,index=index,**e))
        blocks = [c for c in costs if c["label"]==label]
        stats = dict(label=label,stages=len(rows),elapsed=sum(float(c["elapsed"]) for c in blocks),
                     dt_min=min(c["dt_min"] for c in blocks),dt_max=max(c["dt_max"] for c in blocks),
                     KiB=max(int(c["KiB"]) for c in blocks),end=rows[-1]["time"],
                     switch_rows=sum(int(r["switches"]) for r in rows),
                     near=sum(int(r["near"]) for r in rows),held_signs=sum(int(r["opposed"]) for r in rows))
        for k in ("steps","pairs","factors","uncommitted","permissions","vetoes"):
            stats[k] = sum(int(c[k]) for c in blocks)
        if "true_residual" in blocks[0]:
            stats["true_residual"] = max(wide(c["true_residual"]) for c in blocks)
        for k in ("ratio","raw_ratio","phase","projection","wall","identity","momentum","divergence",
                  "law","age","travel","slip","variation","inventory","excursion","weak","equation",
                  "gauge","raw","numerical","obstacle","final_bulk","final_phase","accumulated","capacity"):
            if k in rows[0]:
                stats[k] = max(abs(wide(r[k])) for r in rows)
        for k in ("min_C","min_held","min_rebuilt","virgin","minimum","slope","wall_margin"):
            stats[k] = min(wide(r[k]) for r in rows)
        for r in rows:
            if int(r["near"]) or int(r["opposed"]):
                near.append(dict(label=label,**{k:r[k] for k in ("time","stage","min_held","min_rebuilt",
                             "near","near_held","opposed","ratio","raw_ratio","virgin","minimum")}))
        physical.append(stats)
        for sign in (-1,1):
            for level in levels:
                times = [r for r in stages if int(r["sign"])==sign and float(r["level"])==level]
                final = times[-1]
                ids = [j for j,r in enumerate(times) if float(r["prefix_bend"])>0]
                j = ids[0] if ids else None
                controls.append(dict(label=label,sign=sign,level=level,observations=len(times),
                       first=times[j]["time"] if ids else "",before=times[j-1]["time"] if j else "",
                       hits=len(ids),interruptions=(len(times)-j-len(ids)) if ids else 0,
                       disconnected=sum(int(r["islands"])>1 for r in times),
                       end=final["time"],front_key=final["front_key"],front_s=final["front_s"],
                       next_s=final["front_next_s"],bend=final["bend"],connected=final["prefix_bend"]))
    if rectangles:
        write(out/"last_100ns.csv.gz",rectangles)
    write(out/"profiles.csv.gz",profiles)
    write(out/"cohort_motion.csv.gz",cohorts)
    for file,records in (("regions",regions),("levels",lengths),("physical",physical),
                         ("cohorts",origins),("costs",costs),("passages",passages),
                         ("near_held",near),("extent",controls)):
        write(out/(file+".csv"),records)
    print(len(physical),"paths,",len(costs),"blocks,",len(near),"near or opposed held stages")


if __name__=="__main__":
    base = Path(sys.argv[1]) if len(sys.argv)>1 else data
    out = Path(sys.argv[2]) if len(sys.argv)>2 else base/"summary"
    out.mkdir(parents=True,exist_ok=True)
    guide = Guide()
    path_stats(base,guide,out)
    rescore(base,guide,out)
