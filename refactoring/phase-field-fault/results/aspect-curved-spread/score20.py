"""Re-score physical observations and temporal contrasts from a portable evidence directory."""
from collections import defaultdict
import csv
from pathlib import Path
import sys

import numpy as np

from common import data, read, write, wide
from verify20 import trace, initial, selected
from timing20 import force_diagnostic, movement, releases, established_transfer
from reach20 import Guide, levels

bounds = dict(force=822.,original=1.,mixed=1.,tight=1.,origins=1.e-9,
              actual=.5,rebuilt=.5,left_sub=.5,right_sub=.5,actual_span=.5,rebuilt_span=.5)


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
    net = []
    motion = []
    for h,times in ((left,j),(right,k)):
        move = np.unpackbits(h["masks"][:,0],axis=1).astype(bool)
        motion.append(move[times])
        # OR across all the stages in a shared span is the support of net growth.
        net.append(np.logical_or.reduceat(move,np.r_[0,times[:-1]+1]))
    for name,masks in (("net",net),("move",motion)):
        difference = (masks[0]!=masks[1]).sum(axis=1)
        assert np.array_equal(difference,[int(r[name]) for r in rows])


def comparison_runs(base):
    """Native rows compare identical clocks. FE contrasts use the exact intersection."""
    for f in sorted((base/"comparisons").glob("*.csv.gz")):
        left,right,index = f.name.split(".")[0].split("_")
        yield left,right,index,f
    for directory in sorted((base/"blocks").glob("@*")):
        for f in sorted(directory.glob("*/comparison.csv.gz")):
            yield directory.name,directory.name[1:],f.parent.name,f


def rescore(base,g,out):
    failures,maximum,relative = [],[],[]
    groups = defaultdict(list)
    gaps,events,transfer = [],[],[]
    for left,right,index,f in comparison_runs(base):
        a,b = (base/"blocks"/label/index for label in (left,right))
        rows = read(f)
        x,y = trace(a),trace(b)
        scores(x,y,rows,g)
        gaps.extend(force_diagnostic(left,right,index,x,y,rows,g))
        stages = [{float(r["time"]):r for r in read(p/"stages.csv.gz")} for p in (a,b)]
        for r in rows:
            r["index"] = index
            # The historical substitution test acts only on nonzero perturbations.
            # Also require a positive denominator on every held row in each direction.
            for label,records in zip(("left","right"),stages):
                physical = records[float(r["time"])]
                r[label+"_minimum"] = min(wide(physical[k]) for k in ("min_held","min_rebuilt"))
            if min(r["left_minimum"],r["right_minimum"])<=0:
                relative.append(dict(left=left,right=right,time=r["time"],index=index,
                                     minimum=min(r["left_minimum"],r["right_minimum"])))
            if not left.startswith("@"):
                failed = [k for k,bound in bounds.items() if wide(r[k])>=bound]
                failed += [k for k in ("net","move","support","signed_reversals") if int(r[k])]
                if failed:
                    failures.append(dict(left=left,right=right,block=index,time=r["time"],
                                         stage=r["left_stage"],other=r["right_stage"],
                                         smooth=r["smooth"],failed=" ".join(failed)))
        groups[(left,right)].extend(rows)
    for (left,right),rows in groups.items():
        native = left.startswith("@")
        blocks = sorted({r["index"] for r in rows})
        origins,changes,ends = [],[],[]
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
        events.extend(releases(left,right,*changes))
        transfer.extend(established_transfer(left,right,*ends,*origins))
        metrics = [*bounds,"speed","new_V","new_f","slip_m","travel_m","bend_speed","bend_travel_m",
                   "bend_force","growth","net","move","mask_difference","support","signed_reversals",
                   "actual_signs","actual_held_signs","actual_near","rebuilt_held_signs","damage",
                   "normalized","power","theta_s"]
        if native:
            metrics += ["displacement","pressure","normal","shear","energy","point_history",
                        "external_gap","friction_gap","radiation_gap","raw_gap"]
        for key in metrics:
            worst = max(rows,key=lambda r:wide(r[key]))
            failed = [r for r in rows if key in bounds and wide(r[key])>=bounds[key]]
            source = key+"_key"
            if key.endswith("_sub"):
                source = key.replace("_sub","_row")
            elif key+"_row" in worst:
                source = key+"_row"
            maximum.append(dict(left=left,right=right,metric=key,observations=len(rows),
                                worst=worst[key],time=worst["time"],station_or_row=worst.get(source,""),
                                positive=sum(wide(r[key])>0 for r in rows),
                                scale=bounds.get(key,""),outside=len(failed),
                                first_outside=failed[0]["time"] if failed else "",
                                outside_smooth=sum(int(r.get("smooth",0)) for r in failed)))
    write(out/"switches.csv",events)
    write(out/"transfer.csv",transfer)
    write(out/"traction.csv",gaps)
    write(out/"scores.csv",maximum)
    write(out/"failures.csv.gz",failures)
    with (out/"nonpositive.csv").open("w") as file:
        table = csv.DictWriter(file,["left","right","time","index","minimum"],lineterminator="\n")
        table.writeheader()
        table.writerows(relative)
    print("Scored",sum(map(len,groups.values())),"paired times, nonpositive held comparisons",len(relative))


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


def path_stats(base,g,out):
    physical,controls,passages,costs,near,origins = [],[],[],[],[],[]
    for entry in read(base/"campaign.csv"):
        label = entry["label"]
        directory = base/"blocks"/label
        rows = record_set(directory,"stages.csv.gz")
        stages = record_set(directory,"levels.csv.gz")
        passages.extend(first_passages(label,stages))
        for index in range(int(entry["first"]),int(entry["last"])+1):
            block = directory/f"{index:02}"
            cost, = read(block/"cost.csv")
            costs.append(dict(label=label,index=index,**cost))
            if (block/"events.csv").exists():
                for e in read(block/"events.csv"):
                    origins.append(dict(label=label,index=index,**e))
        stats = dict(label=label,stages=len(rows),elapsed=sum(float(c["elapsed"]) for c in costs
                     if c["label"]==label),end=rows[-1]["time"],
                     switch_rows=sum(int(r["switches"]) for r in rows),
                     near=sum(int(r["near"]) for r in rows),held_signs=sum(int(r["opposed"]) for r in rows))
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
    for file,records in (("physical",physical),("cohorts",origins),("costs",costs),("passages",passages),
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
