"""Compare physical observables across station sets without transferring material state."""
import argparse
import numpy as np

from front import front, ell, entrance
from hold_fe import root, data, read, write, trace, wide
from measures import Origins, distance, thresholds, marker


def observations(name, grid, s, base, seed, early):
    """Snapshot on a physical grid. Cross-grid records use distance and quadrature measure."""
    for side in (-1,1):
        x,along,across = front(s["d"],grid.nx,side)
        ids = grid.sides[side]
        bend = ids[abs(grid.x[ids])>entrance]
        travel = s["travel"]-early
        fresh = s["travel"]-base["travel"]
        first = np.flatnonzero(~seed[ids])[0]
        record = dict(name=name,side=side,time=s["time"],nx=grid.nx,stations=len(ids),
                      edge=sum(grid.ds[ids[seed[ids]]]),support=sum(grid.ds[ids[s["theta"][ids]>0]]),
                      first_new=abs(grid.s[ids[first]]),first_new_travel=travel[ids[first]],
                      s020=along[-1],s010=along[0],width020=across[-1],width010=across[0],
                      bend_signed=max(s["slip"][bend]-base["slip"][bend]),
                      bend_max=max(fresh[bend]),bend_rate=max(abs(s["V"][bend])),
                      bend_length=grid.ds[bend]@fresh[bend],
                      bend_work=grid.ds[bend]@(s["friction"][bend]-base["friction"][bend]))
        for field,values in (("since",travel),("fresh",fresh)):
            for threshold in thresholds:
                where = distance(grid,side,values>=threshold)
                key = field+str(round(1.e9*threshold))
                for metric in ("last_s","next_s","bend","length","islands","prefix"):
                    record[key+"_"+metric] = where[metric]
        for tag,point in (("edge36",4/3),("entrance",1.5),("two",2.)):
            b = list(marker(grid,side,point,s,x[-1]))[-1]
            for key in ("slip","travel","fresh_slip","fresh_travel","since575","V","f","fresh_friction"):
                record[tag+"_"+key] = b[key]
        yield record


def snapshots(location,base,labels):
    o = Origins(location,base)
    for folder in [None,*labels]:
        if folder is not None:
            path = location/folder
            h = trace(path)
            t = h["time"][-1]
            with np.load(path/"end.npz") as state:
                assert state["etime"]==t
                s = {k:state["e"+k] for k in ("d","birth","V","f","slip","travel","theta")}
            with np.load(path/"ledger.npz") as account:
                s["friction"],s["radiation"] = account["areas"]
            s["time"] = t
        else:
            s = o.end
        yield from observations(base,o.grid,o.values(s),o.end,o.seed,o.early)


def late_loading(location,base,labels):
    """Locate bend travel during the ramp and the effect of the discrete seed edge."""
    o = Origins(location,base)
    grid = o.grid
    queries = []
    for side,ids in grid.sides.items():
        for scope,membership in (("bend",abs(grid.x)>entrance),
                                 ("outside_seed",~o.seed),
                                 ("outside_36",abs(grid.x)>1/12),
                                 ("outside_48",abs(grid.x)>.078125)):
            for level in thresholds:
                queries.append((side,scope,membership,level))
    hits = {}
    last = 5.75e-6
    # The nearest station changes under quadrature refinement. Observe
    # common physical positions with both bracketing samples inside the bend.
    locations = [(side,x,*grid.locate(side,x/ell)) for side in grid.sides for x in (.095,.100)]
    assert all(abs(grid.x[i])>entrance for _,_,i,_,_ in locations)
    fixed = {(side,x):{} for side,x,*_ in locations}
    for label in labels:
        path = label if hasattr(label,"is_dir") else location/label
        h = trace(path)
        ix = h["keys"]
        increment = h["travel"]-o.early[ix]
        assert np.min(increment)>=0 and h["time"][0]>last
        for side,x,inner,outer,w in locations:
            length = np.zeros(len(h["time"]),wide)
            for index,fraction in ((inner,1-w),(outer,w)):
                columns = np.flatnonzero(ix==index)
                if len(columns):
                    length += fraction*increment[:,columns[0]]
            # At 6.75 µs the two meshes need not have the same active
            # sections. At the stop retain both samples even for a miss.
            record = fixed[side,x]
            for time,stamp in ((6.75e-6,"early"),(8.e-6,"stop")):
                if time in h["time"]:
                    j, = np.flatnonzero(h["time"]==time)
                    record[stamp+"_travel"] = length[j]
                    for k,index in (("inner",inner),("outer",outer)):
                        column = np.flatnonzero(ix==index)
                        record[stamp+"_"+k+"_C"] = h["C"][j,column[0]] if len(column) else 0.
                        record[stamp+"_"+k+"_travel"] = increment[j,column[0]] if len(column) else 0.
            for level in thresholds:
                region = f"x{round(x*1000)}"
                key = side,region,level
                passed = np.flatnonzero(length>=level)
                if key in hits or not len(passed):
                    continue
                j = passed[0]
                hits[key] = dict(previous=h["time"][j-1] if j else last,first=h["time"][j],
                                 stage=j%2,value=length[j])
        for side,scope,mask,level in queries:
            key = side,scope,level
            if key in hits:
                continue
            selected = np.flatnonzero(mask[ix] & (side*grid.x[ix]>0))
            if not len(selected):
                continue
            passed = increment[:,selected]>=level
            stages = np.flatnonzero(passed.any(axis=1))
            if len(stages):
                j = stages[0]
                k = selected[passed[j]][::side][0]
                hits[key] = dict(previous=h["time"][j-1] if j else last,first=h["time"][j],
                                 stage=j%2,key=ix[k],value=increment[j,k],s=abs(grid.s[ix[k]]),
                                 birth=h["birth"][j,k])
        last = h["time"][-1]
    assert last==8.e-6
    for side,x,inner,outer,w in locations:
        record = fixed[side,x]
        assert record["stop_travel"]>=record["early_travel"]>=0
        for level in thresholds:
            region = f"x{round(x*1000)}"
            key = side,region,level
            assert (key in hits)==(record["stop_travel"]>=level)
            hits.setdefault(key,{}).update(record,x=x,inner=inner,outer=outer,weight=w,
                                           inner_x=abs(grid.x[inner]),outer_x=abs(grid.x[outer]),
                                           inner_birth=o.end["birth"][inner],outer_birth=o.end["birth"][outer])
            queries.append((side,region,None,level))
    for side,scope,_,level in queries:
        yield dict(name=base,side=side,region=scope,level=level,**hits.get((side,scope,level),{}))


def reduction(location,paths,prep,output):
    records,events = [],[]
    for label,hold in paths.items():
        records.extend(snapshots(location,label,hold))
        if label=="native":
            ramp = [data/"blocks/@coarse"/f"{n:02}" for n in range(1,34)]
            ramp += [location/"native"/f"ramp{n:02}" for n in range(34,46)]
        elif label in ("coarse","fine"):
            ramp = [data/"blocks"/label/f"{n:02}" for n in range(1,46)]
        else:
            ramp = prep[label]
        events.extend(late_loading(location,label,ramp))
    output.mkdir(exist_ok=True,parents=True)
    write(output/"resolution.csv",records)
    write(output/"early_crossings.csv",events)
    for row in records:
        if row["side"]==1:
            print(row["name"],float(row["time"])*1.e6,
                  *(round(float(row[k])*1000,5) for k in ("s020","width020","since10_bend","fresh10_bend")),
                  "entrance travel um",float(row["entrance_travel"])*1.e6)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("labels",nargs="+")
    a = p.parse_args()
    cases,loading = {},{}
    for name in a.labels:
        if name in ("coarse","fine"):
            cases[name] = [f"{name}/{n:02}" for n in (1,2,3)]
        else:
            cases[name] = [f"{name}/{n}" for n in (10,11,12)]
            loading[name] = [f"{name}/{d.name}" for d in sorted((root/name).glob("0[5-9]*"))
                             if (d/"history.npz").is_file()]
    reduction(root,cases,loading,root/"measure")
