"""Propagate station and time uncertainty to decisions, without interpolating in time."""
import numpy as np

from hold_fe import trace, read, write, wide
from measures import Origins, thresholds
from front import entrance


def travel_tests(location,a,b,left,right):
    """At each shared bend sample retain both threshold classifications and their margins."""
    left_o,right_o = Origins(location,a),Origins(location,b)
    grid = left_o.grid
    assert np.array_equal(grid.x,right_o.grid.x)
    first,second = trace(location/left),trace(location/right)
    times,i,j = np.intersect1d(first["time"],second["time"],return_indices=True)
    keys = np.union1d(first["keys"],second["keys"])
    keys = keys[abs(grid.x[keys])>entrance]
    assert len(keys) and len(times)

    def aligned(h,indices):
        target = np.zeros((len(indices),len(keys)),wide)
        _,row,column = np.intersect1d(keys,h["keys"],return_indices=True)
        target[:,row] = h["travel"][np.ix_(indices,column)]
        return target

    l,r = aligned(first,i),aligned(second,j)
    for name,origins in (("since575",(left_o.early,right_o.early)),
                         ("fresh_travel",(left_o.end["travel"],right_o.end["travel"])),
                         ("travel",None)):
        x,y = (l,r) if name=="travel" else (l-origins[0][keys],r-origins[1][keys])
        assert min(x.min(),y.min())>=0
        gap = abs(x-y)
        for level in thresholds:
            margin = np.minimum(abs(x-level),abs(y-level))
            ratio = np.divide(gap,margin,out=np.full_like(gap,np.inf),where=margin>0)
            ratio[(gap==0)&(margin==0)] = 0
            diff = (x>=level)!=(y>=level)
            for side in (-1,1):
                cols = np.flatnonzero(grid.x[keys]*side>0)
                k,m = np.unravel_index(ratio[:,cols].argmax(),(len(times),len(cols)))
                m = cols[m]
                yield dict(left=left,right=right,origin=name,side=side,level=level,
                           common=len(times),samples=len(times)*len(cols),mismatches=diff[:,cols].sum(),
                           times=diff[:,cols].any(axis=1).sum(),max_gap=gap[:,cols].max(),
                           ratio=ratio[k,m],gap=gap[k,m],margin=margin[k,m],time=times[k],
                           key=keys[m],s=abs(grid.s[keys[m]]),a=x[k,m],b=y[k,m])


def comparative(output,a,b):
    """Only score chronology at exactly equal times. Marker differences are separate."""
    left,right = [read(output/name/"curve.csv.gz") for name in (a,b)]
    def address(row):
        return int(row["side"]),float(row["time"])
    other = {address(r):r for r in right}
    quantities = ["s100","s200","r100","r200","bend_V","bend_slip","bend_travel",
                  "bend_phase","bend_friction"]
    for r in left:
        side,t = address(r)
        if (side,t) in other:
            alt = other[side,t]
            yield dict(left=a,right=b,time=t,side=side,stage=r["stage"],other=alt["stage"],
                       **{key:abs(wide(r[key])-wide(alt[key])) for key in quantities})


def formation_times(location,blocks):
    """Index first grant by material key. A change in group membership can split a bracket."""
    events = {}
    for path in blocks:
        file = location/path/"events.csv"
        if not file.exists():
            continue
        for r in read(file):
            for k in map(int,r["keys"].split()):
                assert k not in events
                events[k] = (path,float(r["low"]),float(r["high"]),r["ties"])
    return events


def shifts(location,a,b,left,right):
    first,second = formation_times(location,left),formation_times(location,right)
    grid = Origins(location,a).grid
    for key in sorted(first.keys()|second.keys()):
        row = dict(left=a,right=b,key=key,s=grid.s[key],ds=grid.ds[key])
        for tag,events in (("a",first),("b",second)):
            if key in events:
                path,low,high,ties = events[key]
                row[tag+"_path"] = path
                row[tag+"_low"] = low
                row[tag+"_width"] = high-low
                row[tag+"_ties"] = ties
        if key in first and key in second:
            row["difference"] = first[key][1]-second[key][1]
            row["overlap"] = int(max(first[key][1],second[key][1])<=min(first[key][2],second[key][2]))
        yield row


def compute(location,paths,output,contrasts):
    fronts,decisions,events = [],[],[]
    for a,b in contrasts:
        fronts.extend(comparative(output,a,b))
        n = min(len(paths[a]),len(paths[b]))
        events.extend(shifts(location,a,b,paths[a][:n],paths[b][:n]))
        for left,right in zip(paths[a][:n],paths[b][:n],strict=True):
            decisions.extend(travel_tests(location,a,b,left,right))
    write(output/"common_extents.csv.gz",fronts)
    write(output/"travel_tests.csv",decisions)
    if events:
        write(output/"grants.csv",events)
