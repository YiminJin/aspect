"""Recover the high and low, all intersections and the first positive material fields."""
import sys
import numpy as np
from check_entry import root, Plane, table, stage, read, recover, gate, checks, work, peak
from plane import G

limiting = [3689,4086]
neighbors = [3689,3768,4007,4086]


def identical(path, other):
    x,y = (np.fromfile(p,np.longdouble) for p in (path,other))
    assert np.isfinite(x).all() and np.array_equal(x,y), (path, other)
    return x.size


def entry(o,name,j):
    folder = root/name/"stage"
    parent = read(folder/f"step{j-1:04}.bin",o)
    old = parent.end.s
    assert not len(parent.pending) and len(parent.end.keys)==64
    start = recover(o,old)
    files = dict(accepted=f"step{j:04}",witness=f"high{j:04}",discarded=f"rejected{j:04}",
                 original="original-low",upper="search-high",again="repeat-low",repeat="repeat-high",
                 selected="selected-low",negative="selected-high")
    paths = {key:folder/(value+".bin") for key,value in files.items()}
    pairs = {k:read(p,o) for k,p in paths.items()}
    compared = sum(identical(paths[m],paths[n]) for m,n in
                   (("selected","accepted"),("witness","negative"),("original","again"),("upper","repeat")))
    accepted = pairs["accepted"]
    low = accepted.end.s.time
    proposed = pairs["discarded"].end.s.time
    assert old.time<low<proposed and pairs["discarded"].retry==low-old.time
    assert accepted.target==parent.target and np.array_equal(accepted.ties,limiting)
    assert np.array_equal(np.flatnonzero((o.meet[accepted.ties//9].sum(axis=0).A1>0)&(old.theta==0)),
                          accepted.pending)
    width = (pairs["upper"].end.s.time-low)/(proposed-old.time)
    # The new ASPECT attempt rechecks against the unconsumed loading target.
    target = next(j*8.e-6/64 for j in range(1,65) if j*8.e-6/64>old.time)
    issued = (pairs["witness"].end.s.time-low)/(target-old.time)
    assert 0<width<2.e-6 and 0<issued<2.e-6
    records,verification = [],[]
    margins = {}
    for key,pair in pairs.items():
        mid,end = pair.mid.s,pair.end.s
        before = start
        h = (end.time-old.time)/2
        assert np.array_equal(pair.mid.keys,parent.end.keys) and np.array_equal(pair.end.keys,parent.end.keys)
        for k,(prior,side) in enumerate(((old,pair.mid),(mid,pair.end))):
            s = side.s
            f = recover(o,s)
            result = stage(o,old,prior,before,s,f,mid,h,(k+1)*h,side,restricted=True)
            if k:
                result.update(work(o,old,mid,end,start,f))
            checks(result,True)
            verification.append(dict(run=name,probe=key,stage=k,**result))
            before = f
            for which,rows in (("native",side.rows),("recovered",f["phase"])):
                value,tied = gate(o,old.theta>0,rows)
                margins[key,k,which] = value,tied
                for i in neighbors:
                    records.append(dict(run=name,probe=key,stage=k,origin=which,time=s.time,
                                        row=i,margin=rows[i]/o.mass[i],minimum=value,tied=int(i in tied)))
    spread = max(abs(r["margin"]-q["margin"]) for r,q in zip(records[0::8], records[4::8]))
    spread = max(spread,*(abs(r["margin"]-q["margin"]) for r,q in zip(
        [x for x in records if x["origin"]=="native" and x["row"] in limiting],
        [x for x in records if x["origin"]=="recovered" and x["row"] in limiting])))
    lo,hi,original = [],[],[]
    for which in ("native","recovered"):
        a,rows = margins["accepted",1,which]
        mid = margins["accepted",0,which][0]
        assert 0<=a<2.e-9 and a>spread and mid>0
        lo.append(a)
        original.append(margins["original",1,which][0])
        for key in ("upper","witness"):
            v,other = margins[key,1,which]
            assert v<0 and np.array_equal(np.intersect1d(rows,other),accepted.ties)
            hi.append(v)
    print(name,"old",min(original),"spread",spread,"new",min(lo),"high",max(hi),"width",width,issued,flush=True)
    table(root/(name+"-sign.csv"),records)
    table(root/(name+"-probes.csv"),verification)
    table(root/(name+"-entry.csv"),[dict(run=name,step=j,origin=old.time,entry=low,proposed=proposed,
          low=min(lo),high=max(hi),width=width,issued=issued,original=min(original),spread=spread,
          shift=low-pairs["original"].end.s.time,repeated=compared,permitted=len(accepted.pending))])

    rows = []
    for index in range(j-1,j+3):
        pair = read(folder/f"step{index:04}.bin",o)
        for k,side in enumerate((pair.mid,pair.end)):
            s = side.s
            f = recover(o,s)
            for i in neighbors:
                ids = o.meet[i//9].indices
                live = ids[s.theta[ids]>0]
                r = i//9
                same = np.zeros_like(s.d)
                same[9*r:9*r+9] = s.d[9*r:9*r+9]
                local = (o.surface@same)[i]/o.mass[i]
                adjacent = (o.surface@(s.d-same))[i]/o.mass[i]
                drive = (f["surface"][i]-f["phase"][i])/o.mass[i]
                margin = f["phase"][i]/o.mass[i]
                assert abs(1+local+adjacent-drive-margin)<1.e-12
                rows.append(dict(run=name,step=index,stage=k,time=s.time,row=i,cell=r,keys=len(ids),
                                 first=ids.min(),last=ids.max(),live=len(live),lower=int(side.lower[i]),
                                 permission=np.intersect1d(ids,pair.pending).size,damage=s.d[i],
                                 own=local,neighbor=adjacent,drive=drive,margin=margin,
                                 native=side.rows[i]/o.mass[i],max_f=peak(s.f[live]),max_U=peak(s.slip[live])))
    table(root/(name+"-rows.csv"),rows)
    mid = read(folder/f"step{j+1:04}.bin",o).mid
    live = mid.s.theta>0
    table(root/(name+"-birth.csv"),[dict(run=name,key=k,foot=o.rays.foot[k],formed=int(live[k]),
          C=mid.C[k],birth=mid.s.birth[k] if live[k] else "",age=mid.s.theta[k] if live[k] else "",
          force=mid.s.f[k] if live[k] else "",slip=mid.s.slip[k] if live[k] else "") for k in accepted.pending])


if __name__=="__main__":
    o = Plane()
    for case in sys.argv[1:]:
        entry(o,case,{"rising":102,"parallel":102,"two":103,"offset":104}[case])
