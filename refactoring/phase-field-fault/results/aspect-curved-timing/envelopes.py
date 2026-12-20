"""Group timings at two resolutions. Never use the candidate to define its own interval."""

from trajectories import track, series, timing, match


def box(names):
    records = [row for name in names for row in timing(track(name))]
    r = {}
    for event in ("stop","release"):
        for key,fn in (("start",min),("end",max)):
            name = event+"_"+key
            r[name] = fn(s[name] for s in records)
        r[event+"_width"] = r[event+"_end"]-r[event+"_start"]
    for key,fn in (("low",min),("high",max)):
        name = "overlap_"+key
        r[name] = fn(s[name] for s in records)
    return r


def envelopes(source):
    for first in (0,2):
        names = series(source)[first:first+2]
        a,b = map(track,names)
        r = box(names)
        p,q = match(a,b)
        left = r["release_start"]-5.e-12
        right = r["stop_end"]+5.e-12
        r.update(source=source,run=a.name,other=b.name,matched=len(p),
                 inside=sum((left<a.t[p])&(a.t[p]<right)),
                 samples=sum((left<a.t)&(a.t<right)),others=sum((left<b.t)&(b.t<right)))
        yield r
