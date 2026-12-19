"""Exploratory 40 µs observations on the old signed solutions. No solver input."""
import numpy as np
from replay19d import steering_root, prior, data, digest, chain
from chart import loading, ell, save, table
from sections19 import values, station
from windows19 import cartesian_profile
from compact19c import read
from steering import archive


def basis(nodes,x,order):
    """Interpolate the observed absolute variations within one panel only."""
    if order=="linear":
        left = np.clip(np.searchsorted(nodes,x)-1,0,len(nodes)-2)
        t = np.clip((x-nodes[left])/(nodes[left+1]-nodes[left]),0.,1.)
        result = np.zeros((len(x),len(nodes)))
        result[np.arange(len(x)),left] = 1-t
        result[np.arange(len(x)),left+1] = t
        return result
    result = np.ones((len(x),len(nodes)))
    for j,node in enumerate(nodes):
        for other in np.delete(nodes,j):
            result[:,j] *= (x-other)/(node-other)
    assert abs(result.sum(axis=1)-1).max()<1.e-12
    return result


def physical(o,x,fields,motions,n):
    """Both one-sided Cartesian traces and their conservative envelope."""
    segments = []
    for y,i,j,a,b in cartesian_profile(o,x,n):
        xi = o.x.edges[j]+o.x.h*(b[2]+b[1]/2)
        v = {k:np.sum(a*(v[i,j]@b),axis=0) for k,v in fields.items()}
        # At 2 and 2.25 ell these cells have a single panel. Only the
        # absolute activity observable is sampled off the station grid.
        ix = np.flatnonzero(o.x.cell==j)
        iy = np.flatnonzero(o.y.cell==i)
        assert len(ix)==8 and len(iy)==4 and o.chart.beta==0
        for mode in ("linear","polynomial"):
            s = basis(o.x.x[ix],xi,mode)
            r = basis(o.y.x[iy],y,mode)
            for k,a0 in motions.items():
                v[k+"_"+mode] = np.sum(r*(s@a0[np.ix_(iy,ix)].T),axis=1)
        segments.append(dict(height=y,**v))
    shared = not o.chart.alpha and min(abs(o.x.edges-x))<1.e-14
    if shared:
        left,right = segments[::2],segments[1::2]
        both = [{k:np.minimum(a[k],b[k]) for k in a} for a,b in zip(left,right)]
        return dict(left=left,right=right,both=both)
    return dict(both=segments)


def normal(o,label,fields,n):
    xi = o.x.x[label]
    j = o.x.cell[label]
    t = np.linspace(0,1,n+1)
    b = values((xi-o.x.edges[j])/o.x.h)
    return [dict(height=o.y.edges[i]+o.y.h*t,
                 **{k:values(t).T@(v[i,j]@b) for k,v in fields.items()})
            for i in range(o.ny)]


def measure(pieces):
    a = {k:np.concatenate([p[k] for p in pieces]) for k in pieces[0]}
    y = a.pop("height")*1.e3
    def center(v):
        return np.trapezoid(y*v,y)/np.trapezoid(v,y)
    moments = dict(prepared=center(a["d"]-a["initial"]),since28=center(a["d"]-a["branch"]))
    for k,v in a.items():
        if k.startswith(("step","cumulative")):
            moments[k] = center(v)
    peak = np.max(a["d"])
    for fraction in (0.,.20,.40,.60,.80):
        level = fraction*peak if fraction else .020
        f = a["d"]
        index = np.flatnonzero((f[1:]>=level)!=(f[:-1]>=level))
        edges = y[index]+(level-f[index])*(y[index+1]-y[index])/(f[index+1]-f[index])
        low,high = edges if len(edges)==2 else (np.nan,np.nan)
        yield dict(fraction=fraction,level=level,peak=peak,intervals=len(edges)//2,
                   low=low,high=high,center=(low+high)/2,width=high-low,
                   edges=" ".join(f"{v:.9g}" for v in edges),**moments)


def sample(name,dose,known):
    o = archive.case(name).plane()
    tag = f"{name}@{dose:+d}"
    source = steering_root/"work"/tag
    ref, = [r for r in table(prior/"data/native.csv") if r["name"]==tag]
    assert digest(source/"start.npz")==ref["initial"]
    assert chain(sorted(source.glob("step*.npz")))==ref["native"]
    assert digest(source/"audit.csv")==ref["audit"]
    last, = [r for r in table(source/"audit.csv")[1::2] if abs(float(r["time"])*1.e6-40)<1.e-9]
    i = int(last["step"])
    branch,previous,end = [loading.read(source/p)[1] for p in
                           ("start.npz",f"step{i-1:04d}.npz",f"step{i:04d}.npz")]
    fields = {k:np.asarray(a,float).reshape(o.shape) for k,a in
              (("initial",o.base),("branch",branch.d),("d",end.d))}
    motions = {k:np.asarray(end.local-s.local,float).reshape(-1,o.ns)
               for k,s in (("cumulative",branch),("step",previous))}
    for side in (-1,1):
        for x in (2.,2.25):
            j = station(o,side,x)
            coord = o.chart.at(o.x.x[j],o.y.x)
            native = {}
            for k,a in motions.items():
                weights = a[:,j]*o.y.w*coord.g*coord.yr
                native[k] = 1.e3*(weights@coord.y)/sum(weights)
            for n in (128,512):
                cuts = physical(o,side*x*ell,fields,motions,n)
                cuts["native"] = normal(o,j,fields,n)
                for trace,pieces in cuts.items():
                    normal_cut = trace=="native"
                    for row in measure(pieces):
                        if normal_cut:
                            row.update(native)
                        if n==512 and not row["fraction"] and not normal_cut:
                            other = known[tag,str(side),x,trace]
                            assert abs(row["center"]-other)<.0005
                        yield dict(name=tag,side=side,x=x,n=n,trace=trace,
                                   xi=o.x.x[j]/ell if normal_cut else "",
                                   cells=row["width"]/(o.y.h*1000),**row)


if __name__=="__main__":
    known = {(r["name"],r["side"],float(r["x"]),r["trace"]):float(r["center"])
             for r in read(prior/"data","vertical") if r["n"]=="256" and r["us"]=="40"}
    rows = [row for name in ("3_f_0_split","3_p_0") for dose in (-2,2) for row in sample(name,dose,known)]
    cart = [r for r in rows if r["trace"]!="native"]
    normals = [r for r in rows if r["trace"]=="native"]
    save(data/"vertical.csv",cart)
    save(data/"normals.csv",normals)
    differences = []
    for r in rows:
        if r["n"]!=512 or r["x"]!=2.:
            continue
        # On the split flat 2 ell is a face, 2.25 ell lies inside a cell.
        outer = "native" if r["trace"]=="native" else "both"
        s, = [s for s in rows if s["x"]==2.25 and s["trace"]==outer and
              all(s[k]==r[k] for k in ("name","side","fraction","n"))]
        keys = ("center","prepared","since28","cumulative","step")
        def delta(k):
            if r["trace"]!="native" and k in ("step","cumulative"):
                k += "_linear"
            return s[k]-r[k]
        item = {k:r[k] for k in ("name","side","trace","fraction")}
        differences.append(dict(**item,**{k:delta(k) for k in keys}))
    save(data/"profile_changes.csv",differences)
    v, = [r for r in differences if r["name"]=="3_f_0_split@+2" and r["trace"]=="both"
          and r["side"]==1 and r["fraction"]==0]
    print(v,flush=True)
    assert abs(v["center"]-1.273)<.005 and abs(v["since28"]+3.407)<.005
