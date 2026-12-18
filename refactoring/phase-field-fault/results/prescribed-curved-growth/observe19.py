"""Physical displacement, phase, stress and localization at matching times and slips."""
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
from scipy.ndimage import label

from chart import ell, H, G, loading, guide, save, table, peak, joins
from propagate import case
from physical import recover
from sections19 import panels, axial, markers, station, values
from windows19 import Window, even_field, profile


def snapshots(folder,o,reference=None):
    paths = [folder/"start.npz",*sorted(folder.glob("step*.npz"))]
    series = table(folder/"front.csv")
    t = np.array([float(row["us"])*1.e-6 for row in series if row["side"]=="1"])
    if reference is None:
        assert len(paths)==len(t)
        reference = lambda i: loading.read(paths[i])[1]
    for clock in (0,8,16,24,28,40,44):
        where = np.flatnonzero(abs(t-clock*1.e-6)<1.e-16)
        if len(where):
            i, = where
            yield "t"+str(clock),i,0.,reference(i)
    core = station(o,1,0)
    slip = np.array([float(row["core"]) for row in series if row["side"]=="1"])
    assert len(slip)==len(t)
    for target in (60,65,70):
        indices = np.flatnonzero((slip[:-1] < target) & (slip[1:] >= target) & (t[:-1]>=8.e-6))
        if not len(indices):
            continue
        i = indices[0]
        a,b = [reference(j) for j in (i,i+1)]
        f = (target*1.e-6-a.slip[core])/(b.slip[core]-a.slip[core])
        assert 0<f<=1
        # Nonlinear stress observations at accepted endpoints only.
        sample = SimpleNamespace(**{k:getattr(a,k)+f*(getattr(b,k)-getattr(a,k))
                                   for k in ("time","d","slip","travel")})
        yield "u"+str(target),i,f,sample


def component(o,d,n):
    """Separate physical extents of the 4-connected component touching the origin."""
    t = np.linspace(0,1,n+1)
    P = values(t)
    phi = (P.T@np.asarray(d,float).reshape(o.shape)@P).transpose(0,2,1,3)
    phi = phi.reshape(o.ny*(n+1),-1)
    xi = (o.x.edges[:-1,None]+t*o.x.h).ravel()
    rho = (o.y.edges[:-1,None]+t*o.y.h).ravel()
    out = {}
    for level,key in ((.002,"002"),(.020,"020")):
        components,count = label(phi>=level)
        seed = components[len(rho)//2,len(xi)//2]
        assert seed>0
        i,j = np.nonzero(components==seed)
        m = o.chart.at(xi[j],rho[i])
        for side in (1,-1):
            out[side,key] = (max(side*m.x)/ell,max(side*m.y)/ell,count)
    return out


def strip(o,state,side):
    """Mean travel by projected distance and independently by line length."""
    coords = side*o.x.x[::side]/ell
    travel = state.travel[::side].astype(float)*1.e6
    knots = np.unique(np.r_[2,coords[(coords>2)&(coords<2.5)],2.5])
    mean = np.trapezoid(np.interp(knots,coords,travel),knots)/.5
    z,w = np.polynomial.legendre.leggauss(6)
    s = knots[:-1,None]+(z+1)*np.diff(knots)[:,None]/2
    weights = w*np.diff(knots)[:,None]/2
    t = np.interp(s,coords,travel)
    assert abs(np.sum(weights*t)/.5-mean)<1.e-12
    weights *= np.hypot(1,guide(s*ell,o.chart.alpha)[1])
    return mean,np.sum(weights*t)/weights.sum()


def stress(o,fields,state,side,position):
    j = station(o,side,position)
    q = slice(j,None,o.ns)
    z = o.metric.z[q]
    center = np.argmin(abs(z))
    nearest = np.flatnonzero(abs(z) <= abs(z[center])+1.e-14)
    weights = o.weights[:,j]*abs(fields["A"][q])
    y = o.metric.y[q]
    row = dict(x=position,xi=side*o.x.x[j]/ell,station=j,slip=state.slip[j]*1.e6,
               travel=state.travel[j]*1.e6,age=state.theta[j],V=state.V[j],
               formed=int(state.theta[j]>0),f=state.f[j]/1.e6,z_mm=z[center]*1000,
               A_center_mm=1000*(weights@y)/sum(weights) if weights.any() else "")
    for key in ("normal","pressure","T","tau"):
        row[key] = np.mean(fields[key][q][nearest])/1.e6
    row["sigma_nn"] = row["normal"]-row["pressure"]
    return row


def reduce(root,name,reference=None):
    spec = case(name)
    o = spec.plane()
    folder = root/"work"/name
    data = {k:[] for k in ("samples","profiles","stress","centroid","preparation")}
    baseline = loading.read(folder/"start.npz")[1] if reference is None else reference(0)
    assert peak(baseline.d-o.base)<1.e-12
    prepared = recover(o,baseline)
    live = o.x.x[o.initial[o.x.cell]]
    data["preparation"].append(dict(name=name,phase=prepared["fracture"],
        lower=.5*o.core@(o.direct(o.core)+o.mass),positive=(o.base>0).sum(),
        first=live.min()/ell,last=live.max()/ell,columns=o.initial.sum(),
        edge=o.x.edges[np.flatnonzero(o.initial)[-1]+1]/ell,
        age=spec.birth_age,change=peak(o.base-o.core)))
    pieces = {s:list(panels(o,s)) for s in (1,-1)}
    windows = {(s,n):Window(o,s,n) for s in (1,-1) for n in (6,12)}
    even = even_field(o)
    for tag,step,f,state in snapshots(folder,o,reference):
        medium,fine = [component(o,state.d,n) for n in (8,16)]
        if tag[0]=="t":
            fields = recover(o,state)
        for side in (1,-1):
            meta = dict(name=name,tag=tag,side=side)
            fronts = axial(o,state.d,side,pieces[side])
            row = dict(**meta,step=step,alpha=f,us=state.time*1.e6,
                       core=state.slip[station(o,side,0)]*1.e6,**fronts)
            for key in ("002","020"):
                row["arc"+key] = o.chart.arc(fronts["s"+key]*ell)/ell
                for label,res in ((8,medium),(16,fine)):
                    for k,v in zip(("x","y","count"),res[side,key]):
                        row[k+key+"_"+str(label)] = v
            row["mean"],row["mean_arc"] = strip(o,state,side)
            gain = state.d-baseline.d
            row["gain"] = windows[side,12].area.ravel()@gain
            for x in markers[:-1]:
                j = station(o,side,x)
                row[f"slip{x}"] = state.slip[j]*1.e6
                row[f"travel{x}"] = state.travel[j]*1.e6
            row["phase_change"] = peak(gain)
            data["samples"].append(row)
            if tag[0]=="t":
                for x in (0.,*markers[:-1],2.75):
                    data["stress"].append(dict(**meta,**stress(o,fields,state,side,x)))
            if tag in ("t40","t44","u70"):
                for n in (6,12):
                    window = windows[side,n]
                    mass,y = window.measure(gain)
                    even_mass,y0 = window.measure(even)
                    data["centroid"].append(dict(**meta,order=n,mass=mass,mm=y*1000,
                        even_mass=even_mass,even_mm=y0*1000,area_error=abs(window.area.sum()-3*ell**2)))
                for x in (1.75,2.,2.125,2.25,2.375,2.4,2.5):
                    for n in (32,96):
                        point = side*x*ell
                        data["profiles"].append(dict(**meta,x=x,order=n,
                            guide_mm=1000*guide(point,o.chart.alpha)[0],**profile(o,state.d,point,n)))
    for label,rows in data.items():
        if rows:
            save(folder/(label+".csv"),rows)


if __name__=="__main__":
    reduce(Path(sys.argv[1]),sys.argv[2])
