"""Fixed-label localization and energy checks at a displaced phase ridge."""
from pathlib import Path
import sys
import numpy as np

from chart import G, ell, table, loading, peak, guide, save
from propagate import case
from physical import recover
from sections19 import values, station, curve


def local(o,d,x,y):
    """Compute possible DG values at one physical point, including face traces."""
    s = o.chart.foot(x,y)
    rho = o.chart.ordinate(s,y)
    m = o.chart.at(s,rho)
    assert max(abs(m.x-x),abs(m.y-y)) < 1.e-13
    def cells(axis,t):
        return np.flatnonzero((axis.edges[:-1]-1.e-14<=t)&(axis.edges[1:]+1.e-14>=t))
    candidates = []
    for j in cells(o.x,s):
        for i in cells(o.y,rho):
            b = values((s-o.x.edges[j])/o.x.h)
            a = values((rho-o.y.edges[i])/o.y.h)
            candidates.append(a@d.reshape(o.shape)[i,j]@b)
    return s,m.z,min(candidates)


def profile_checks(folder,o,state,tag):
    paths = table(folder/"profiles.csv")
    for row in paths:
        if row["order"]!="96" or row["tag"]!=tag:
            continue
        x = int(row["side"])*ell*float(row["x"])
        height = float(row["guide_mm"])*.001
        ridge = float(row["ridge_mm"])*.001
        s,z,value = local(o,state.d,x,ridge)
        foot,depth,d = local(o,state.d,x,height)
        assert abs(foot-x)<1.e-13 and abs(depth)<1.e-13
        width = float(row["width_mm"]) if row["width_mm"] else np.nan
        yield dict(name=folder.name,tag=tag,side=row["side"],x=row["x"],
                   guide_mm=1000*height,ridge_mm=1000*ridge,width_mm=width,
                   offset_width=abs(height-ridge)*1000/width,owner=s/ell,z_mm=z*1000,
                   d_at_guide=d,d_lower_at_ridge=value,peak=row["peak"],
                   fraction=d/float(row["peak"]),inside=int(d>=.020))


def check(root,name):
    folder = root/"work"/name
    o = case(name).plane()
    snapshots = table(folder/"samples.csv")
    support,energy = [],[]
    for tag in ("t40","t44"):
        step = int(next(r["step"] for r in snapshots if r["tag"]==tag))
        state = loading.read(folder/f"step{step:04d}.npz")[1]
        support.extend(profile_checks(folder,o,state,tag))
        fields = recover(o,state)
        H,F,A,Z,tau = [fields[k] for k in ("H","F","A","Z","tau")]
        d = o.N@state.d
        J = o.metric.J
        R = state.f[o.station]/J**2
        # Quadrature density per physical line length. Derive independently
        # from the normal quadrature lengths instead of reusing W/ds.
        dz = np.repeat(o.y.w,o.ns)*o.metric.g*o.metric.yr
        def line(v):
            return np.sum((v*dz).reshape(-1,o.ns),axis=0)
        shear = G*.5*(A*A-2*Z*A)
        storage = H*tau*tau/(2*G)
        condensed = F/(2*G)*(R**2-(G*Z)**2)
        assert peak(line(A/J)-state.slip)<1.e-15
        assert abs(o.ds@line(J*storage)-fields["spring"])<1.e-9
        assert abs(o.ds@line(J*(shear+storage-condensed)))<1.e-9
        for side in (-1,1):
            band = (side*o.x.x>=2*ell)&(side*o.x.x<2.5*ell)
            for x in (2.,2.25,2.4,2.5):
                j = station(o,side,x)
                band[j] = True
            for j in np.flatnonzero(band):
                q = slice(j,None,o.ns)
                w = dz[q]
                y = o.metric.y[q]
                z = o.metric.z[q]
                def center(density):
                    weight = w*density[q]
                    return 1000*(weight@y)/sum(weight)
                combined = w@(J[q]*(shear[q]+storage[q]))
                gap = abs(combined-w@(J[q]*condensed[q]))
                returned = w@(J[q]*R[q]*A[q])
                expected = state.f[j]*state.slip[j]
                assert gap<1.e-9 and abs(expected-returned)<1.e-9
                assert peak(z-o.metric.g[q]*(y-guide(o.x.x[j],o.chart.alpha)[0]))<1.e-13
                energy.append(dict(name=name,tag=tag,side=side,station=j,xi=side*o.x.x[j]/ell,
                    guide_mm=1000*guide(o.x.x[j],o.chart.alpha)[0],d_mm=center(d),
                    physical_d_mm=center(J*d),storage_mm=center(J*storage),slip_mm=center(abs(A)/J),
                    U_um=state.slip[j]*1.e6,no_metric_um=(w@A[q])*1.e6,
                    spring=w@(J[q]*storage[q]),increment=combined,energy_error=gap,
                    fU=expected,return_error=abs(expected-returned)))
    save(folder/"support.csv",support)
    save(folder/"line.csv",energy)


if __name__=="__main__":
    for name in sys.argv[2:]:
        check(Path(sys.argv[1]),name)
