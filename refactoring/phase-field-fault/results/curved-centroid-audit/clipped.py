"""Observer-only estimate of strike sampling in clipped localization moments."""
import numpy as np

from archive import History
from drive import Points
from moments import cells,grids


def interpolation(o,xi,degree):
    """Panel-local Lagrange interpolation of the saved station f for display."""
    # All contributing feet are between the two guide joins. No contributing
    # cell is split there on these grids. Account for split neighbors too.
    indices,weights = [],[]
    for j in np.unique(cells(o.x,xi)):
        labels = np.flatnonzero(o.x.cell==j)
        group = xi[cells(o.x,xi)==j]
        assert o.x.x[labels[0]]<group.max() and group.min()<o.x.x[labels[-1]]
        if degree:
            labels = labels[np.rint(np.linspace(0,len(labels)-1,degree+1)).astype(int)]
        nodes = o.x.x[labels]
        A = np.ones((len(group),len(nodes)))
        for i,node in enumerate(nodes):
            mask = np.arange(len(nodes))!=i
            A[:,mask] *= (group[:,None]-node)/(nodes[mask]-node)
        indices.append(np.tile(labels,(len(group),1)))
        weights.append(A)
    labels,W = np.concatenate(indices),np.concatenate(weights)
    assert max(abs(np.sum(W*o.x.x[labels],axis=1)-xi))<1.e-12
    return labels,W


def comparison(h,side,order,degree):
    """Gauss integration in ξ as well as z. Finer transverse samples stay
    on the same normal. No re-equilibration or history on interpolated feet.
    """
    o = h.o
    records = []
    for complete,q in enumerate(grids(o,side,order)):
        labels,W = interpolation(o,q.xi,degree)
        p = Points(o,None,q.z,xi=q.xi[q.row])
        def inventory(state):
            f = np.sum(W*state.f[labels],axis=1)
            assert np.all(state.theta[labels]>0)
            return p.evaluate(state,resistance=f[q.row])["A"]
        for tag in ("t40","t44"):
            i,_,end = h.sample(tag)
            a,b,c = [inventory(s) for s in (h.read(i-1)[1],h.read(i)[0],end)]
            D = p.phase(end.d-h.prepared)
            for measure,metric in (("equal",1.),("area",q.J),("slip",1/q.J)):
                for field,value in (("D",D),("A",abs(c)),("motion",abs(c-b)+abs(b-a))):
                    mass = q.w*q.g*metric*value
                    total = np.sum(mass)
                    records.append(dict(name=h.name,tag=tag,side=side,domain="section" if complete else "B",
                        measure=measure,field=field,mm2=total*1.e6,z_mm=1000*(mass@q.z)/total,
                        y_mm=1000*(mass@q.y)/total))
        del p,q
    return records


def check(h):
    for side in (1,-1):
        base = comparison(h,side,6,0)
        cubic = comparison(h,side,6,3)
        refined = comparison(h,side,9,0)
        for r,a,b in zip(refined,base,cubic,strict=True):
            for k in ("y_mm","z_mm"):
                r["integration_"+k] = abs(r[k]-a[k])
                r["interpolation_"+k] = abs(a[k]-b[k])
            yield r


if __name__=="__main__":
    from pathlib import Path
    import sys
    from archive import save,archived
    root = Path(sys.argv[1])
    for n in sys.argv[2:]:
        for name in archived if n=="archive" else [n]:
            if "_f_" in name:
                continue
            save(root/"data"/("clipped-"+name+".csv"),list(check(History(root,name))))
            print(name,flush=True)
