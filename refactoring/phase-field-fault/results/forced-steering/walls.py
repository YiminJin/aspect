"""Locate the first exterior violation in the saved failed interval."""
from pathlib import Path
import sys
import numpy as np
from history19c import History
from balance19c import recover
from chart import loading, save, G, magnitude, peak, ell


def location(o,row):
    i,j,a,b = np.unravel_index(row,o.shape)
    m = o.chart.at(o.x.edges[j]+o.x.h*b/2,o.y.edges[i]+o.y.h*a/2)
    return dict(row=row,x_ell=m.x/ell,y_ell=m.y/ell)


def inspect(h):
    o = h.o
    parent = h.end(-1)
    failed = h.folder/"failed.npz"
    assert loading.same(parent,loading.read(h.folder/"failed_parent.npz")[1])
    mid,end = loading.read(failed)
    for stage,s in zip(("parent","mid","end"),(parent,mid,end)):
        fields = recover(h.solver,s)
        ratio = fields["phase"]/o.mass
        i = np.argmin(np.where(o.allowed,np.inf,ratio))
        cells = s.d.reshape(o.shape).max(axis=(2,3))>0
        # At an untouched boundary cell the local term is 1-<tau^2>/c^2.
        # Keep the full SIP surface action to catch any adjacent damage.
        weights = o.N[:,i].toarray().ravel()*o.w
        local = weights>0
        driving = (weights@fields["tau"]**2)*magnitude/(2*G*o.mass[i])
        surface = fields["surface"][i]/o.mass[i]
        assert not fields["H"][local].any()
        assert abs(surface-driving-ratio[i])<1.e-12
        assert peak(s.d[~o.allowed])==0
        yield dict(name=h.tag,stage=stage,time_us=s.time*1.e6,**location(o,i),
                   exterior=ratio[i],surface=surface,driving=driving,
                   rms_MPa=np.sqrt((weights@fields["tau"]**2)/sum(weights))/1.e6,
                   max_MPa=peak(fields["tau"][local])/1.e6,
                   boundary_cells=int(cells[[0,-1]].any() or cells[:,[0,-1]].any()),
                   interior_min=min(ratio[o.allowed & (s.d==0)]),
                   mixed=max(fields["divergence"],fields["momentum"]))


if __name__=="__main__":
    root = Path(sys.argv[1])
    h = History(root,sys.argv[2],int(sys.argv[3]))
    rows = list(inspect(h))
    save(root/"data"/f"stop-{h.tag}.csv",rows)
    print(rows[-1],flush=True)
