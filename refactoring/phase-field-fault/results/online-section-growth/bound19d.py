"""Check the constants on a signed stage and force a complete search in isolation."""
from pathlib import Path
import sys
import numpy as np
from sections19d import Bulk, Registry, inputs, columns, G, here
from screen19d import lower_bound, screen
from auditor19d import expanded, FullSearch
from material19d import restore
from balance19c import recover
from chart import magnitude, density, peak, save
from steering import strain


def tests(root):
    spec = inputs("3_p_0",2)
    bulk = Bulk(spec)
    audit = FullSearch(spec)
    o = audit.o
    # Recover the engineering strains from the physical lifts independently
    # of the operator being screened. Reconstruct the row in SI units.
    Kf,c = 60000.,85.e6
    assert density==Kf and abs(magnitude-2*G*Kf/c**2)<1.e-15
    assert o.N.data.min()>=0 and o.w.min()>0 and peak(o.N@np.ones(len(o.base))-1)<1.e-14
    a = restore(root/"plus/step0033.npz",spec,bulk)
    s = expanded(o,a.end,a.labels)
    S,P = s.shear,spec.amplitude(s.time)
    assert abs(P-2.e6)<1.e-7
    u,v = np.split(s.u[:o.nu],2)
    e,b = strain(o.metric)
    T = G*(o.ay@u+o.ax@v)+S+P*b
    D = G*(o.ay@v-o.ax@u)-2*P*e
    fields = recover(audit.solver,s)
    projected = T*o.metric.cos2+D*o.metric.sin2
    assert peak(projected-G*fields["Z"])<1.e-5
    assert peak(o.metric.cos2**2+o.metric.sin2**2-1)<1.e-14
    mass = Kf*(o.N.T@o.w)
    bound = (fields["surface"]-Kf/c**2*(o.N.T@(o.w*(T*T+D*D))))/mass
    mask = columns(s.d,bulk)
    virgin = ~mask[bulk.column_of]
    calc = lower_bound(bulk,s.u,S,P,bulk.variation(s.d))
    error = peak((bound-calc)[virgin])
    assert error<1.e-12
    row = int(np.argmin(np.where(virgin,bound,np.inf)))
    assert not o.allowed[row] and bound[row]<0<fields["phase"][row]
    # A zero-damage sample on a live station still has f R in its drive.
    zero = ((o.N@s.d)==0)&(s.theta[o.station]>0)
    loss = abs((fields["tau"]**2-projected**2)/c**2)
    j = np.argmax(np.where(zero,loss,-1))
    assert zero[j] and loss[j]>1.e-3
    # Artificial stress test of the search, never an accepted state.
    # With S=c, T²+D²=c². Even the untouched exterior needs inspection.
    reg = Registry(bulk)
    reg.prepare(bulk.initial,np.zeros_like(mask))
    decision = screen(reg,bulk.initial,np.zeros_like(s.u),bulk.base,c,0.,0.,
                      "forced",bulk.variation(bulk.base))
    audit.check(decision)
    r, = audit.results
    assert r["queries"]==r["virgin"] and r["stations"]==r["available"]
    save(here/"data"/"forced-search.csv",audit.results)
    save(here/"data"/"bound.csv",[dict(us=s.time*1.e6,row=row,L=bound[row],
         actual=fields["phase"][row]/mass[row],bound_error=error,projection_Pa=peak(projected-G*fields["Z"]),
         live_label=o.station[j],live_point=j,stress_Pa=projected[j],returned_Pa=s.f[o.station[j]]*o.R[j],
         drive_error=loss[j])])


if __name__=="__main__":
    tests(Path(sys.argv[1]))
