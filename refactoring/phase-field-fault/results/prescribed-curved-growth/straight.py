"""Verified quadrant control through 40 µs and its original-driver continuation."""
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np

from chart import here, loading, ell, G, peak, table, save, State
from propagate import case
from mechanics import initial
from physical import recover
from observe import front


def source(control,mesh):
    records = table(here.parent/"initial-state-identifiability/data/paths.csv")
    ref, = [r for r in records if r["grid"]==mesh and r["model"]=="base"]
    folder = control/"work"/ref["native"]
    paths = sorted(folder.glob("step*.npz"))
    chain = sha256()
    for f in paths:
        chain.update(sha256(f.read_bytes()).digest())
    assert chain.hexdigest() == ref["digest"]
    return paths


def quadrant(mesh):
    exp = case(mesh+"_f_0")
    return loading.Case(8,grid=exp.grid,shift=exp.shift,refinement=exp.refinement,hold_us=36)


def extend(root,control,mesh):
    q = quadrant(mesh)
    paths = source(control,mesh)
    o = q.plane()
    last = loading.read(paths[-1])[1]
    assert abs(last.time-40.e-6)<1.e-16
    queue = [t for t in q.targets() if t > last.time]
    loading.advance(q,root/"old"/mesh,o,last,np.zeros(o.nx,bool),queue)


def reflected(o,q,s):
    """Rebuild the full even scalar fields and the two different odd components."""
    d = s.d.reshape(q.shape)
    d = np.concatenate((d[:,::-1,:,::-1],d),axis=1)
    d = np.concatenate((d[::-1,:,::-1],d),axis=0)
    x = np.zeros((2*q.ny+1,2*q.nx+1))
    y = np.zeros_like(x)
    k = (2*q.ny-1)*2*q.nx
    x[1:-1,:-1] = s.u[:k].reshape(x[1:-1,:-1].shape)
    y[:-1,1:-1] = s.u[k:q.nu].reshape(y[:-1,1:-1].shape)
    p = np.zeros((q.ny+1,q.nx+1))
    p[1:,1:] = s.u[q.nu:].reshape(q.ny,q.nx)
    def mirror(field,sx,sy):
        a = np.c_[sx*field[:,1:][:,::-1],field]
        return np.r_[sy*a[1:][::-1],a]
    u = np.r_[mirror(x,1,-1).ravel()[o.free],mirror(y,-1,1).ravel()[o.free]]
    pressure = mirror(p,-1,-1).ravel()
    u = np.r_[u,pressure[1:]-pressure[0]]
    even = lambda a: np.r_[a[::-1],a]
    local = s.local.reshape(-1,q.ns)
    local = np.c_[local[:,::-1],local]
    return State(s.time,s.shear,u,d.ravel(),*(even(v) for v in (s.f,s.V,s.theta,s.slip,s.travel)),
                 np.r_[local[::-1],local].ravel(),even(s.birth))


def measure(o,s):
    fields = recover(o,s)
    line = s.d.reshape(o.shape)[o.ny//2,o.nx//2:,0]
    return dict(core=float(s.slip[o.ns//2])*1.e6,tip=front(line,.02,o.x.h/ell),
                **{k:fields[k] for k in ("bulk","spring","fracture")})


def compare(root,control,until):
    spec = case("3_f_0")
    q = quadrant("3").plane()
    o = spec.plane()
    baseline = source(control,"3")+sorted((root/"old/3").glob("step*.npz"))
    folder = root/"work/3_f_0"
    current = sorted(folder.glob("step*.npz"))
    assert np.max(abs(o.base-reflected(o,q,State.initial(q)).d)) < 1.e-12
    rows,errors = [],[]
    for j,(left,right) in enumerate(zip(baseline,current),1):
        old,new = loading.read(left),loading.read(right)
        for a,b in zip(old,new):
            r = reflected(o,q,a)
            mask = np.isfinite(r.birth)
            assert np.array_equal(mask,np.isfinite(b.birth)),(j,a.time,b.time)
            err = dict(step=j,time=abs(r.time-b.time),u=peak(r.u[:o.nu]-b.u[:o.nu]),
                       pressure=peak(o.pressure_nodes(r.u)-o.pressure_nodes(b.u)),
                       d=peak(r.d-b.d),birth=peak(r.birth[mask]-b.birth[mask]),
                       **{k:peak(getattr(r,k)-getattr(b,k)) for k in ("theta","slip","travel","local","f","V")})
            errors.append(err)
        if round(b.time*1.e6,8) in (8,16,24,28,40,44):
            for name,state in (("old",r),("full",b)):
                rows.append(dict(step=j,us=float(b.time*1.e6),path=name,**measure(o,state)))
        if b.time >= until*1.e-6-1.e-17:
            break
    assert abs(b.time-until*1.e-6)<1.e-16
    summary = {k:max(row[k] for row in errors) for k in errors[0]}
    print(summary)
    save(root/"data/flat_max.csv",[summary])
    save(root/"data/flat.csv",rows)
    for row in rows:
        key = round(row["us"])
        if key in (16,40,44):
            tip,core = {16:(1.6069,38.518),40:(2.4853,73.198),44:(2.7136,86.834)}[key]
            assert abs(row["tip"]-tip)<.00005 and abs(row["core"]-core)<.0005
    assert summary["d"] < 1.e-8 and summary["slip"] < 1.e-11 and summary["theta"] < 1.e-7


if __name__ == "__main__":
    root,control = map(Path,sys.argv[1:3])
    if sys.argv[3]=="extend":
        for mesh in sys.argv[4:]:
            extend(root,control,mesh)
    else:
        compare(root,control,float(sys.argv[3]))
