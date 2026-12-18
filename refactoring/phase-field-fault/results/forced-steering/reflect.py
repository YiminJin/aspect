"""Both reflections on independent full histories. Keep the native clocks."""
import sys
from pathlib import Path
import numpy as np
from history19c import History
from steering import strain, displacement, G, H, L
from chart import peak, save, loading

limits = dict(time=1.e-12,birth=1.e-12,theta=1.e-7,d=1.e-7,V=1.e-6,
              ux=1.e-11,uy=1.e-11,slip=1.e-11,travel=1.e-11,local=1.e-11,
              pressure=1.,xx=1.,yy=1.,xy=1.,T=1.,A=1.e-7,f=1.)


def stress(h,s):
    o = h.o
    m = o.metric
    u,v = np.split(s.u[:o.nu],2)
    P = h.spec.amplitude(s.time)
    e,b = strain(m)
    ex = G*(o.ax@u)+P*e
    ey = G*(o.ay@v)-P*e
    g = G*(o.ay@u+o.ax@v)+s.shear+P*b
    mean = (2/3)*(ex+ey)+o.Q1@o.pressure_nodes(s.u)
    d = o.N@s.d
    from chart import magnitude
    factor = magnitude*d*(1+d)
    Z = m.cos2*g+m.sin2*(ey-ex)
    A = factor/((1-d)**2+factor)*(Z-o.R*s.f[o.station])/G
    return dict(xx=2*ex-mean+G*m.sin2*A,yy=2*ey-mean-G*m.sin2*A,
                xy=g-G*m.cos2*A,T=Z-G*A,A=A)


def nodal(h,s):
    o = h.o
    m = o.chart.at(np.linspace(-L,L,2*o.nx+1)[None,:],
                   np.linspace(-H,H,2*o.ny+1)[:,None])
    total = np.array(displacement(m.x,m.y))*h.spec.amplitude(s.time)/G
    total[0] += m.y*s.shear/G
    total[:,1:-1,1:-1] += s.u[:o.nu].reshape(2,2*o.ny-1,-1)
    return total


def compare(left,right,mode):
    invert = mode=="central"
    sign = 1 if invert else -1
    assert left.spec.alpha==sign*right.spec.alpha and left.spec.beta==sign*right.spec.beta
    assert left.dose==-right.dose
    o = left.o
    def xy(a):
        return a[::-1,::(-1 if invert else 1)]
    def labels(a):
        return a[::-1] if invert else a
    def section(a):
        return xy(a.reshape(-1,o.ns)).ravel()
    def phase(d):
        return xy(d.reshape(o.shape))[:,:,::-1,::(-1 if invert else 1)].ravel()
    def pressure(h,s):
        return h.o.pressure_nodes(s.u).reshape(o.ny+1,o.nx+1)
    rows = []
    assert len(left.paths)==len(right.paths),(left.tag,right.tag,"schedule")
    for i,(source,target) in enumerate(zip(left.paths,right.paths)):
        with np.load(source) as a,np.load(target) as b:
            assert np.array_equal(labels(a["next_release"]),b["next_release"])
            assert np.array_equal(a["queue"],b["queue"]),(source,target)
        for j,(s,r) in enumerate(zip(left.read(i),right.read(i))):
            live = np.isfinite(r.birth)
            assert np.array_equal(labels(np.isfinite(s.birth)),live)
            u,v = nodal(left,s),nodal(right,r)
            row = dict(time=abs(s.time-r.time),birth=peak(labels(s.birth)[live]-r.birth[live]),
                       ux=peak(xy(u[0])+v[0]),uy=peak(xy(u[1])+sign*v[1]),
                       pressure=peak(xy(pressure(left,s))-sign*pressure(right,r)),
                       d=peak(phase(s.d)-r.d),local=peak(section(s.local)-r.local),
                       **{k:peak(labels(getattr(s,k))-getattr(r,k))
                          for k in ("f","V","theta","slip","travel")})
            if j and round(s.time*1.e6,9) in (28,32,34,36,38,40,42,44):
                a,b = stress(left,s),stress(right,r)
                for k in a:
                    row[k] = peak(section(a[k])-(sign if k in ("xx","yy") else 1)*b[k])
            rows.append(row)
    result = dict(left=left.tag,right=right.tag,reflection=mode,stages=len(rows),
                  **{k:max(r.get(k,0.) for r in rows) for k in limits})
    return result


def verify(root,name,dose,other):
    a = History(root,name,dose)
    b = History(root,other,-dose)
    kinds = ["central"] if name==other else []
    if a.spec.alpha==-b.spec.alpha and a.spec.beta==-b.spec.beta:
        kinds.append("vertical")
    assert kinds
    for kind in kinds:
        row = compare(a,b,kind)
        save(root/"data"/f"mirror-{a.tag}-{b.tag}-{kind}.csv",[row])
        print(row,flush=True)
        assert all(row[k]<v for k,v in limits.items())


if __name__=="__main__":
    verify(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4])
