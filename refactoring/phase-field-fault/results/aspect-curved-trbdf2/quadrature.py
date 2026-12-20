"""Independent line power, wall resultant and time quadrature on the refined trajectories."""
import sys
import numpy as np
from stages import ActivationPlane, Coupled, root, G, eta, magnitude, wide, table, keys
from clock_errors import ids, young


def sample(o,volume,file,k):
    with np.load(file) as data:
        u,d,f,V = (data[k+j] for j in ("u","d","f","V"))
        t,load = data[k+"time"],data[k+"shear"]
    phi = o.N@d
    H = magnitude*phi*(1+phi)/(1-phi)**2
    strain = load/G*o.metric.cos2+o.B@u
    A = H*(strain-o.R*f[o.station]/G)/(1+H)
    wall = (load*volume-G*(o.w@(A*o.metric.cos2)))*(82.e6/8.e-6)/G
    fr = o.ds*((f-eta*V)*V)
    rad = o.ds*eta*V**2
    assert min(fr)>=0
    return np.array([t,wall,fr.sum(),rad.sum(),fr[keys].sum(),rad[keys].sum(),
                     *abs(V[ids])],wide)


def reference(o,vol,name):
    folder = root/"fe"/name
    files = sorted(folder.glob("step*.npz"))
    values = [sample(o,vol,folder/"start.npz","e")]
    for file in files:
        for k in ("m","e"):
            values.append(sample(o,vol,file,k))
    x = np.stack(values)
    for step in (2,1):
        v = x[::step]
        integral = np.trapezoid(v[:,1:],v[:,0],axis=0)
        with np.load(folder/"start.npz") as start,np.load(files[-1]) as final:
            distance = (final["etravel"]-start["etravel"])[ids]
        error = abs(integral[5:]-distance)
        yield dict(run=name,stride=step,points=len(v),wall=integral[0],friction=integral[1],
                   radiation=integral[2],new_friction=integral[3],new_radiation=integral[4],
                   travel=max(error),new_travel=max(error[young]))


if __name__=="__main__":
    domain = ActivationPlane()
    solver = Coupled(domain)
    live = np.zeros(domain.ns,bool)
    live[ids] = True
    solver.restrict(live)
    volume = domain.w.sum(dtype=wide)
    for name in sys.argv[1:]:
        table(root/("integral-"+name+".csv"),list(reference(solver.o,volume,name)))
