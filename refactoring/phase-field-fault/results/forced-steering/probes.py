"""Finite differences and isolated two-load paths with unchanged physical gates."""
from pathlib import Path
import sys
import numpy as np
from steering import Branch, Steering, archive, G, peak
from balance19c import audit, recover
from chart import save, ell
from mechanics import initial


class TestPath(Branch):
    """Purely auxiliary ramp, hold and partial unloading in seconds."""
    def amplitude(self,t):
        return 2.e6*np.interp(float(t)*1.e6,[0,.125,.25,.375],[0,1,1,-.5])

    def shear(self,t):
        return 1.e6*np.interp(float(t)*1.e6,[0,.125,.25,.375],[0,1,1,.5])


def work(name):
    spec = TestPath(**vars(archive.case(name)),dose_MPa=2)
    o = spec.plane()
    solver = Steering(o,spec)
    seed = initial(o,1.)
    for split in (1,2):
        old = seed
        start = recover(solver,old)
        for step in range(1,3*split+1):
            t = (step/split)*.125e-6
            mid,end = solver.trial(old,t,spec.shear(t))[:2]
            checks,w,start = audit(spec,solver,old,start,mid,end)
            if step<=split:
                assert min(w["work_P"],w["work_S"])>1.e-4
            if split<step<=2*split:
                assert w["wall"]==0
            if step==3*split:
                assert w["work_S"]<0
            yield dict(name=name,split=split,step=step,P=spec.amplitude(t),S=spec.shear(t),
                       missing_P=abs(w["work_P"]),gauge=max(c["gauge_Pa"] for c in checks),
                       ratio=max(c["ratio"] for c in checks),**w)
            old = end


def tangent(name):
    spec = Branch(**vars(archive.case(name)),dose_MPa=-2)
    o = spec.plane()
    solver = Steering(o,spec)
    old = initial(o,1.)
    rng = np.random.default_rng(819)
    u = rng.normal(size=len(old.u))*2.e-6
    u[o.nu:] *= 100
    du = .5*u
    d = np.zeros_like(old.d)
    patch = (abs(o.x.edges[:-1]+o.x.h/2)/ell>1.75)&(abs(o.x.edges[:-1]+o.x.h/2)/ell<3.5)
    cells = (abs(o.y.edges[:-1,None]+o.y.h/2)<1.5*ell)&patch
    moving = np.repeat(cells.ravel(),9)
    d[moving] = rng.uniform(.03,.17,moving.sum())
    # Pin a subset of positive coefficients. Differentiate the unreplaced
    # reactions on those tests as well as the reduced free system.
    bound = moving & (np.arange(len(d))%4==0)
    free = moving & ~bound
    dd = np.zeros_like(d)
    dd[free] = rng.uniform(-.05,.05,free.sum())
    loads = 60.e6,-2.e6
    for h in (6.25e-8,0.):
        def residual(eps):
            return solver.evaluate(old,u+eps*du,d+eps*dd,loads,h,2.e-6*patch[o.x.cell])
        data = residual(0.)[-1]
        fixed,border = solver.blocks(data,moving)
        direction = np.r_[du,dd[moving]].astype(float)
        exact = fixed@direction+border.T@(border@direction)
        fixed,border = solver.blocks(data,free)
        direction = np.r_[du,dd[free]].astype(float)
        selected = np.r_[np.ones(len(u),bool),free[moving]]
        assert peak(fixed@direction+border.T@(border@direction)-exact[selected])<1.e-15
        for eps in (.01,.001,.0001,.00001):
            plus,minus = residual(eps),residual(-eps)
            rm,rd = [(p-q)/(2*eps) for p,q in zip(plus[:2],minus[:2])]
            difference = np.r_[rm,rd[moving]/G]-exact
            def error(where):
                return peak(difference[where])/peak(exact[where])
            free_error = error(selected)
            active_error = error(~selected)
            if eps==.0001:
                assert max(active_error,free_error)<1.e-6
            yield dict(name=name,h=h,eps=eps,mixed=error(slice(0,len(u))),
                       moving=free_error,constrained=active_error)


if __name__=="__main__":
    dest = Path(sys.argv[1])
    for call in (tangent,work):
        rows = [row for name in ("3_p_1","3_p_0_q") for row in call(name)]
        save(dest/(call.__name__+".csv"),rows)
        print(rows[-1],flush=True)
